"""FastAPI + WebSocket server for HandLog Coach MVP (Workbench UI, Android bridge, REST API)."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

from handlog.addons.notebook_exporter import build_notebook_rows
from handlog.core.config import load_config
from handlog.core.event_bus import SessionStore
from handlog.core.pipeline import HandLogPipeline, format_step_transition_tts
from handlog.core.privacy_guard import PrivacyGuard
from handlog.core.schemas import RunMode, SOPGraph, UserMode
from handlog.guidance.tts_engine import SupertonicLocalTTS
from handlog.ingest.video_source import decode_jpeg_to_rgb
from handlog.sop.converter import convert_sop_with_llm
from handlog.sop.repository import SOPRepository
from handlog.vlm.adapter import OpenAICompatibleVLMClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = PROJECT_ROOT / "web"


class ConvertSOPRequest(BaseModel):
    title: str = "새 실험 SOP"
    raw_text: str
    use_llm: bool = True


class StartSessionRequest(BaseModel):
    sop_id: str = "wetlab_weighing_mixing_v1"
    user_mode: str = "research"         # "research" | "onboarding"
    run_mode: str = "full_guidance"     # "full_guidance" | "silent_record"
    tier_profile: str = "unified"       # "unified" | "phone" | "hub" | "upper"
    allow_omission_in_research: bool = False
    save_raw_video: bool = True
    prev_session_id: str | None = None
    tts_voice: str = "F1"


class VoiceTextRequest(BaseModel):
    text: str


class TTSRequest(BaseModel):
    text: str
    voice: str | None = None
    speed: float | None = None


class LockTargetRequest(BaseModel):
    nx: float | None = None
    ny: float | None = None
    reset: bool = False


class DrawerCalibrateRequest(BaseModel):
    corners: list[list[float]] | None = None  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] TL, TR, BR, BL
    reset: bool = False


class WorkspaceROIRequest(BaseModel):
    x1: float | None = None
    y1: float | None = None
    x2: float | None = None
    y2: float | None = None
    clear: bool = False


class GuidanceFeedbackRequest(BaseModel):
    ratings: dict[str, bool]  # guidance_id -> useful (True/False)
    review_duration_sec: float | None = None
    manual_note_duration_sec: float | None = None
    survey_answers: dict[str, Any] | None = None


@dataclass
class ActiveSession:
    session_id: str
    pipeline: HandLogPipeline
    prev_session_id: str | None = None
    frame_counter: int = 0
    dashboard_clients: set[WebSocket] = field(default_factory=set)
    audio_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    bg_audio_tasks: set[asyncio.Task[Any]] = field(default_factory=set)


def create_app(data_dir: str | Path | None = None) -> FastAPI:
    cfg = load_config()
    resolved_data_dir = Path(data_dir) if data_dir else (PROJECT_ROOT / cfg["session"]["data_dir"])
    sop_repo = SOPRepository(resolved_data_dir)
    sop_repo.ensure_sample_exists()

    tts_engine = SupertonicLocalTTS(auto_download=False)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        asyncio.create_task(asyncio.to_thread(tts_engine.preload))
        yield

    app = FastAPI(title="HandLog Coach MVP", version="0.1.0", lifespan=_lifespan)
    active_sessions: dict[str, ActiveSession] = {}

    async def broadcast_dashboard(sess: ActiveSession, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        txt = json.dumps(payload, ensure_ascii=False)
        for ws in list(sess.dashboard_clients):
            try:
                await asyncio.wait_for(ws.send_text(txt), timeout=2.0)
            except Exception:
                dead.append(ws)
        for ws in dead:
            sess.dashboard_clients.discard(ws)

    # ---------- HTML UI Routes ----------
    def _serve_html(filename: str) -> HTMLResponse:
        path = WEB_DIR / filename
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"UI page not found: {filename}")
        return HTMLResponse(path.read_text(encoding="utf-8"))

    @app.get("/", response_class=HTMLResponse)
    async def workbench_page() -> HTMLResponse:
        return _serve_html("index.html")

    @app.get("/phone", response_class=HTMLResponse)
    async def phone_capture_page() -> HTMLResponse:
        return _serve_html("phone_capture.html")

    @app.get("/sop", response_class=HTMLResponse)
    async def sop_review_page() -> HTMLResponse:
        return _serve_html("sop_review.html")

    @app.get("/review", response_class=HTMLResponse)
    async def post_review_page() -> HTMLResponse:
        return _serve_html("post_review.html")

    @app.get("/label", response_class=HTMLResponse)
    async def label_tool_page() -> HTMLResponse:
        return _serve_html("label_tool.html")

    @app.get("/api/tts/status")
    async def get_tts_status() -> dict[str, Any]:
        return tts_engine.status

    @app.post("/api/tts")
    async def synthesize_tts(req: TTSRequest) -> Response:
        txt = (req.text or "").strip()
        if not txt:
            raise HTTPException(status_code=400, detail="TTS text is empty")
        try:
            res = await asyncio.to_thread(tts_engine.synthesize, txt, req.voice, req.speed)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Local Supertonic TTS unavailable: {exc}") from exc
        return Response(
            content=res.wav_bytes,
            media_type="audio/wav",
            headers={
                "X-TTS-Engine": "supertonic-3",
                "X-TTS-Voice": res.voice,
                "X-TTS-Latency-Ms": str(res.latency_ms),
                "X-TTS-Cached": "1" if res.cached else "0",
            },
        )

    # ---------- SOP REST API ----------
    @app.get("/api/sops")
    async def list_sops() -> dict[str, Any]:
        return {"sops": sop_repo.list_all()}

    @app.get("/api/sops/{sop_id}")
    async def get_sop(sop_id: str) -> dict[str, Any]:
        sop = sop_repo.get(sop_id)
        if sop is None:
            raise HTTPException(status_code=404, detail="SOP not found")
        return sop.model_dump()

    @app.post("/api/sops/convert")
    async def convert_sop(req: ConvertSOPRequest) -> dict[str, Any]:
        if req.use_llm:
            guard = PrivacyGuard(
                allow_external_media=False,
                allow_external_text=bool(cfg["vlm"].get("allow_external_text", False)),
            )
            # Try Tier 3 first, then Tier 2 (e.g., vLLM GPU), before heuristic fallback
            for tier_key in ("tier3", "tier2"):
                tcfg = cfg["vlm"].get(tier_key)
                if not tcfg:
                    continue
                client = OpenAICompatibleVLMClient(
                    base_url=tcfg["base_url"],
                    api_key=tcfg["api_key"],
                    model=tcfg["model"],
                    privacy_guard=guard,
                    timeout_sec=float(tcfg.get("timeout_sec", 20.0)),
                )
                graph = await convert_sop_with_llm(
                    req.raw_text, vlm_client=client, title=req.title, fallback_to_heuristic=False
                )
                if graph is not None and graph.steps:
                    return graph.model_dump()
        graph = await convert_sop_with_llm(req.raw_text, vlm_client=None, title=req.title)
        assert graph is not None
        return graph.model_dump()

    @app.post("/api/sops")
    async def save_sop(sop: SOPGraph) -> dict[str, Any]:
        sop_repo.save(sop)
        return {"saved": True, "sop_id": sop.sop_id}

    # ---------- Session Lifecycle REST API ----------
    @app.get("/api/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {
            "active_session_ids": list(active_sessions.keys()),
            "sessions": SessionStore.list_sessions(resolved_data_dir),
        }

    @app.post("/api/sessions/start")
    async def start_session(req: StartSessionRequest) -> dict[str, Any]:
        sop = sop_repo.get(req.sop_id)
        if sop is None:
            raise HTTPException(status_code=404, detail=f"SOP not found: {req.sop_id}")

        tier_cfg = load_config(tier_profile=req.tier_profile)
        store = SessionStore(resolved_data_dir)

        prev_notes = ""
        if req.prev_session_id:
            prev_md = resolved_data_dir / "sessions" / req.prev_session_id / "notebook.md"
            if prev_md.exists():
                prev_notes = prev_md.read_text(encoding="utf-8")[:3000]

        loop = asyncio.get_running_loop()

        def on_async(payload: dict[str, Any]) -> None:
            sess = active_sessions.get(store.session_id)
            if sess is not None:
                loop.create_task(broadcast_dashboard(sess, payload))

        pipeline = HandLogPipeline(
            sop=sop,
            cfg=tier_cfg,
            store=store,
            user_mode=UserMode(req.user_mode),
            run_mode=RunMode(req.run_mode),
            allow_omission_in_research=req.allow_omission_in_research,
            save_raw_video=req.save_raw_video,
            on_async_update=on_async,
            previous_notes_text=prev_notes,
        )
        active_sessions[store.session_id] = ActiveSession(
            session_id=store.session_id,
            pipeline=pipeline,
            prev_session_id=req.prev_session_id,
        )
        # Pre-load SAM 2.1 weights asynchronously so the first VLM object lock never stalls video
        if (
            pipeline.tool_detector is not None
            and hasattr(pipeline.tool_detector, "warmup")
            and Path(getattr(pipeline.tool_detector, "model_name", "")).exists()
        ):
            loop.create_task(asyncio.to_thread(pipeline.tool_detector.warmup))
        # Pre-warm SOP step-transition & milestone TTS phrases into cache (~0ms step-transition TTS!)
        if req.tts_voice != "browser" and req.run_mode != "silent_record" and tts_engine._load_error is None:
            phrases: list[str] = []
            ordered_steps = sorted(sop.steps, key=lambda s: s.order)
            if ordered_steps:
                opening = pipeline.guidance_engine.make_step_briefing(ordered_steps[0], sop, 0.0, confidence=0.95)
                if opening and opening.text:
                    phrases.append(opening.text)
            for idx_s in range(len(ordered_steps) - 1):
                phrases.append(format_step_transition_tts(ordered_steps[idx_s], ordered_steps[idx_s + 1]))
            phrases.append("모든 단계를 완료했어요. 수고하셨습니다!")
            for st_s in ordered_steps:
                for sc in getattr(st_s, "sub_checks", []) or []:
                    if getattr(sc, "done_tts", ""):
                        phrases.append(sc.done_tts)
            if phrases and tts_engine.status.get("loaded"):
                loop.create_task(
                    asyncio.to_thread(tts_engine.prewarm_texts, phrases, req.tts_voice, tts_engine.default_speed)
                )
        return {
            "session_id": store.session_id,
            "sop": sop.model_dump(),
            "user_mode": req.user_mode,
            "run_mode": req.run_mode,
            "tier_profile": req.tier_profile,
            "save_raw_video": req.save_raw_video,
        }

    @app.post("/api/sessions/{session_id}/stop")
    async def stop_session(session_id: str) -> dict[str, Any]:
        sess = active_sessions.pop(session_id, None)
        if sess is None:
            raise HTTPException(status_code=404, detail="Active session not found")
        for t in list(sess.bg_audio_tasks):
            if not t.done():
                t.cancel()
        prev_store = (
            SessionStore(resolved_data_dir, session_id=sess.prev_session_id) if sess.prev_session_id else None
        )
        result = await sess.pipeline.finalize(prev_store=prev_store)
        # Persist generated next_run_tips back into the SOP for the next session's briefings
        if result.get("next_run_tips"):
            sess.pipeline.sop.next_run_tips.update(result["next_run_tips"])
            sop_repo.save(sess.pipeline.sop)
        await broadcast_dashboard(sess, {"type": "session_stopped", "summary": result})
        return result

    @app.post("/api/sessions/{session_id}/voice")
    async def inject_voice_text(session_id: str, req: VoiceTextRequest) -> dict[str, Any]:
        sess = active_sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Active session not found")
        out = await sess.pipeline.process_voice_text(req.text, ts=time.time())
        await broadcast_dashboard(sess, out)
        return out

    @app.post("/api/sessions/{session_id}/lock_target")
    async def lock_session_target(session_id: str, req: LockTargetRequest) -> dict[str, Any]:
        sess = active_sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Active session not found")
        hoi = sess.pipeline.hoi_analyzer
        if req.reset:
            hoi.reset_target_locks()
            if hasattr(sess.pipeline, "reset_unified_locks"):
                sess.pipeline.reset_unified_locks()
            return {"status": "reset", "locked": None}
        if req.nx is not None and req.ny is not None:
            locked = hoi.lock_target_at_point(float(req.nx), float(req.ny), ts=time.time())
            return {"status": "locked" if locked else "no_target_at_point", "locked": locked}
        return {"status": "noop", "locked": None}

    @app.post("/api/sessions/{session_id}/drawer_calibrate")
    async def calibrate_drawer_cabinet(session_id: str, req: DrawerCalibrateRequest) -> dict[str, Any]:
        sess = active_sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Active session not found")
        dt = sess.pipeline.drawer_tracker
        if dt is None:
            return {"status": "no_drawer_tracker"}
        if req.reset:
            dt.clear_manual_lock()
            return {"status": "auto_mode"}
        if req.corners and len(req.corners) == 4:
            ok = dt.set_manual_cabinet_corners([(float(p[0]), float(p[1])) for p in req.corners])
            return {"status": "manual_locked" if ok else "invalid_corners"}
        return {"status": "noop"}

    @app.post("/api/sessions/{session_id}/workspace_roi")
    async def set_session_workspace_roi(session_id: str, req: WorkspaceROIRequest) -> dict[str, Any]:
        sess = active_sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Active session not found")
        from handlog.core.schemas import BBox

        if req.clear or None in (req.x1, req.y1, req.x2, req.y2):
            sess.pipeline.hoi_analyzer.set_workspace_roi(None)
            return {"status": "cleared", "roi": None}
        box = BBox(
            x1=max(0.0, min(1.0, min(float(req.x1), float(req.x2)))),
            y1=max(0.0, min(1.0, min(float(req.y1), float(req.y2)))),
            x2=max(0.0, min(1.0, max(float(req.x1), float(req.x2)))),
            y2=max(0.0, min(1.0, max(float(req.y1), float(req.y2)))),
        )
        sess.pipeline.hoi_analyzer.set_workspace_roi(box)
        return {"status": "set", "roi": box.model_dump()}

    @app.post("/api/sessions/{session_id}/hazard_zone")
    async def set_session_hazard_zone(session_id: str, req: WorkspaceROIRequest) -> dict[str, Any]:
        sess = active_sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Active session not found")
        if req.clear or None in (req.x1, req.y1, req.x2, req.y2):
            sess.pipeline.hazard_zones = []
            return {"status": "cleared", "zones": []}
        hz = sess.pipeline.set_hazard_zone(float(req.x1), float(req.y1), float(req.x2), float(req.y2))
        return {"status": "set", "zone": hz}

    @app.post("/api/sessions/{session_id}/vlm_check")
    async def trigger_manual_vlm_check(session_id: str) -> dict[str, Any]:
        sess = active_sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Active session not found")
        out = await sess.pipeline.verify_current_step_with_vlm()
        await broadcast_dashboard(sess, out)
        return out

    @app.post("/api/sessions/{session_id}/feedback")
    async def save_post_run_feedback(session_id: str, req: GuidanceFeedbackRequest) -> dict[str, Any]:
        store = SessionStore(resolved_data_dir, session_id=session_id)
        if not store.root.exists():
            raise HTTPException(status_code=404, detail="Session not found")

        total = len(req.ratings)
        unnecessary = sum(1 for useful in req.ratings.values() if not useful)
        unnecessary_ratio = round(unnecessary / total, 4) if total else 0.0

        feedback_payload = {
            "ratings": req.ratings,
            "total_rated": total,
            "unnecessary_count": unnecessary,
            "unnecessary_ratio": unnecessary_ratio,
            "h1_unnecessary_pass": unnecessary_ratio <= 0.20,
            "review_duration_sec": req.review_duration_sec,
            "manual_note_duration_sec": req.manual_note_duration_sec,
            "survey_answers": req.survey_answers or {},
        }
        store.emit("post_run_feedback", feedback_payload)
        store.write_meta({"post_run_feedback": feedback_payload})
        return feedback_payload

    @app.post("/api/sessions/{session_id}/purge_video")
    async def purge_session_video(session_id: str) -> dict[str, Any]:
        store = SessionStore(resolved_data_dir, session_id=session_id)
        if not store.root.exists():
            raise HTTPException(status_code=404, detail="Session not found")
        return store.purge_raw_video()

    @app.get("/api/sessions/{session_id}/summary")
    async def get_session_summary(session_id: str) -> dict[str, Any]:
        store = SessionStore(resolved_data_dir, session_id=session_id)
        if not store.events_path.exists() and not store.meta_path.exists():
            raise HTTPException(status_code=404, detail="Session not found")
        meta = store.read_meta()
        sop = sop_repo.get(meta.get("sop_id", "")) or sop_repo.ensure_sample_exists()
        rows = [r.__dict__ for r in build_notebook_rows(sop, store)]
        guidances = [e.payload for e in store.read_events("guidance_emitted")]
        escalations = [e.payload for e in store.read_events("escalation")]
        return {
            "meta": meta,
            "sop": sop.model_dump(),
            "notebook_rows": rows,
            "guidances": guidances,
            "escalations": escalations,
        }

    @app.get("/api/sessions/{session_id}/download/{filename}")
    async def download_session_file(session_id: str, filename: str) -> FileResponse:
        allowed = {"notebook.md", "notebook.xlsx", "events.jsonl", "audit.json", "meta.json"}
        if filename not in allowed:
            raise HTTPException(status_code=400, detail="File not downloadable")
        fpath = resolved_data_dir / "sessions" / session_id / filename
        if not fpath.exists():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(fpath, filename=f"{session_id}_{filename}")

    # ---------- WebSocket Bridge (Phone / Laptop Camera + Audio -> Server -> Dashboard) ----------
    @app.websocket("/ws/dashboard/{session_id}")
    async def ws_dashboard(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        sess = active_sessions.get(session_id)
        if sess is None:
            await websocket.send_text(json.dumps({"type": "error", "message": "Session not active"}))
            await websocket.close()
            return
        sess.dashboard_clients.add(websocket)
        try:
            while True:
                msg = await websocket.receive_text()
                data = json.loads(msg)
                if data.get("type") == "voice_text" and data.get("text"):
                    out = await sess.pipeline.process_voice_text(str(data["text"]), ts=time.time())
                    await broadcast_dashboard(sess, out)
                elif data.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong", "ts": time.time()}))
        except WebSocketDisconnect:
            sess.dashboard_clients.discard(websocket)

    @app.websocket("/ws/ingest/{session_id}")
    async def ws_ingest(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        sess = active_sessions.get(session_id)
        if sess is None:
            await websocket.send_text(json.dumps({"type": "error", "message": "Session not active"}))
            await websocket.close()
            return

        async def _handle_audio_chunk(pcm_bytes: bytes) -> None:
            async with sess.audio_lock:
                voice_out = await sess.pipeline.process_audio_pcm(pcm_bytes, ts=time.time())
                if voice_out:
                    await broadcast_dashboard(sess, voice_out)

        try:
            while True:
                packet = await websocket.receive()
                if packet.get("type") == "websocket.disconnect":
                    break

                # Binary path: raw JPEG frame directly from browser canvas (no EXIF -> fast cv2 decode)
                if packet.get("bytes"):
                    jpeg_bytes = packet["bytes"]
                    img_rgb = await asyncio.to_thread(decode_jpeg_to_rgb, jpeg_bytes, False)
                    sess.frame_counter += 1
                    out = await sess.pipeline.process_frame(
                        img_rgb, ts=time.time(), frame_idx=sess.frame_counter, jpeg_bytes=jpeg_bytes
                    )
                    # Send ACK immediately so ingest pump never stalls behind a slow dashboard client
                    await websocket.send_text(json.dumps({"ack_frame": sess.frame_counter}))
                    asyncio.create_task(broadcast_dashboard(sess, out))
                    continue

                if packet.get("text"):
                    data = json.loads(packet["text"])
                    msg_type = data.get("type")
                    if msg_type == "frame" and data.get("jpeg_b64"):
                        jpeg_bytes = base64.b64decode(data["jpeg_b64"])
                        img_rgb = decode_jpeg_to_rgb(jpeg_bytes)
                        sess.frame_counter += 1
                        out = await sess.pipeline.process_frame(
                            img_rgb,
                            ts=float(data.get("ts") or time.time()),
                            frame_idx=sess.frame_counter,
                            jpeg_bytes=jpeg_bytes,
                        )
                        # If frame originated from /phone (adb reverse), include preview JPEG for laptop screen
                        if data.get("source") == "phone":
                            out["preview_jpeg_b64"] = data["jpeg_b64"]
                        await broadcast_dashboard(sess, out)
                    elif msg_type == "audio_pcm" and data.get("pcm_b64"):
                        # Run STT asynchronously so Whisper never stalls live video hand-contour frames
                        pcm_bytes = base64.b64decode(data["pcm_b64"])
                        t = asyncio.create_task(_handle_audio_chunk(pcm_bytes))
                        sess.bg_audio_tasks.add(t)
                        t.add_done_callback(sess.bg_audio_tasks.discard)
                    elif msg_type == "voice_text" and data.get("text"):
                        voice_out = await sess.pipeline.process_voice_text(str(data["text"]), ts=time.time())
                        await broadcast_dashboard(sess, voice_out)
        except WebSocketDisconnect:
            pass

    return app


app = create_app()


def main() -> None:
    import uvicorn

    cfg = load_config()
    uvicorn.run(
        "handlog.app:app",
        host=cfg["server"]["host"],
        port=int(cfg["server"]["port"]),
        reload=False,
    )


if __name__ == "__main__":
    main()
