"""End-to-end tests for HandLogPipeline, MD/Excel lab notebook export, Run Diff, and FastAPI server."""

from __future__ import annotations

import numpy as np
import openpyxl
import pytest
from fastapi.testclient import TestClient

from handlog.app import create_app
from handlog.core.config import load_config
from handlog.core.event_bus import SessionStore
from handlog.core.pipeline import HandLogPipeline
from handlog.core.schemas import (
    BBox,
    GestureType,
    HandMotionState,
    HandObservation,
    RunMode,
    ToolDetection,
    UserMode,
)
from handlog.sop.converter import create_sample_wetlab_sop


class StubHandTracker:
    def process(self, image_rgb, ts):
        hand = HandObservation(
            handedness="Right",
            bbox=BBox(x1=0.4, y1=0.4, x2=0.6, y2=0.6),
            state=HandMotionState.PAUSED,
            gesture=GestureType.NONE,
            confidence=0.95,
        )
        return [hand], HandMotionState.PAUSED, 1.5, GestureType.NONE

    def close(self):
        pass


class StubToolDetector:
    def configure_for_sop(self, sop):
        return ["metal spatula"]

    def detect(self, image_rgb):
        return [
            ToolDetection(
                prompt_label="metal spatula",
                ko_name="스패튀라",
                distinct_group="solid_tool",
                bbox=BBox(x1=0.42, y1=0.42, x2=0.58, y2=0.58),
                confidence=0.92,
            )
        ]


@pytest.mark.asyncio
async def test_full_pipeline_notebook_diff_and_video_purge(tmp_path) -> None:
    sop = create_sample_wetlab_sop()
    cfg = load_config(tier_profile="phone")
    img = np.zeros((120, 160, 3), dtype=np.uint8)

    # Run 1
    store1 = SessionStore(tmp_path, session_id="run_1")
    pipe1 = HandLogPipeline(
        sop=sop,
        cfg=cfg,
        store=store1,
        user_mode=UserMode.RESEARCH,
        run_mode=RunMode.SILENT_RECORD,
        save_raw_video=False,
        hand_tracker=StubHandTracker(),
        tool_detector=StubToolDetector(),
        await_escalation=True,
    )
    await pipe1.process_frame(img, ts=1.0, frame_idx=0)
    await pipe1.process_voice_text("0.48g", ts=2.0)
    await pipe1.process_voice_text("다음 단계", ts=5.0)
    await pipe1.process_voice_text("10mL", ts=8.0)
    res1 = await pipe1.finalize()
    assert res1["privacy_audit"]["zero_external_media_verified"] is True

    # Run 2 (intentional condition change on step 1 -> 0.55g + Q&A + diff against Run 1)
    store2 = SessionStore(tmp_path, session_id="run_2")
    pipe2 = HandLogPipeline(
        sop=sop,
        cfg=cfg,
        store=store2,
        user_mode=UserMode.ONBOARDING,
        run_mode=RunMode.FULL_GUIDANCE,
        save_raw_video=False,
        hand_tracker=StubHandTracker(),
        tool_detector=StubToolDetector(),
        await_escalation=True,
    )
    out_f = await pipe2.process_frame(img, ts=10.0, frame_idx=0)
    assert any(g["type"] == "step_briefing" for g in out_f["guidances"])

    out_v = await pipe2.process_voice_text("영점 오오 그램", ts=12.0)
    assert any(g["type"] == "value_diff_check" for g in out_v["guidances"])
    await pipe2.process_voice_text("네 바꿨어요", ts=13.0)

    out_qa = await pipe2.process_voice_text("이거 왜 해?", ts=14.0)
    assert any(g["type"] == "voice_qa" for g in out_qa["guidances"])

    # Create dummy raw_video.mp4 and verify one-click purge works
    store2.raw_video_path.write_bytes(b"fake_mp4")
    res2 = await pipe2.finalize(prev_store=store1)

    md_path = store2.root / "notebook.md"
    xlsx_path = store2.root / "notebook.xlsx"
    assert md_path.exists()
    assert xlsx_path.exists()
    assert "0.55g" in md_path.read_text(encoding="utf-8")
    assert res2["diff_rows"] is not None
    assert any(d["metrics_changed"] for d in res2["diff_rows"])

    wb = openpyxl.load_workbook(xlsx_path)
    assert "실험노트" in wb.sheetnames
    assert "이전실험비교" in wb.sheetnames

    purge_res = store2.purge_raw_video()
    assert purge_res["purged"] is True
    assert not store2.raw_video_path.exists()


def test_fastapi_routes_and_session_lifecycle(tmp_path) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    # All 5 UI pages load
    for route in ("/", "/phone", "/sop", "/label", "/review"):
        resp = client.get(route)
        assert resp.status_code == 200

    # SOP list & heuristic conversion
    sops = client.get("/api/sops").json()["sops"]
    assert len(sops) >= 1

    conv = client.post(
        "/api/sops/convert",
        json={"title": "테스트 SOP", "raw_text": "1. 정량: 스패튀라로 0.5g 정량\n2. 교반: 비커 3분 교반", "use_llm": False},
    )
    assert conv.status_code == 200
    assert len(conv.json()["steps"]) == 2

    # Start -> inject voice -> stop -> save feedback -> download notebook
    start = client.post(
        "/api/sessions/start",
        json={
            "sop_id": "wetlab_weighing_mixing_v1",
            "user_mode": "onboarding",
            "run_mode": "full_guidance",
            "tier_profile": "phone",
            "save_raw_video": False,
        },
    ).json()
    sid = start["session_id"]

    v = client.post(f"/api/sessions/{sid}/voice", json={"text": "0.55g"}).json()
    assert v["voice_event"]["metric_value"] == pytest.approx(0.55)

    stopped = client.post(f"/api/sessions/{sid}/stop").json()
    assert stopped["privacy_audit"]["external_media_bytes"] == 0

    fb = client.post(
        f"/api/sessions/{sid}/feedback",
        json={"ratings": {"g1": True, "g2": True, "g3": True, "g4": True, "g5": False}, "review_duration_sec": 45.0},
    ).json()
    assert fb["unnecessary_ratio"] == pytest.approx(0.20)
    assert fb["h1_unnecessary_pass"] is True

    dl = client.get(f"/api/sessions/{sid}/download/notebook.md")
    assert dl.status_code == 200


def test_websocket_bridge_ingest_and_dashboard(tmp_path) -> None:
    from handlog.ingest.video_source import encode_rgb_to_jpeg

    app = create_app(data_dir=tmp_path)
    client = TestClient(app)
    start = client.post(
        "/api/sessions/start",
        json={"sop_id": "wetlab_weighing_mixing_v1", "tier_profile": "phone", "save_raw_video": False},
    ).json()
    sid = start["session_id"]

    # 1) Test /ws/ingest binary JPEG frame + voice JSON ingestion
    sample_jpeg = encode_rgb_to_jpeg(np.full((64, 64, 3), 128, dtype=np.uint8))
    with client.websocket_connect(f"/ws/ingest/{sid}") as ws_in:
        ws_in.send_bytes(sample_jpeg)
        ack = ws_in.receive_json()
        assert ack["ack_frame"] == 1
        ws_in.send_json({"type": "voice_text", "text": "0.52g"})

    # 2) Test /ws/dashboard ping & voice_text round-trip on same event loop
    with client.websocket_connect(f"/ws/dashboard/{sid}") as ws_dash:
        ws_dash.send_json({"type": "ping"})
        assert ws_dash.receive_json()["type"] == "pong"
        ws_dash.send_json({"type": "voice_text", "text": "영점 사팔 그램"})
        voice_msg = ws_dash.receive_json()
        assert voice_msg["type"] == "voice_update"
        assert voice_msg["voice_event"]["metric_value"] == pytest.approx(0.48)
        assert voice_msg["privacy_audit"]["external_media_bytes"] == 0

    stop = client.post(f"/api/sessions/{sid}/stop").json()
    assert stop["privacy_audit"]["zero_external_media_verified"] is True

