"""Unified real-time & offline HandLog Coach pipeline orchestrator."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

import numpy as np

from handlog.addons.keyframe_saver import KeyframeSaver
from handlog.addons.notebook_exporter import (
    build_notebook_rows,
    export_excel_notebook,
    export_markdown_notebook,
)
from handlog.addons.run_comparator import compute_run_diff, summarize_diff_and_tips
from handlog.core.event_bus import SessionStore
from handlog.core.privacy_guard import PrivacyGuard
from handlog.core.schemas import (
    FramePerception,
    GuidanceMessage,
    HandMotionState,
    RunMode,
    SOPGraph,
    UserMode,
)
from handlog.guidance.engine import GuidanceEngine
from handlog.guidance.policy import GuidancePolicy
from handlog.ingest.audio_source import PCMChunkBuffer
from handlog.ingest.video_source import RawVideoRecorder, encode_rgb_to_jpeg
from handlog.perception.drawer_tracker import MarkerlessDrawerTracker
from handlog.perception.hand_tracker import MediaPipeHandTracker
from handlog.perception.hoi_analyzer import HOIAnalyzer
from handlog.perception.sam2_tracker import SAM2ToolTracker
from handlog.perception.stt_parser import KoreanRuleParser, LocalWhisperSTT
from handlog.perception.tool_detector import YOLOEToolDetector
from handlog.perception.unified_vision import UnifiedMotionArrowTracker, UnifiedVLMTrigger, build_som_image
from handlog.tracker.escalation import EscalationController
from handlog.tracker.viterbi_tracker import SOPViterbiTracker
from handlog.vlm.adapter import OpenAICompatibleVLMClient
from handlog.vlm.boundary_verifier import BoundaryVerifier
from handlog.vlm.qa_assistant import VoiceQAAssistant


def format_step_transition_tts(cur_step: Any, nxt_step: Any) -> str:
    """Concise, natural Korean step-transition briefing shared by live pipeline and TTS pre-warmer."""
    nxt_cue = f" {nxt_step.cautions[0]}" if getattr(nxt_step, "cautions", None) else ""
    return f"{cur_step.order}단계 완료! {nxt_step.order}단계, {nxt_step.name}.{nxt_cue}"


class HandLogPipeline:
    """Single source-of-truth pipeline shared by live WebSocket server and offline 3-tier benchmark."""

    def __init__(
        self,
        sop: SOPGraph,
        cfg: dict[str, Any],
        store: SessionStore,
        user_mode: UserMode | None = None,
        run_mode: RunMode | None = None,
        allow_omission_in_research: bool = False,
        save_raw_video: bool | None = None,
        hand_tracker: Any | None = None,
        tool_detector: Any | None = None,
        stt_engine: Any | None = None,
        tier2_verifier: BoundaryVerifier | None = None,
        tier3_verifier: BoundaryVerifier | None = None,
        qa_assistant: VoiceQAAssistant | None = None,
        on_async_update: Callable[[dict[str, Any]], None] | None = None,
        await_escalation: bool = False,
        previous_notes_text: str = "",
    ) -> None:
        self.sop = sop
        self.cfg = cfg
        self.store = store
        self.on_async_update = on_async_update
        self.await_escalation = await_escalation
        self.previous_notes_text = previous_notes_text

        sess_cfg = cfg.get("session", {})
        perc_cfg = cfg.get("perception", {})
        trk_cfg = cfg.get("tracker", {})
        esc_cfg = cfg.get("escalation", {})
        vlm_cfg = cfg.get("vlm", {})
        guid_cfg = cfg.get("guidance", {})

        self.user_mode = user_mode or UserMode(sess_cfg.get("user_mode", "research"))
        self.run_mode = run_mode or RunMode(sess_cfg.get("run_mode", "full_guidance"))
        self.save_raw_video = sess_cfg.get("save_raw_video", True) if save_raw_video is None else save_raw_video

        self.privacy_guard = PrivacyGuard(
            allow_external_media=bool(vlm_cfg.get("allow_external_media", False)),
            allow_external_text=bool(vlm_cfg.get("allow_external_text", False)),
            on_record=lambda rec: self.store.emit("network_audit", rec.model_dump(), ts=rec.ts),
        )

        # Tier 1 Perception: Unified (YOLOE 10ms + OpenCV KLT/motion) OR Legacy MediaPipe + YOLOE + OCR
        self.unified_mode = bool(perc_cfg.get("unified_mode", False)) and hand_tracker is None
        self.unified_tracker: UnifiedMotionArrowTracker | None = None
        self.hand_tracker: Any | None = None
        self.tool_detector: Any | None = None
        self.drawer_tracker: MarkerlessDrawerTracker | None = None

        if self.unified_mode:
            ucfg = perc_cfg.get("unified", {})
            self._unified_vp_only = bool(ucfg.get("vp_only_mode", True))
            self._last_vp_locate_attempt_ts: dict[str, float] = {}
            self.unified_tracker = UnifiedMotionArrowTracker(
                motion_active_thresh=float(ucfg.get("motion_active_thresh", 0.030)),
                motion_quiet_thresh=float(ucfg.get("motion_quiet_thresh", 0.016)),
                min_active_sec=float(ucfg.get("min_active_sec", 0.30)),
                settle_duration_sec=float(ucfg.get("settle_duration_sec", 0.55)),
                action_cooldown_sec=float(ucfg.get("action_cooldown_sec", 1.5)),
                locate_interval_sec=float(ucfg.get("locate_interval_sec", 2.2)),
                idle_check_sec=float(ucfg.get("idle_check_sec", 3.2)),
                anchor_ttl_sec=float(ucfg.get("anchor_ttl_sec", 10.0)),
            )
            if tool_detector is not None:
                self.tool_detector = tool_detector
                self.tool_detector.configure_for_sop(sop)
            elif bool(ucfg.get("use_yoloe", True)):
                tracker_backend = str(ucfg.get("tracker_backend", "yoloe")).strip().lower()
                if tracker_backend == "sam2":
                    sam2_cfg = perc_cfg.get("sam2", {})
                    self.tool_detector = SAM2ToolTracker(
                        model_name=str(sam2_cfg.get("model_name", "sam2.1_t.pt")),
                        imgsz=int(sam2_cfg.get("imgsz", 1024)),
                        max_obj_num=int(sam2_cfg.get("max_obj_num", 6)),
                        max_recent_mem=int(sam2_cfg.get("max_recent_mem", 2)),
                        recent_update_interval=int(sam2_cfg.get("recent_update_interval", 10)),
                        conf_threshold=float(sam2_cfg.get("conf_threshold", 0.30)),
                        device=str(sam2_cfg.get("device", "auto")),
                    )
                else:
                    yolo_cfg = perc_cfg.get("yoloe", {})
                    self.tool_detector = YOLOEToolDetector(
                        model_name=str(yolo_cfg.get("model_name", "yoloe-11s-seg.pt")),
                        conf_threshold=float(yolo_cfg.get("conf_threshold", 0.22)),
                        iou_threshold=float(yolo_cfg.get("iou_threshold", 0.45)),
                        device=str(yolo_cfg.get("device", "auto")),
                        include_glove_hand_prompts=False,
                        vp_only_mode=self._unified_vp_only,
                    )
                self.tool_detector.configure_for_sop(sop)
            self.hoi_analyzer = HOIAnalyzer()
        else:
            self._unified_vp_only = False
            self._last_vp_locate_attempt_ts = {}
            mp_cfg = perc_cfg.get("mediapipe", {})
            self.hand_tracker = hand_tracker or MediaPipeHandTracker(
                min_hand_detection_confidence=float(mp_cfg.get("min_hand_detection_confidence", 0.35)),
                min_tracking_confidence=float(mp_cfg.get("min_tracking_confidence", 0.35)),
                num_hands=int(mp_cfg.get("num_hands", 2)),
                pause_velocity_threshold=float(mp_cfg.get("pause_velocity_threshold", 0.035)),
                pause_duration_sec=float(mp_cfg.get("pause_duration_sec", 1.2)),
                thumb_debounce_sec=float(mp_cfg.get("thumb_debounce_sec", 0.6)),
                clahe_preprocess=bool(mp_cfg.get("clahe_preprocess", False)),
                gesture_model_path=mp_cfg.get("gesture_model_path"),
            )

            yolo_cfg = perc_cfg.get("yoloe", {})
            self.tool_detector = tool_detector or YOLOEToolDetector(
                model_name=str(yolo_cfg.get("model_name", "yoloe-11s-seg.pt")),
                conf_threshold=float(yolo_cfg.get("conf_threshold", 0.25)),
                iou_threshold=float(yolo_cfg.get("iou_threshold", 0.45)),
                device=str(yolo_cfg.get("device", "auto")),
            )
            self.tool_detector.configure_for_sop(sop)

            hoi_cfg = perc_cfg.get("hoi", {})
            self.hoi_analyzer = HOIAnalyzer(
                proximity_threshold=float(hoi_cfg.get("proximity_threshold", 0.18)),
                edge_gap_threshold=float(hoi_cfg.get("edge_gap_threshold", 0.045)),
                smooth_window_frames=int(hoi_cfg.get("smooth_window_frames", 5)),
            )

            # Optional Markerless Planar Drawer Tracker (activated when SOP defines drawer_ref_image & drawer_slots)
            if sop.drawer_ref_image and sop.drawer_slots:
                from pathlib import Path as _Path

                ref_p = _Path(sop.drawer_ref_image)
                if not ref_p.is_absolute():
                    ref_p = _Path(__file__).resolve().parents[3] / ref_p
                if ref_p.exists():
                    self.drawer_tracker = MarkerlessDrawerTracker(
                        ref_image_path=ref_p,
                        drawer_slots=sop.drawer_slots,
                        require_vlm_confirm=bool(esc_cfg.get("enable_tier2", True)),
                    )

        stt_cfg = perc_cfg.get("stt", {})
        self.rule_parser = KoreanRuleParser()
        self.stt_engine = stt_engine or LocalWhisperSTT(
            model_size=str(stt_cfg.get("model_size", "small")),
            device=str(stt_cfg.get("device", "auto")),
            compute_type=str(stt_cfg.get("compute_type", "int8")),
            language=str(stt_cfg.get("language", "ko")),
            vad_filter=bool(stt_cfg.get("vad_filter", True)),
        )
        if hasattr(self.stt_engine, "configure_for_sop"):
            self.stt_engine.configure_for_sop(sop)
        self.pcm_buffer = PCMChunkBuffer(
            sample_rate=int(stt_cfg.get("sample_rate", 16000)),
            chunk_sec=float(stt_cfg.get("chunk_sec", 2.0)),
        )

        # SOP Graph Viterbi Tracker
        self.tracker = SOPViterbiTracker(
            sop=sop,
            tool_weight=float(trk_cfg.get("tool_weight", 2.2)),
            zone_weight=float(trk_cfg.get("zone_weight", 1.2)),
            voice_weight=float(trk_cfg.get("voice_weight", 3.0)),
            vlm_weight=float(trk_cfg.get("vlm_weight", 4.0)),
            stay_prob=float(trk_cfg.get("stay_prob", 0.78)),
            advance_prob=float(trk_cfg.get("advance_prob", 0.16)),
            skip_prob=float(trk_cfg.get("skip_prob", 0.04)),
            back_prob=float(trk_cfg.get("back_prob", 0.02)),
            high_conf_threshold=float(trk_cfg.get("high_conf_threshold", 0.78)),
            low_conf_threshold=float(trk_cfg.get("low_conf_threshold", 0.48)),
            completion_threshold=float(trk_cfg.get("completion_threshold", 0.65)),
            stale_response_sec=float(esc_cfg.get("stale_response_sec", 12.0)),
            min_dwell_sec=float(trk_cfg.get("min_dwell_sec", 2.0)),
        )

        # Tier 2 & Tier 3 VLM clients (OpenAI-compatible: Ollama / vLLM / custom)
        t2_cfg = vlm_cfg.get("tier2", {})
        t3_cfg = vlm_cfg.get("tier3", {})
        self._vlm_bbox_format = str(t2_cfg.get("bbox_format", "yxyx")).strip().lower()
        self.tier2_client = OpenAICompatibleVLMClient(
            base_url=str(t2_cfg.get("base_url", "http://127.0.0.1:11434/v1")),
            api_key=str(t2_cfg.get("api_key", "ollama")),
            model=str(t2_cfg.get("model", "qwen3-vl:2b")),
            privacy_guard=self.privacy_guard,
            timeout_sec=float(t2_cfg.get("timeout_sec", 15.0)),
            temperature=float(t2_cfg.get("temperature", 0.1)),
            enable_thinking=t2_cfg.get("enable_thinking", None),
            frequency_penalty=float(t2_cfg.get("frequency_penalty", 0.2)),
        )
        self.tier3_client = OpenAICompatibleVLMClient(
            base_url=str(t3_cfg.get("base_url", "http://127.0.0.1:11434/v1")),
            api_key=str(t3_cfg.get("api_key", "ollama")),
            model=str(t3_cfg.get("model", "qwen3.5:35b-a3b")),
            privacy_guard=self.privacy_guard,
            timeout_sec=float(t3_cfg.get("timeout_sec", 45.0)),
            temperature=float(t3_cfg.get("temperature", 0.2)),
            enable_thinking=t3_cfg.get("enable_thinking", None),
            frequency_penalty=float(t3_cfg.get("frequency_penalty", 0.2)),
        )

        self.escalation = EscalationController(
            enable_tier2=bool(esc_cfg.get("enable_tier2", True)),
            enable_tier3=bool(esc_cfg.get("enable_tier3", True)),
            enable_tier4_confirm=bool(esc_cfg.get("enable_tier4_confirm", True)),
            tier2_verifier=tier2_verifier or BoundaryVerifier(self.tier2_client, tier=2),
            tier3_verifier=tier3_verifier or BoundaryVerifier(self.tier3_client, tier=3),
            tier2_min_interval_sec=float(esc_cfg.get("tier2_min_interval_sec", 12.0)),
            tier2_vlm_conf_threshold=float(esc_cfg.get("tier2_vlm_conf_threshold", 0.65)),
            tier4_step_cooldown_sec=float(esc_cfg.get("tier4_step_cooldown_sec", 30.0)),
            max_keyframes_per_check=int(esc_cfg.get("max_keyframes_per_check", 4)),
        )

        self.qa_assistant = qa_assistant or VoiceQAAssistant(
            client=self.tier3_client if bool(esc_cfg.get("enable_tier3", True)) else None,
            fallback_client=self.tier2_client if bool(esc_cfg.get("enable_tier2", True)) else None,
        )

        # Guidance Engine & Policy 4.2
        self.guidance_engine = GuidanceEngine(
            conditional_wrong_tool=bool(guid_cfg.get("conditional_wrong_tool", False)),
            conditional_completion_vlm=bool(guid_cfg.get("conditional_completion_vlm", False)),
        )
        self.guidance_policy = GuidancePolicy(
            user_mode=self.user_mode,
            run_mode=self.run_mode,
            cooldown_sec=float(guid_cfg.get("cooldown_sec", 10.0)),
            defer_while_moving=bool(guid_cfg.get("defer_while_moving", True)),
            max_defer_sec=float(guid_cfg.get("max_defer_sec", 8.0)),
            screen_only_conf_threshold=float(guid_cfg.get("screen_only_conf_threshold", 0.60)),
            allow_omission_in_research=allow_omission_in_research,
        )

        # Add-on recorders
        self.keyframe_saver = KeyframeSaver(self.store, min_interval_sec=2.0)
        self.video_recorder = RawVideoRecorder(
            output_path=self.store.raw_video_path,
            fps=float(perc_cfg.get("target_fps", 12.0)),
            enabled=self.save_raw_video,
        )

        self._started_ts: float | None = None
        self._last_ts: float = 0.0
        self._last_hand_motion = HandMotionState.ABSENT
        self._last_highlights: list[Any] = []
        self._last_held_tools: list[str] = []
        self._last_frame_jpeg: bytes | None = None
        self._last_frame_rgb: np.ndarray | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self.emitted_guidances: list[GuidanceMessage] = []
        self.hazard_zones: list[dict[str, Any]] = [dict(hz) for hz in (sop.hazard_zones or [])]
        self._last_hazard_alert_ts: dict[str, float] = {}
        self._bench_vlm_running: bool = False
        self._last_bench_vlm_ts: float = -1e9
        self._last_unified_confirm_ts: dict[str, float] = {}
        self._initial_briefed: bool = False
        self._announced_milestones: set[tuple[str, str]] = set()

        self.store.write_meta(
            {
                "sop_id": sop.sop_id,
                "sop_title": sop.title,
                "user_mode": self.user_mode.value,
                "run_mode": self.run_mode.value,
                "tier_profile": sess_cfg.get("tier_profile", "upper"),
                "save_raw_video": self.save_raw_video,
                "status": "running",
            }
        )

    async def process_frame(
        self,
        image_rgb: np.ndarray,
        ts: float,
        frame_idx: int,
        jpeg_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Process one video frame through Tier 1 perception, Viterbi tracker, and guidance."""
        t0 = time.perf_counter()
        if self._started_ts is None:
            self._started_ts = ts
        self._last_ts = ts

        if self.save_raw_video:
            await asyncio.to_thread(self.video_recorder.write, image_rgb, ts)

        if self.unified_mode and self.unified_tracker is not None:
            return await self._process_frame_unified(image_rgb, ts, frame_idx, jpeg_bytes=jpeg_bytes)

        # 1) Tier 1 perception: run MediaPipe (CPU) + YOLOE-seg (GPU) in parallel across ALL steps
        # so real visual-prompt soldering iron detection works across Step 1 (drawers) & Steps 2-5 (bench)!
        cur_step_pre = self.tracker.current_step
        is_drawer_phase = bool(
            self.drawer_tracker is not None
            and cur_step_pre is not None
            and (cur_step_pre.phase == "drawer" or bool(cur_step_pre.target_drawer_ids))
        )
        need_yoloe = (not is_drawer_phase) or bool(self.sop.visual_hazards)

        if not need_yoloe:
            mp_res = await asyncio.to_thread(self.hand_tracker.process, image_rgb, ts)
            tools, glove_boxes = [], []
            detected_hazards: list[dict[str, Any]] = []
        else:
            def _run_tools() -> tuple[list[Any], list[Any]]:
                if hasattr(self.tool_detector, "detect_with_hands"):
                    return self.tool_detector.detect_with_hands(image_rgb)
                return self.tool_detector.detect(image_rgb), []

            mp_res, tool_res = await asyncio.gather(
                asyncio.to_thread(self.hand_tracker.process, image_rgb, ts),
                asyncio.to_thread(_run_tools),
            )
            tools, glove_boxes = tool_res
            detected_hazards = list(getattr(self.tool_detector, "last_hazards", []))
            if is_drawer_phase:
                # Keep drawer phase focused on drawer AR + real soldering iron hazard (no bench tool clutter)
                tools = []

        hands, hand_motion, paused_sec, confirmed_gesture = mp_res

        if not hands and glove_boxes and hasattr(self.hand_tracker, "synthesize_from_boxes"):
            hands, hand_motion, paused_sec, confirmed_gesture = self.hand_tracker.synthesize_from_boxes(glove_boxes, ts)
        elif hands and glove_boxes and len(hands) < 2 and hasattr(self.hand_tracker, "synthesize_from_boxes"):
            # Merge a non-overlapping second gloved hand if MediaPipe only caught one hand
            def _iou(a: Any, b: Any) -> float:
                ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
                ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                return inter / max(1e-6, a.area + b.area - inter) if inter > 0 else 0.0

            extra_gloves = [gb for gb in glove_boxes if all(_iou(gb[0], h.bbox) < 0.20 for h in hands)]
            if extra_gloves:
                extra_hands, _, _, _ = self.hand_tracker.synthesize_from_boxes(extra_gloves[: 2 - len(hands)], ts)
                used_sides = {h.handedness for h in hands}
                for eh in extra_hands:
                    if eh.handedness in used_sides:
                        eh.handedness = "Left" if eh.handedness == "Right" else "Right"
                    hands.append(eh)

        # Markerless Korean OCR + 0.6ms KLT Drawer Tracker during drawer steps
        drawer_overlay: dict[str, Any] | None = None
        pending_vlm_picks: list[dict[str, Any]] = []
        pending_vlm_labels: list[dict[str, Any]] = []
        if is_drawer_phase and self.drawer_tracker is not None and cur_step_pre is not None:
            drawer_overlay = await asyncio.to_thread(
                self.drawer_tracker.process,
                image_rgb,
                hands,
                cur_step_pre.target_drawer_ids,
                ts,
            )
            pending_vlm_picks = drawer_overlay.pop("pending_vlm_picks", [])
            pending_vlm_labels = drawer_overlay.pop("pending_vlm_labels", [])

        if hasattr(self.hoi_analyzer, "stabilize_tools"):
            tools = self.hoi_analyzer.stabilize_tools(tools, hands, ts, sop=self.sop)
        held_tools, active_zone = self.hoi_analyzer.analyze(hands, tools, self.sop)
        held_by_hand = dict(getattr(self.hoi_analyzer, "last_held_by_hand", {}))
        lifted_tools = list(getattr(self.hoi_analyzer, "last_lifted_tools", []))
        inf_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._last_hand_motion = hand_motion

        perception = FramePerception(
            ts=ts,
            frame_idx=frame_idx,
            hands=hands,
            tools=tools,
            held_tools=held_tools,
            held_by_hand=held_by_hand,
            lifted_tools=lifted_tools,
            drawer_visible=bool(drawer_overlay and drawer_overlay.get("visible")),
            picked_drawers=list(drawer_overlay.get("picked_ids", [])) if drawer_overlay else [],
            active_zone=active_zone,
            hand_motion_state=hand_motion,
            hand_paused_sec=paused_sec,
            confirmed_gesture=confirmed_gesture,
            inference_ms=inf_ms,
        )
        self.store.emit("frame_perception", perception.model_dump(), ts=ts)

        # Keep VLM keyframe ring buffer fresh
        kf_jpeg = jpeg_bytes or encode_rgb_to_jpeg(image_rgb, max_side=640, quality=78)
        self._last_frame_jpeg = kf_jpeg
        self.escalation.push_keyframe(ts, kf_jpeg)

        # 2) Viterbi SOP step tracking
        prev_completed = set(self.tracker.state.completed_steps)
        tick = self.tracker.update_frame(perception)
        self.store.emit("tracker_state", tick.state.model_dump(), ts=ts)
        newly_all_done = (
            self.sop.strict_sequential
            and len(self.sop.steps) > 0
            and len(tick.state.completed_steps) == len(self.sop.steps)
            and len(prev_completed) < len(self.sop.steps)
        )

        # 3) Save keyframes on step transition or hand pause
        transition_occurred = tick.transitioned_to is not None
        if transition_occurred:
            self.keyframe_saver.save(kf_jpeg, ts, tick.transitioned_to, reason="step_boundary", force=True)
        elif hand_motion == HandMotionState.PAUSED and self.tracker.active_work_sec() >= 1.0:
            self.keyframe_saver.save(kf_jpeg, ts, tick.state.current_step_id, reason="hand_pause", force=False)

        # 4) Compute highlights & generate Tier 1 guidance candidates (< 1s)
        highlights = self.guidance_engine.compute_highlight_boxes(self.sop, tick.state, perception)
        self._last_highlights = highlights
        self._last_held_tools = held_tools

        candidates: list[GuidanceMessage] = []
        cur_step = self.tracker.current_step
        if newly_all_done and cur_step is not None:
            from handlog.core.schemas import GuidanceChannel, GuidancePriority, GuidanceType
            from handlog.guidance.engine import _new_gid

            candidates.append(
                GuidanceMessage(
                    guidance_id=_new_gid(),
                    ts=ts,
                    created_ts=ts,
                    type=GuidanceType.STEP_BRIEFING,
                    step_id=cur_step.id,
                    text="모든 단계를 완료했어요. 수고하셨습니다!",
                    channel=GuidanceChannel.AUDIO_AND_SCREEN,
                    priority=GuidancePriority.CONFIRM,
                    confidence=1.0,
                )
            )
        elif cur_step is not None and (frame_idx == 0 or transition_occurred):
            brief = self.guidance_engine.make_step_briefing(
                cur_step, self.sop, ts, confidence=max(0.75, tick.state.current_step_confidence)
            )
            if brief:
                candidates.append(brief)
        elif drawer_overlay and drawer_overlay.get("newly_picked") and cur_step is not None:
            # Speak friendly next-drawer cue when one of several slots in the current step is picked
            picked_id = drawer_overlay["newly_picked"][0]
            picked_lbl = (self.sop.drawer_slots.get(picked_id) or {}).get("label", picked_id)
            rem = [s for s in drawer_overlay.get("slots", []) if not s.get("picked")]
            if rem:
                nxt = rem[0]
                from handlog.core.schemas import GuidanceChannel, GuidancePriority, GuidanceType
                from handlog.guidance.engine import _new_gid

                hint = f" ({nxt['position_hint']})" if nxt.get("position_hint") else ""
                candidates.append(
                    GuidanceMessage(
                        guidance_id=_new_gid(),
                        ts=ts,
                        created_ts=ts,
                        type=GuidanceType.TARGET_OBJECT_HIGHLIGHT,
                        step_id=cur_step.id,
                        text=f"{picked_lbl} 확인했어요. 다음은 {nxt['label']}{hint} 칸에서 꺼내 주세요.",
                        channel=GuidanceChannel.AUDIO_AND_SCREEN,
                        priority=GuidancePriority.INFO,
                        confidence=0.95,
                    )
                )
        elif cur_step is not None and highlights:
            # Speak directional cue ("오른손 앞쪽") once per step when target tool is visible & not yet held
            dir_cue = self.guidance_engine.make_target_direction_cue(highlights, cur_step, held_tools, ts)
            if dir_cue:
                candidates.append(dir_cue)

        for omit_id in tick.newly_suspected_omissions:
            omit_step = self.sop.get_step(omit_id)
            if omit_step:
                q = self.guidance_engine.make_omission_question(omit_step, ts)
                candidates.append(q)
                self.tracker.register_pending_question("omission", omit_id, ts)

        for exited_id, missing_label in tick.missing_metrics_on_exit:
            rem = self.guidance_engine.make_missing_record_remind(exited_id, missing_label, ts)
            if rem is not None:
                candidates.append(rem)

        if tick.wrong_tool_detected and cur_step is not None:
            wt = self.guidance_engine.make_wrong_tool_notice(
                tick.wrong_tool_detected[0], tick.wrong_tool_detected[1], cur_step.id, ts
            )
            if wt:
                candidates.append(wt)

        candidates.extend(self.guidance_engine.check_timers_and_safety(self.sop, tick.state, ts))

        # All-step physical hazard proximity check (real YOLOE-detected soldering iron + optional user-pinned zones)
        hazard_overlays, hazard_alerts = self._evaluate_hazard_zones(
            hands, cur_step, ts, detected_hazards=detected_hazards
        )
        candidates.extend(hazard_alerts)

        decision = self.guidance_policy.evaluate(
            candidates, now_ts=ts, hand_motion_state=hand_motion, current_step_id=tick.state.current_step_id
        )
        for msg in decision.emitted:
            self.emitted_guidances.append(msg)
            self.store.emit("guidance_emitted", msg.model_dump(), ts=ts)
        for smsg in decision.suppressed:
            self.store.emit("guidance_suppressed", smsg.model_dump(), ts=ts)

        # 5) Dispatch async Tier 2 VLM label cross-checks (~90ms) & drawer action verifications (~400ms)
        for litem in pending_vlm_labels:
            coro_lbl = self._verify_drawer_label_with_vlm(
                slot_id=str(litem["slot_id"]),
                target_label=str(litem["target_label"]),
                options=list(litem["options"]),
                label_jpeg=litem["label_jpeg"],
                trigger_ts=ts,
            )
            if self.await_escalation:
                await coro_lbl
            else:
                task_l = asyncio.create_task(coro_lbl)
                self._bg_tasks.add(task_l)
                task_l.add_done_callback(self._bg_tasks.discard)

        for pitem in pending_vlm_picks:
            coro_pick = self._verify_drawer_pick_with_vlm(
                slot_id=str(pitem["slot_id"]),
                label=str(pitem["label"]),
                frames=list(pitem["frames"]),
                trigger_ts=ts,
            )
            if self.await_escalation:
                await coro_pick
            else:
                task_p = asyncio.create_task(coro_pick)
                self._bg_tasks.add(task_p)
                task_p.add_done_callback(self._bg_tasks.discard)

        # 5.5) Step 2 automatic Tier 2 VLM placement judge ONLY after YOLOE detects BOTH resting boards (comp >= 0.55)
        if (
            cur_step is not None
            and cur_step.vlm_verify_complete
            and cur_step.id not in self.tracker.state.completed_steps
            and self.escalation.enable_tier2
            and not perception.drawer_visible
            and tick.state.completion_confidences.get(cur_step.id, 0.0) >= 0.55
            and not self._bench_vlm_running
            and (ts - self._last_bench_vlm_ts) >= 2.8
        ):
            self._bench_vlm_running = True
            self._last_bench_vlm_ts = ts
            coro_bench = self._verify_bench_placement_with_vlm(cur_step, kf_jpeg, ts)
            if self.await_escalation:
                await coro_bench
            else:
                task_b = asyncio.create_task(coro_bench)
                self._bg_tasks.add(task_b)
                task_b.add_done_callback(self._bg_tasks.discard)

        # 6) Check escalation trigger (Tier 2 -> Tier 3 -> Tier 4)
        should_esc, esc_reason = self.escalation.should_escalate(perception, self.tracker, transition_occurred)
        if should_esc:
            coro = self._run_escalation_task(esc_reason, ts)
            if self.await_escalation:
                await coro
            else:
                task = asyncio.create_task(coro)
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)

        guid_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "type": "frame_update",
            "ts": ts,
            "frame_idx": frame_idx,
            "perception": {
                "hands": [h.model_dump() for h in hands],
                "tools": [
                    {"ko_name": t.ko_name, "bbox": t.bbox.model_dump(), "confidence": t.confidence}
                    for t in tools
                ],
                "held_tools": held_tools,
                "held_by_hand": held_by_hand,
                "lifted_tools": lifted_tools,
                "active_zone": active_zone,
                "hand_motion_state": hand_motion.value,
                "confirmed_gesture": confirmed_gesture.value,
                "inference_ms": inf_ms,
                "pipeline_latency_ms": guid_latency_ms,
            },
            "highlight_boxes": [b.model_dump() for b in highlights],
            "drawer_overlay": drawer_overlay,
            "hazard_overlays": hazard_overlays,
            "workspace_roi": self.hoi_analyzer.workspace_roi.model_dump() if self.hoi_analyzer.workspace_roi else None,
            "tracker_state": self.tracker.state.model_dump(),
            "guidances": [g.model_dump() for g in decision.emitted],
            "escalation_stats": self.escalation.stats(max(1.0, self._last_ts - (self._started_ts or ts))),
            "privacy_audit": self.privacy_guard.summary(),
        }

    def reset_unified_locks(self) -> None:
        """Clear Gemma-4 Visual Prompt self-locks and rejected decoy zones."""
        if self.unified_tracker is not None:
            self.unified_tracker.clear_anchors()
        if self.tool_detector is not None and hasattr(self.tool_detector, "clear_visual_prompts"):
            self.tool_detector.clear_visual_prompts()
        self._last_vp_locate_attempt_ts.clear()

    async def _process_frame_unified(
        self,
        image_rgb: np.ndarray,
        ts: float,
        frame_idx: int,
        jpeg_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Unified 2-Tier frame path: Tier 1 (YOLOE 10ms VP + OpenCV KLT/motion) + Tier 2 (Gemma-4 ~0.9s SoM)."""
        from handlog.core.schemas import GuidanceChannel, GuidancePriority, GuidanceType
        from handlog.guidance.engine import _new_gid

        t0 = time.perf_counter()
        assert self.unified_tracker is not None
        cur_step_pre = self.tracker.current_step
        is_drawer_step = bool(cur_step_pre is not None and cur_step_pre.target_drawer_ids)

        if cur_step_pre is not None:
            init_guide = cur_step_pre.cautions[0] if cur_step_pre.cautions else cur_step_pre.name
            if is_drawer_step:
                rem0 = [sid for sid in cur_step_pre.target_drawer_ids if sid not in self.unified_tracker.picked_drawers]
                if rem0:
                    sp0 = self.sop.drawer_slots.get(rem0[0]) or {}
                    lbl0 = sp0.get("label", rem0[0])
                    hint0 = f" ({sp0['position_hint']})" if sp0.get("position_hint") else ""
                    init_guide = f"{lbl0}{hint0} 서랍을 가까이 비춰 꺼내 주세요"
            self.unified_tracker.reset_for_step(cur_step_pre.id, initial_guide=init_guide)

        kf_jpeg = jpeg_bytes or encode_rgb_to_jpeg(image_rgb, max_side=960, quality=82)
        self._last_frame_jpeg = kf_jpeg
        self._last_frame_rgb = image_rgb
        self.escalation.push_keyframe(ts, kf_jpeg)

        # Tier 1a: Live 30 FPS YOLOE-11s-seg (~10ms) for bench/desk steps (skipped on Korean drawer steps)
        tools: list[Any] = []
        step_target_names: list[str] = []
        if (not is_drawer_step) and self.tool_detector is not None and cur_step_pre is not None:
            tools = await asyncio.to_thread(self.tool_detector.detect, image_rgb)
            step_target_names = [t.ko_name for t in cur_step_pre.target_tools]
            if getattr(cur_step_pre, "placement_anchor", None):
                pa = str(cur_step_pre.placement_anchor)
                if pa not in step_target_names:
                    step_target_names.append(pa)
            # For placement steps referencing prior items (e.g. 마우스 양쪽 배치), also allow prior tools
            if getattr(cur_step_pre, "placement_anchor", None):
                for s in self.sop.steps:
                    if s.order < cur_step_pre.order:
                        for t in s.target_tools:
                            if t.ko_name not in step_target_names:
                                step_target_names.append(t.ko_name)
            vp_locked = {
                n for n in step_target_names
                if hasattr(self.tool_detector, "is_visual_locked") and self.tool_detector.is_visual_locked(n)
            }
            self.unified_tracker.update_yoloe_detections(tools, step_target_names, ts, vp_locked_names=vp_locked)

        allow_trigger = bool(
            cur_step_pre is not None
            and cur_step_pre.id not in self.tracker.state.completed_steps
            and self.escalation.enable_tier2
        )
        expected_targets = 1 if is_drawer_step else max(1, len(step_target_names))
        ures = await asyncio.to_thread(
            self.unified_tracker.process, image_rgb, ts, kf_jpeg, allow_trigger, expected_targets
        )
        inf_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        motion_map = {
            "active": HandMotionState.MOVING,
            "settling": HandMotionState.PAUSED,
            "idle": HandMotionState.ABSENT,
        }
        hand_motion = motion_map.get(ures.motion_state, HandMotionState.ABSENT)
        self._last_hand_motion = hand_motion

        drawer_overlay: dict[str, Any] | None = None
        if is_drawer_step and cur_step_pre is not None:
            picked_set = self.unified_tracker.picked_drawers
            drawer_overlay = {
                "visible": len(ures.overlay.get("arrows", [])) > 0,
                "mode": "unified_gemma4",
                "inliers": 0,
                "manual_locked": False,
                "picked_ids": sorted(picked_set),
                "ocr_texts": [],
                "slots": [
                    {
                        "id": sid,
                        "label": (self.sop.drawer_slots.get(sid) or {}).get("label", sid),
                        "position_hint": (self.sop.drawer_slots.get(sid) or {}).get("position_hint", ""),
                        "picked": sid in picked_set,
                    }
                    for sid in cur_step_pre.target_drawer_ids
                ],
            }

        perception = FramePerception(
            ts=ts,
            frame_idx=frame_idx,
            hands=[],
            tools=[],
            held_tools=[],
            drawer_visible=bool(is_drawer_step),
            picked_drawers=sorted(self.unified_tracker.picked_drawers) if is_drawer_step else [],
            hand_motion_state=hand_motion,
            hand_paused_sec=0.0,
            inference_ms=inf_ms,
        )
        self.store.emit("frame_perception", perception.model_dump(), ts=ts)

        prev_completed = set(self.tracker.state.completed_steps)
        tick = self.tracker.update_frame(perception)
        self.store.emit("tracker_state", tick.state.model_dump(), ts=ts)
        newly_all_done = (
            self.sop.strict_sequential
            and len(self.sop.steps) > 0
            and len(tick.state.completed_steps) == len(self.sop.steps)
            and len(prev_completed) < len(self.sop.steps)
        )
        transition_occurred = tick.transitioned_to is not None
        if transition_occurred:
            self.keyframe_saver.save(kf_jpeg, ts, tick.transitioned_to, reason="step_boundary", force=True)

        candidates: list[GuidanceMessage] = []
        cur_step = self.tracker.current_step
        if newly_all_done and cur_step is not None:
            candidates.append(
                GuidanceMessage(
                    guidance_id=_new_gid(),
                    ts=ts,
                    created_ts=ts,
                    type=GuidanceType.STEP_BRIEFING,
                    step_id=cur_step.id,
                    text="모든 단계를 완료했어요. 수고하셨습니다!",
                    channel=GuidanceChannel.AUDIO_AND_SCREEN,
                    priority=GuidancePriority.CONFIRM,
                    confidence=1.0,
                )
            )
        elif cur_step is not None and (not self._initial_briefed or transition_occurred):
            self._initial_briefed = True
            brief = self.guidance_engine.make_step_briefing(
                cur_step, self.sop, ts, confidence=max(0.85, tick.state.current_step_confidence)
            )
            if brief:
                candidates.append(brief)

        candidates.extend(self.guidance_engine.check_timers_and_safety(self.sop, tick.state, ts))
        decision = self.guidance_policy.evaluate(
            candidates, now_ts=ts, hand_motion_state=hand_motion, current_step_id=tick.state.current_step_id
        )
        for msg in decision.emitted:
            self.emitted_guidances.append(msg)
            self.store.emit("guidance_emitted", msg.model_dump(), ts=ts)
        for smsg in decision.suppressed:
            self.store.emit("guidance_suppressed", smsg.model_dump(), ts=ts)

        # Dispatch Tier 2 Gemma-4-31B (~0.8-1.1s compact SoM completion + guide)
        if ures.trigger is not None and cur_step is not None and cur_step.id not in self.tracker.state.completed_steps:
            busy_label = (
                "Gemma-4 완료 판정 중..."
                if ures.trigger.reason == "action_settled"
                else "Gemma-4 확인 중..."
            )
            self.unified_tracker.set_vlm_busy(True, status_text=busy_label)
            ures.overlay["vlm_busy"] = True
            ures.overlay["status_text"] = busy_label
            coro = self._run_unified_gemma4_step(cur_step, ures.trigger)
            if self.await_escalation:
                await coro
            else:
                task = asyncio.create_task(coro)
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)

        guid_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "type": "frame_update",
            "ts": ts,
            "frame_idx": frame_idx,
            "perception": {
                "hands": [],
                "tools": [
                    {"ko_name": t.ko_name, "bbox": t.bbox.model_dump(), "confidence": t.confidence}
                    for t in tools
                ],
                "held_tools": [],
                "held_by_hand": {},
                "lifted_tools": [],
                "active_zone": None,
                "hand_motion_state": hand_motion.value,
                "confirmed_gesture": "NONE",
                "inference_ms": inf_ms,
                "pipeline_latency_ms": guid_latency_ms,
            },
            "highlight_boxes": [],
            "drawer_overlay": drawer_overlay,
            "unified_overlay": ures.overlay,
            "hazard_overlays": [],
            "workspace_roi": None,
            "tracker_state": self.tracker.state.model_dump(),
            "guidances": [g.model_dump() for g in decision.emitted],
            "escalation_stats": self.escalation.stats(max(1.0, self._last_ts - (self._started_ts or ts))),
            "privacy_audit": self.privacy_guard.summary(),
        }

    async def _run_unified_gemma4_step(
        self,
        cur_step: Any,
        trigger: UnifiedVLMTrigger,
        force_announce: bool = False,
    ) -> dict[str, Any]:
        """Ultra-compact Tier 2 Gemma-4-31B verifier (~25 tok -> ~0.8-1.1s on bench via SoM + VP self-lock)."""
        import json as _json
        import re as _re
        from handlog.core.schemas import EscalationRecord, GuidanceChannel, GuidancePriority, GuidanceType
        from handlog.guidance.engine import _new_gid

        assert self.unified_tracker is not None
        now_ts = trigger.ts if self.await_escalation else time.time()
        is_drawer = bool(cur_step.target_drawer_ids)

        def _parse_loose(raw_txt: str) -> dict[str, Any]:
            cleaned = _re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_txt.strip(), flags=_re.S)
            m = _re.search(r"\{.*\}", cleaned, flags=_re.S)
            if not m:
                return {}
            try:
                return _json.loads(m.group(0))
            except Exception:
                return {}

        latency_ms = 0.0
        in_tok = 0
        out_tok = 0
        parsed: dict[str, Any] = {}
        err_msg = ""

        target_sid: str | None = None
        target_label = ""
        target_hint = ""
        frames_to_send = list(trigger.frames_jpeg[:3])

        # Collect all target ToolSpecs for the current bench step (including prior tools for placement steps)
        step_tools_all = list(cur_step.target_tools)
        if getattr(cur_step, "placement_anchor", None):
            for s in self.sop.steps:
                if s.order <= cur_step.order:
                    for tt in s.target_tools:
                        if all(existing.ko_name != tt.ko_name for existing in step_tools_all):
                            step_tools_all.append(tt)

        sub_checks = list(getattr(cur_step, "sub_checks", []) or [])
        min_wires = int(getattr(cur_step, "min_connected_wires", 0) or 0)
        unlocked_tools = [
            tt for tt in step_tools_all
            if self.tool_detector is None
            or not hasattr(self.tool_detector, "is_visual_locked")
            or not self.tool_detector.is_visual_locked(tt.ko_name)
        ]
        last_loc_ts = self._last_vp_locate_attempt_ts.get(cur_step.id, -1e9)
        want_vlm_boxes = (
            not is_drawer
            and bool(unlocked_tools)
            and (
                trigger.reason == "locate_target"
                or (not sub_checks and trigger.reason == "manual_check")
                or (not sub_checks and (now_ts - last_loc_ts) >= 5.5)
            )
        )

        use_xyxy = self._vlm_bbox_format == "xyxy"
        box_fmt_desc = "[xmin,ymin,xmax,ymax]" if use_xyxy else "[ymin,xmin,ymax,xmax]"
        box_fmt_short = "[x1,y1,x2,y2]" if use_xyxy else "[y1,x1,y2,x2]"

        def _parse_vlm_box(box_raw: Any) -> tuple[tuple[float, float, float, float], list[float]] | None:
            if not isinstance(box_raw, list) or len(box_raw) != 4:
                return None
            try:
                vals = [float(v) for v in box_raw]
            except Exception:
                return None
            if max(abs(v) for v in vals) > 1.5:
                vals = [v / 1000.0 for v in vals]
            if use_xyxy:
                xmin, ymin, xmax, ymax = vals
            else:
                ymin, xmin, ymax, xmax = vals
            x1 = max(0.0, min(1.0, min(xmin, xmax)))
            y1 = max(0.0, min(1.0, min(ymin, ymax)))
            x2 = max(0.0, min(1.0, max(xmin, xmax)))
            y2 = max(0.0, min(1.0, max(ymin, ymax)))
            return (x1, y1, x2, y2), [y1, x1, y2, x2]

        if is_drawer:
            rem_ids = [sid for sid in cur_step.target_drawer_ids if sid not in self.unified_tracker.picked_drawers]
            if not rem_ids:
                self.unified_tracker.set_vlm_busy(False)
                return {"status": "all_drawers_picked", "guidances": []}
            target_sid = rem_ids[0]
            slot_spec = self.sop.drawer_slots.get(target_sid) or {}
            target_label = str(slot_spec.get("label", target_sid))
            target_hint = str(slot_spec.get("position_hint", ""))

            sys_prompt = (
                "Compact JSON only, no markdown. 'g' <= 18 Korean chars. "
                f"'b' is {box_fmt_desc} scaled 0..1000."
            )
            if trigger.reason == "locate_target":
                user_prompt = (
                    f"Target drawer: '{target_label}' ({target_hint}). "
                    "Strict Korean text: 우노!=나노/메가/기타, LED 녹!=적/황/RGB.\n"
                    f"b=exact drawer box {box_fmt_desc} or null; d=true ONLY if part already held out of drawer.\n"
                    f'JSON: {{"d":bool,"c":0.9,"b":{box_fmt_short}|null,"g":"짧은안내"}}'
                )
            else:
                user_prompt = (
                    f"Target drawer: '{target_label}' ({target_hint}). {len(frames_to_send)} chronological frame(s).\n"
                    "d=true ONLY if user ACTUALLY took part OUT of drawer (false if touching/opening).\n"
                    "w=wrong sibling label if opened wrong drawer else \"\". "
                    f"b=target drawer box {box_fmt_desc} in latest frame if not done and visible else null.\n"
                    f'JSON: {{"d":bool,"w":"","c":0.9,"b":{box_fmt_short}|null,"g":"짧은안내"}}'
                )
            max_tok = 75
        else:
            tool_names = ", ".join(t.ko_name for t in step_tools_all) or "작업 부품"
            sys_prompt = (
                "Strict visual work coach. Output single-line compact valid JSON only (no markdown). "
                "Keep 'g' <= 18 Korean chars (polite, never '틀렸어요')."
            )
            if want_vlm_boxes:
                # VLM-First Locate: obs-first micro-CoT + tight boxes, then hand off to SAM 2.1 / YOLOE-VP!
                self._last_vp_locate_attempt_ts[cur_step.id] = now_ts
                unlock_names = ", ".join(t.ko_name for t in unlocked_tools[:3])
                user_prompt = (
                    f"Step {cur_step.order}: {cur_step.name}\n"
                    f"Latest frame ({len(frames_to_send)} frame(s)). Locate ONLY these visible unlocked items: [{unlock_names}].\n"
                    "Items may be ABSENT; never box a different/similar object or any already-locked item not listed above. "
                    "Ignore fixed background fixtures, laptop/monitor stands, desk edges, or bars clipped along the very border of the frame. "
                    "Exclude hands/fingers from boxes.\n"
                    "1. obs: <=10 words describing whether the requested items are genuinely visible and if hands touch them.\n"
                    "2. hand_touching: true if any hand/fingers are touching, pinching, or covering the target items.\n"
                    f"3. boxes: map ONLY requested unlocked item names -> tight {box_fmt_desc} (0..1000); omit absent items ({{}}).\n"
                    "4. g: short next Korean action.\n"
                    'JSON: {"obs":"short","hand_touching":bool,"d":false,"c":0.9,"boxes":{},"g":"짧은안내"}'
                )
                max_tok = 115
            elif sub_checks:
                # Per-part Sub-Checklist with obs-first micro-CoT + positive hand_touching + optional wire count (~0.4s on Qwen3.6!)
                # Auto-zoom close-up crop around SAM2-tracked target work area when parts are small in a wide camera view!
                zoom_note = ""
                if trigger.latest_rgb is not None and trigger.latest_rgb.ndim == 3:
                    step_ko_set = {t.ko_name for t in step_tools_all}
                    tracked_boxes: list[tuple[float, float, float, float]] = [
                        tuple(c["box"])  # type: ignore[misc]
                        for c in (trigger.som_candidates or [])
                        if (not step_ko_set or c.get("ko_name") in step_ko_set) and len(c.get("box", ())) == 4
                    ]
                    if not tracked_boxes and self.unified_tracker is not None:
                        tracked_boxes = [
                            (a.x1, a.y1, a.x2, a.y2)
                            for ko, a in self.unified_tracker._yoloe_anchors.items()
                            if (not step_ko_set or ko in step_ko_set)
                        ]
                    if tracked_boxes:
                        ux1 = min(b[0] for b in tracked_boxes)
                        uy1 = min(b[1] for b in tracked_boxes)
                        ux2 = max(b[2] for b in tracked_boxes)
                        uy2 = max(b[3] for b in tracked_boxes)
                        ubw, ubh = max(0.01, ux2 - ux1), max(0.01, uy2 - uy1)
                        if (ubw * ubh) < 0.45:
                            pad_x = max(0.045, ubw * 0.28)
                            pad_y = max(0.06, ubh * 0.38)
                            ih, iw = trigger.latest_rgb.shape[:2]
                            cx1 = max(0, int(round((ux1 - pad_x) * iw)))
                            cy1 = max(0, int(round((uy1 - pad_y) * ih)))
                            cx2 = min(iw, int(round((ux2 + pad_x) * iw)))
                            cy2 = min(ih, int(round((uy2 + pad_y) * ih)))
                            if (cx2 - cx1) >= 40 and (cy2 - cy1) >= 30:
                                try:
                                    import cv2 as _cv2

                                    crop_rgb = trigger.latest_rgb[cy1:cy2, cx1:cx2]
                                    ch, cw = crop_rgb.shape[:2]
                                    scale_z = 512.0 / max(1, max(ch, cw))
                                    if scale_z > 1.05:
                                        crop_rgb = _cv2.resize(
                                            crop_rgb,
                                            (max(64, int(round(cw * scale_z))), max(48, int(round(ch * scale_z)))),
                                            interpolation=_cv2.INTER_CUBIC,
                                        )
                                    ok_z, buf_z = _cv2.imencode(
                                        ".jpg",
                                        _cv2.cvtColor(crop_rgb, _cv2.COLOR_RGB2BGR),
                                        [int(_cv2.IMWRITE_JPEG_QUALITY), 86],
                                    )
                                    if ok_z:
                                        # Keep <= 3 images total ([latest_or_before, latest, zoom_crop]) for speed
                                        if len(frames_to_send) >= 3:
                                            frames_to_send = [frames_to_send[0], frames_to_send[-1], buf_z.tobytes()]
                                        else:
                                            frames_to_send = [*frames_to_send, buf_z.tobytes()]
                                        zoom_note = " The LAST image is a zoomed close-up crop of the target work area for fine inspection."
                                except Exception:
                                    pass

                rules_str = "\n".join(f"{i + 1}) {sc.label}: {sc.rule}" for i, sc in enumerate(sub_checks))
                chk_tmpl = ",".join("false" for _ in sub_checks)
                if min_wires > 0:
                    wire_inst = (
                        f"- w: exact integer count of jumper wires with BOTH ends firmly plugged into Arduino and Breadboard "
                        f"(0, 1, 2...; DO NOT count loose wires lying on the desk! This step requires w >= {min_wires}).\n"
                    )
                    json_tmpl = f'{{"obs":"short","hand_touching":bool,"w":0,"chk":[{chk_tmpl}],"c":0.9,"g":"짧은안내"}}'
                    max_tok = 110
                else:
                    wire_inst = ""
                    json_tmpl = f'{{"obs":"short","hand_touching":bool,"chk":[{chk_tmpl}],"c":0.9,"g":"짧은안내"}}'
                    max_tok = 100
                user_prompt = (
                    f"Step {cur_step.order}: {cur_step.name}\n"
                    f"Inspect the LATEST frame strictly ({len(frames_to_send)} image(s)).{zoom_note}\n"
                    "1. obs: in <=15 words describe whether hands are touching target parts and each part/wire status (plugged upright vs loose on desk).\n"
                    "2. Check strictly:\n"
                    "- hand_touching: true ONLY if human fingers are directly touching, holding, or covering the target boards/LED/wires (false if hands are resting away on desk/mouse/side).\n"
                    f"{wire_inst}"
                    f"{rules_str}\n"
                    f"3. chk: boolean array of length {len(sub_checks)} (true ONLY if clearly satisfied in latest frame).\n"
                    "4. c=0..1 confidence; g=short next Korean action (<=18 chars).\n"
                    f"JSON: {json_tmpl}"
                )
            else:
                # Ultra-Fast Pure Completion Mode (~20-45 tokens): YOLOE-VP already tracks targets at 30 FPS!
                user_prompt = (
                    f"Step {cur_step.order}: {cur_step.name}\n"
                    f"Target: {tool_names} | Done rule: {cur_step.completion_cue}\n"
                    f"Judge strictly from {len(frames_to_send)} chronological frame(s).\n"
                    "d=true ONLY if Done rule is clearly met; c=0..1; g=short next Korean action.\n"
                    'JSON: {"d":bool,"c":0.9,"g":"짧은안내"}'
                )
                max_tok = 45

        try:
            resp = await self.tier2_client.chat_vision(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                jpeg_images=frames_to_send,
                max_tokens=max_tok,
                json_mode=True,
            )
            raw = str(resp.get("content", "")).strip()
            latency_ms = float(resp.get("latency_ms", 0.0))
            in_tok = int(resp.get("input_tokens", 0))
            out_tok = int(resp.get("output_tokens", 0))
            parsed = _parse_loose(raw)
        except Exception as exc:
            err_msg = str(exc)
        finally:
            self.unified_tracker.set_vlm_busy(False)

        if self.tracker.current_step is None or self.tracker.current_step.id != cur_step.id:
            return {"status": "stale", "guidances": []}

        emitted: list[GuidanceMessage] = []
        done = bool(parsed.get("d", parsed.get("done", False)))
        conf = float(parsed.get("c", parsed.get("conf", parsed.get("confidence", 0.0))) or 0.0)
        guide_ko = str(parsed.get("g", parsed.get("guide", "")) or "").strip()

        if err_msg:
            self.unified_tracker.apply_vlm_result(
                ts=now_ts, status_text=f"VLM 연결 대기 ({err_msg[:26]})", replace_anchors=False
            )
            rec = EscalationRecord(
                ts=now_ts,
                tier=2,
                reason=f"unified_{trigger.reason}:{cur_step.id}",
                step_id=cur_step.id,
                latency_ms=round(latency_ms, 1),
                input_tokens=in_tok,
                output_tokens=out_tok,
                confidence=0.0,
                result_summary=f"ERROR: {err_msg[:80]}",
            )
            self.escalation.records.append(rec)
            self.store.emit("escalation", rec.model_dump(), ts=now_ts)
            return {"status": "error", "error": err_msg, "guidances": []}

        if is_drawer and target_sid is not None:
            wrong_label = str(parsed.get("w", parsed.get("wrong_label", "")) or "").strip()
            if wrong_label.lower() in ("", "none", "null", "unclear") or wrong_label == target_label:
                wrong_label = ""
            box = parsed.get("b") or parsed.get("box") or parsed.get("box_2d")
            targets_list: list[dict[str, Any]] = []
            parsed_dbox = _parse_vlm_box(box)
            if parsed_dbox is not None and not done:
                targets_list.append(
                    {
                        "id": target_sid,
                        "label": target_label,
                        "box": parsed_dbox[1],
                        "status": "target",
                        "confidence": max(0.75, conf),
                    }
                )
            elif not done and not guide_ko:
                hint_s = f"({target_hint}) " if target_hint else ""
                guide_ko = f"{target_label} {hint_s}가까이 비춰주세요"

            confirmed_pick = done and not wrong_label and conf >= 0.78
            status_txt = (
                f"✓ {target_label} 꺼냄 ({int(latency_ms)}ms)"
                if confirmed_pick
                else (
                    f"⚠ '{wrong_label}' 칸 확인"
                    if wrong_label
                    else (f"🎯 {target_label} ({int(latency_ms)}ms)" if targets_list else f"🔍 {target_label} 탐색 ({int(latency_ms)}ms)")
                )
            )
            # Forward-warp box across all camera motion recorded between trigger.ts and now_ts!
            self.unified_tracker.apply_vlm_result(
                ts=now_ts,
                targets=targets_list,
                next_guide=guide_ko,
                status_text=status_txt,
                latency_ms=latency_ms,
                replace_anchors=True,
                source_ts=trigger.ts,
            )

            if wrong_label and conf >= 0.75:
                emitted.append(
                    GuidanceMessage(
                        guidance_id=_new_gid(),
                        ts=now_ts,
                        created_ts=now_ts,
                        type=GuidanceType.WRONG_TOOL_NOTICE,
                        step_id=cur_step.id,
                        text=f"'{wrong_label}' 칸인 것 같아요. '{target_label}' 칸이 맞을까요?",
                        channel=GuidanceChannel.AUDIO_AND_SCREEN,
                        priority=GuidancePriority.CONFIRM,
                        confidence=conf,
                    )
                )
            elif confirmed_pick:
                self.unified_tracker.mark_drawer_picked(target_sid)
                picked_now = sorted(self.unified_tracker.picked_drawers)
                tick = self.tracker.update_frame(
                    FramePerception(
                        ts=now_ts,
                        frame_idx=0,
                        drawer_visible=True,
                        picked_drawers=picked_now,
                    )
                )
                self.store.emit("tracker_state", tick.state.model_dump(), ts=now_ts)
                if tick.transitioned_to:
                    nxt_step = self.sop.get_step(tick.transitioned_to)
                    if nxt_step:
                        self.unified_tracker.reset_for_step(
                            nxt_step.id,
                            initial_guide=nxt_step.cautions[0] if nxt_step.cautions else nxt_step.name,
                        )
                        brief = self.guidance_engine.make_step_briefing(nxt_step, self.sop, now_ts, confidence=conf)
                        if brief:
                            emitted.append(brief)
                else:
                    rem_next = [sid for sid in cur_step.target_drawer_ids if sid not in self.unified_tracker.picked_drawers]
                    if rem_next:
                        nsp = self.sop.drawer_slots.get(rem_next[0]) or {}
                        nlbl = nsp.get("label", rem_next[0])
                        nhint = f" ({nsp['position_hint']})" if nsp.get("position_hint") else ""
                        self.unified_tracker.next_guide = f"다음: {nlbl}{nhint}"
                        emitted.append(
                            GuidanceMessage(
                                guidance_id=_new_gid(),
                                ts=now_ts,
                                created_ts=now_ts,
                                type=GuidanceType.TARGET_OBJECT_HIGHLIGHT,
                                step_id=cur_step.id,
                                text=f"{target_label} 꺼낸 걸 확인했어요. 다음은 {nlbl}{nhint} 칸에서 꺼내 주세요.",
                                channel=GuidanceChannel.AUDIO_AND_SCREEN,
                                priority=GuidancePriority.INFO,
                                confidence=conf,
                            )
                        )
            elif force_announce or (trigger.reason == "action_settled" and guide_ko):
                emitted.append(
                    GuidanceMessage(
                        guidance_id=_new_gid(),
                        ts=now_ts,
                        created_ts=now_ts,
                        type=GuidanceType.TARGET_OBJECT_HIGHLIGHT,
                        step_id=cur_step.id,
                        text=guide_ko or f"{target_label} 아직 꺼내지 않은 것으로 보여요.",
                        channel=GuidanceChannel.AUDIO_AND_SCREEN if force_announce else GuidanceChannel.SCREEN_ONLY,
                        priority=GuidancePriority.INFO,
                        confidence=max(0.65, conf),
                    )
                )

            summary = f"{'PICKED' if confirmed_pick else 'WAIT'} target={target_label} box={bool(targets_list)} {guide_ko[:40]}"
        else:
            if "hand_touching" in parsed:
                hand_off = not bool(parsed.get("hand_touching"))
            else:
                hand_off = bool(parsed.get("h", parsed.get("hand_off", True)))
            raw_w = parsed.get("w")
            wire_cnt: int | None = None
            if raw_w is not None:
                try:
                    wire_cnt = int(raw_w)
                except Exception:
                    wire_cnt = None
            raw_chk = parsed.get("chk")
            chk_vals: list[bool] = []
            if sub_checks and (not want_vlm_boxes) and isinstance(raw_chk, list) and len(raw_chk) == len(sub_checks):
                chk_vals = [bool(x) for x in raw_chk]
                wire_ok = (min_wires <= 0) or (wire_cnt is not None and wire_cnt >= min_wires)
                done = hand_off and all(chk_vals) and wire_ok
            elif sub_checks and (not want_vlm_boxes) and ("hand_touching" in parsed or "h" in parsed or "hand_off" in parsed) and not hand_off:
                done = False
            elif min_wires > 0 and (not want_vlm_boxes) and wire_cnt is not None and wire_cnt < min_wires:
                done = False

            # Never auto-complete a bench step during a 1-frame locate_target box search!
            allow_auto_here = trigger.reason != "locate_target"
            auto_complete = allow_auto_here and done and (not cur_step.manual_confirm_complete) and conf >= 0.78
            ask_confirm = done and cur_step.manual_confirm_complete and conf >= 0.85
            vp_locked_now: list[str] = []

            def _match_step_tool(raw_name: str) -> Any | None:
                rn = raw_name.replace(" ", "").lower()
                if not rn:
                    return None
                best: tuple[int, Any] | None = None
                for tt in step_tools_all:
                    kn = tt.ko_name.replace(" ", "").lower()
                    score = 0
                    if rn == kn:
                        score = 100
                    elif rn in kn or kn in rn:
                        score = 80
                    else:
                        for part in tt.ko_name.split():
                            if len(part) >= 2 and part.lower() in rn:
                                score = max(score, 60 + len(part))
                        for vp_t in getattr(tt, "visual_prompts", []) or []:
                            for w in str(vp_t).lower().split():
                                if len(w) >= 4 and w in rn:
                                    score = max(score, 55)
                    if score > 0 and (best is None or score > best[0]):
                        best = (score, tt)
                return best[1] if best is not None else None

            if want_vlm_boxes:
                raw_boxes = parsed.get("boxes")
                fb_targets: list[dict[str, Any]] = []
                unlocked_ko_set = {t.ko_name for t in unlocked_tools}
                if isinstance(raw_boxes, dict):
                    for k_name, box in raw_boxes.items():
                        parsed_b = _parse_vlm_box(box)
                        if parsed_b is None:
                            continue
                        norm_b, yxyx_box = parsed_b
                        bw, bh = norm_b[2] - norm_b[0], norm_b[3] - norm_b[1]
                        area = bw * bh
                        if bw < 0.010 or bh < 0.010 or area > 0.60:
                            continue
                        # Reject fixed border-edge fixtures/stands clipped along the very top/bottom edge of camera
                        if (norm_b[1] >= 0.89 or norm_b[3] <= 0.11) and bw >= 0.42:
                            continue
                        matched_tt = _match_step_tool(str(k_name))
                        # Strict whitelist: NEVER register unrequested/alias objects (e.g. "UNO 보드" duplicating "아두이노 보드")
                        # which would create competing SAM 2.1 slots fighting over the exact same physical object!
                        if matched_tt is None or matched_tt.ko_name not in unlocked_ko_set:
                            continue
                        lock_ko = matched_tt.ko_name
                        lock_grp = matched_tt.distinct_group
                        fb_targets.append(
                            {"id": f"vlm:{lock_ko}", "label": lock_ko, "box": yxyx_box, "status": "target", "confidence": max(0.8, conf)}
                        )
                        # Hand off Gemma-4's verified box on trigger.latest_rgb directly into 30 FPS YOLOE-VP!
                        # Only lock permanently when hand_off=True so fingers/skin NEVER poison the VP template!
                        # Allow small electronic components (e.g. 5mm LED ~0.001-0.005 area) to register cleanly.
                        if (
                            hand_off
                            and area >= 0.0005
                            and self.tool_detector is not None
                            and trigger.latest_rgb is not None
                            and hasattr(self.tool_detector, "register_visual_prompt")
                            and not self.tool_detector.is_visual_locked(lock_ko)
                        ):
                            ok_vp = await asyncio.to_thread(
                                self.tool_detector.register_visual_prompt,
                                lock_ko,
                                trigger.latest_rgb,
                                norm_b,
                                lock_grp,
                            )
                            if ok_vp:
                                vp_locked_now.append(lock_ko)

                status_txt = (
                    f"✓ {cur_step.order}단계 완료 ({int(latency_ms)}ms)"
                    if (auto_complete or ask_confirm)
                    else (
                        f"🔒 {','.join(vp_locked_now)} 잠금 ({int(latency_ms)}ms)"
                        if vp_locked_now
                        else f"⚡ VLM 탐색 ({int(latency_ms)}ms)"
                    )
                )
                self.unified_tracker.apply_vlm_result(
                    ts=now_ts,
                    targets=fb_targets if fb_targets else None,
                    next_guide=guide_ko,
                    status_text=status_txt,
                    latency_ms=latency_ms,
                    replace_anchors=bool(fb_targets),
                    source_ts=trigger.ts,
                )
            else:
                # Ultra-fast completion & guide update only (30 FPS YOLOE-VP keeps tracking arrows untouched!)
                status_txt = (
                    f"✓ {cur_step.order}단계 완료 ({int(latency_ms)}ms)"
                    if (auto_complete or ask_confirm)
                    else f"⚡ 판정 ({int(latency_ms)}ms)"
                )
                self.unified_tracker.apply_vlm_result(
                    ts=now_ts,
                    targets=None,
                    next_guide=guide_ko,
                    status_text=status_txt,
                    latency_ms=latency_ms,
                    replace_anchors=False,
                )

            if auto_complete:
                tick = self.tracker.complete_current_step_by_vlm(cur_step.id, now_ts)
                self.store.emit("tracker_state", tick.state.model_dump(), ts=now_ts)
                if tick.transitioned_to:
                    nxt = self.sop.get_step(tick.transitioned_to)
                    if nxt:
                        self.unified_tracker.reset_for_step(
                            nxt.id, initial_guide=nxt.cautions[0] if nxt.cautions else nxt.name
                        )
                        emitted.append(
                            GuidanceMessage(
                                guidance_id=_new_gid(),
                                ts=now_ts,
                                created_ts=now_ts,
                                type=GuidanceType.STEP_BRIEFING,
                                step_id=nxt.id,
                                text=format_step_transition_tts(cur_step, nxt),
                                channel=GuidanceChannel.AUDIO_AND_SCREEN,
                                priority=GuidancePriority.INFO,
                                confidence=conf,
                            )
                        )
                elif len(self.tracker.state.completed_steps) >= len(self.sop.steps):
                    emitted.append(
                        GuidanceMessage(
                            guidance_id=_new_gid(),
                            ts=now_ts,
                            created_ts=now_ts,
                            type=GuidanceType.STEP_BRIEFING,
                            step_id=cur_step.id,
                            text="모든 단계를 완료했어요. 수고하셨습니다!",
                            channel=GuidanceChannel.AUDIO_AND_SCREEN,
                            priority=GuidancePriority.CONFIRM,
                            confidence=conf,
                        )
                    )
            elif ask_confirm:
                prev_c = self.tracker.state.completion_confidences.get(cur_step.id, 0.0)
                if prev_c < 0.85:
                    self.tracker.state.completion_confidences[cur_step.id] = 0.85
                    self.store.emit("tracker_state", self.tracker.state.model_dump(), ts=now_ts)
                if (now_ts - self._last_unified_confirm_ts.get(cur_step.id, -1e9)) >= 12.0:
                    self._last_unified_confirm_ts[cur_step.id] = now_ts
                    self.tracker.register_pending_question("step_confirm", cur_step.id, now_ts)
                    emitted.append(
                        GuidanceMessage(
                            guidance_id=_new_gid(),
                            ts=now_ts,
                            created_ts=now_ts,
                            type=GuidanceType.USER_CONFIRM,
                            step_id=cur_step.id,
                            text=f"{cur_step.name} 완료된 것 같아요. '완료'라고 말씀하시거나 확인을 눌러주세요.",
                            channel=GuidanceChannel.AUDIO_AND_SCREEN,
                            priority=GuidancePriority.CONFIRM,
                            confidence=conf,
                        )
                    )
            else:
                milestone_spoken = False
                if chk_vals and sub_checks:
                    done_cnt = sum(1 for v in chk_vals if v)
                    if done_cnt > 0:
                        partial_ratio = round(min(0.82, 0.82 * done_cnt / len(sub_checks)), 2)
                        if partial_ratio > self.tracker.state.completion_confidences.get(cur_step.id, 0.0):
                            self.tracker.state.completion_confidences[cur_step.id] = partial_ratio
                            self.store.emit("tracker_state", self.tracker.state.model_dump(), ts=now_ts)
                    # Emit one-shot TTS when a sub-check is newly satisfied (never repeats for same sub-check!)
                    if done_cnt > 0 and done_cnt < len(sub_checks):
                        new_tts: str | None = None
                        for sc, is_ok in zip(sub_checks, chk_vals):
                            if is_ok:
                                mkey = (cur_step.id, sc.id)
                                if mkey not in self._announced_milestones:
                                    self._announced_milestones.add(mkey)
                                    if new_tts is None and sc.done_tts:
                                        new_tts = sc.done_tts
                        if new_tts:
                            milestone_spoken = True
                            emitted.append(
                                GuidanceMessage(
                                    guidance_id=_new_gid(),
                                    ts=now_ts,
                                    created_ts=now_ts,
                                    type=GuidanceType.TARGET_OBJECT_HIGHLIGHT,
                                    step_id=cur_step.id,
                                    text=new_tts,
                                    channel=GuidanceChannel.AUDIO_AND_SCREEN,
                                    priority=GuidancePriority.INFO,
                                    confidence=max(0.80, conf),
                                )
                            )

                if (not milestone_spoken) and (force_announce or (trigger.reason == "action_settled" and guide_ko)):
                    emitted.append(
                        GuidanceMessage(
                            guidance_id=_new_gid(),
                            ts=now_ts,
                            created_ts=now_ts,
                            type=GuidanceType.TARGET_OBJECT_HIGHLIGHT,
                            step_id=cur_step.id,
                            text=guide_ko or f"{cur_step.name} 진행 중으로 보여요.",
                            channel=GuidanceChannel.AUDIO_AND_SCREEN if force_announce else GuidanceChannel.SCREEN_ONLY,
                            priority=GuidancePriority.INFO,
                            confidence=max(0.70, conf),
                        )
                    )

            mode_tag = "LOC" if want_vlm_boxes else ("CHK" if chk_vals else "FAST")
            w_tag = f" w={wire_cnt}/{min_wires}" if (min_wires > 0 and wire_cnt is not None) else ""
            chk_tag = f" h={'T' if hand_off else 'F'}{w_tag} chk={''.join('T' if v else 'F' for v in chk_vals)}" if chk_vals else ""
            vp_tag = f" VP={','.join(vp_locked_now)}" if vp_locked_now else ""
            summary = f"{'DONE' if auto_complete else ('ASK_CONFIRM' if ask_confirm else 'IN_PROGRESS')} [{mode_tag}{chk_tag}{vp_tag}] {guide_ko[:40]}"

        rec = EscalationRecord(
            ts=now_ts,
            tier=2,
            reason=f"unified_{trigger.reason}:{cur_step.id}",
            step_id=cur_step.id,
            latency_ms=round(latency_ms, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            confidence=round(conf, 3),
            result_summary=summary,
        )
        self.escalation.records.append(rec)
        self.store.emit("escalation", rec.model_dump(), ts=now_ts)

        for msg in emitted:
            self.emitted_guidances.append(msg)
            self.store.emit("guidance_emitted", msg.model_dump(), ts=now_ts)

        payload = {
            "type": "async_escalation_update",
            "ts": now_ts,
            "tracker_state": self.tracker.state.model_dump(),
            "unified_overlay": self.unified_tracker.get_overlay_dict(now_ts),
            "guidances": [g.model_dump() for g in emitted],
            "escalation_records": [rec.model_dump()],
            "escalation_stats": self.escalation.stats(max(1.0, now_ts - (self._started_ts or now_ts))),
            "privacy_audit": self.privacy_guard.summary(),
        }
        if self.on_async_update:
            self.on_async_update(payload)
        return payload

    async def _run_escalation_task(self, reason: str, trigger_ts: float) -> None:
        outcome = await self.escalation.escalate(
            sop=self.sop,
            state=self.tracker.state.model_copy(deep=True),
            reason=reason,
            trigger_ts=trigger_ts,
            check_completion=self.guidance_engine.conditional_completion_vlm,
        )
        now_ts = trigger_ts if self.await_escalation else time.time()
        for rec in outcome.records:
            self.store.emit("escalation", rec.model_dump(), ts=now_ts)

        emitted: list[GuidanceMessage] = []
        if outcome.vlm_result is not None:
            tick = self.tracker.apply_vlm_result(outcome.vlm_result, now_ts=now_ts)
            self.store.emit("tracker_state", tick.state.model_dump(), ts=now_ts)
            vlm_cands: list[GuidanceMessage] = []
            if tick.transitioned_to:
                step = self.sop.get_step(tick.transitioned_to)
                if step:
                    brief = self.guidance_engine.make_step_briefing(
                        step, self.sop, now_ts, confidence=outcome.vlm_result.confidence
                    )
                    if brief:
                        vlm_cands.append(brief)
            for omit_id in tick.newly_suspected_omissions:
                omit_step = self.sop.get_step(omit_id)
                if omit_step:
                    vlm_cands.append(self.guidance_engine.make_omission_question(omit_step, now_ts, confidence=outcome.vlm_result.confidence))
                    self.tracker.register_pending_question("omission", omit_id, now_ts)
            for exited_id, missing_label in tick.missing_metrics_on_exit:
                rem = self.guidance_engine.make_missing_record_remind(exited_id, missing_label, now_ts)
                if rem is not None:
                    vlm_cands.append(rem)

            if (
                outcome.vlm_result.completion_condition_met is False
                and self.guidance_engine.conditional_completion_vlm
                and self.tracker.current_step is not None
            ):
                chk = self.guidance_engine.make_completion_condition_check(
                    self.tracker.current_step, now_ts, confidence=outcome.vlm_result.confidence
                )
                if chk:
                    vlm_cands.append(chk)

            if vlm_cands:
                dec = self.guidance_policy.evaluate(
                    vlm_cands, now_ts, self._last_hand_motion, tick.state.current_step_id
                )
                emitted.extend(dec.emitted)

        if outcome.needs_user_confirmation and outcome.confirm_step_id:
            step = self.sop.get_step(outcome.confirm_step_id)
            if step:
                q = self.guidance_engine.make_user_confirm_question(step, now_ts)
                self.tracker.register_pending_question("step_confirm", step.id, now_ts)
                dec = self.guidance_policy.evaluate(
                    [q], now_ts, self._last_hand_motion, self.tracker.state.current_step_id
                )
                emitted.extend(dec.emitted)

        for msg in emitted:
            self.emitted_guidances.append(msg)
            self.store.emit("guidance_emitted", msg.model_dump(), ts=now_ts)

        if self.on_async_update and (emitted or outcome.records):
            self.on_async_update(
                {
                    "type": "async_escalation_update",
                    "ts": now_ts,
                    "tracker_state": self.tracker.state.model_dump(),
                    "guidances": [g.model_dump() for g in emitted],
                    "escalation_records": [r.model_dump() for r in outcome.records],
                    "escalation_stats": self.escalation.stats(max(1.0, now_ts - (self._started_ts or now_ts))),
                    "privacy_audit": self.privacy_guard.summary(),
                }
            )

    def set_hazard_zone(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        zone_id: str = "soldering_iron",
        label: str = "고온 인두기",
    ) -> dict[str, Any]:
        """Set or update a bench hazard zone (e.g. soldering iron) from 2 clicked normalized corners."""
        bx1, bx2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
        by1, by2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
        for hz in self.hazard_zones:
            if hz.get("id") == zone_id:
                hz["bbox"] = [round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)]
                return hz
        new_hz = {
            "id": zone_id,
            "label": label,
            "bbox": [round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)],
            "warn_margin": 0.11,
            "warning_text": f"주의! {label} 주변에 손이 가까워요. 화상에 조심해 주세요.",
        }
        self.hazard_zones.append(new_hz)
        return new_hz

    def reset_hazard_zones(self) -> list[dict[str, Any]]:
        self.hazard_zones = [dict(hz) for hz in (self.sop.hazard_zones or [])]
        return self.hazard_zones

    def _evaluate_hazard_zones(
        self,
        hands: list[Any],
        cur_step: Any,
        ts: float,
        detected_hazards: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[GuidanceMessage]]:
        """Detect hands approaching real YOLOE-detected soldering iron (or pinned zones) across ALL steps."""
        import math as _math
        from handlog.core.schemas import GuidanceChannel, GuidancePriority, GuidanceType
        from handlog.guidance.engine import _new_gid

        all_hazards: list[dict[str, Any]] = []
        if detected_hazards:
            all_hazards.extend(detected_hazards)
        if self.hazard_zones:
            all_hazards.extend(self.hazard_zones)

        if not all_hazards or cur_step is None:
            return [], []

        overlays: list[dict[str, Any]] = []
        alerts: list[GuidanceMessage] = []

        for hz in all_hazards:
            bbox = hz.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            warn_margin = float(hz.get("warn_margin", 0.11))
            zid = str(hz.get("id", "hazard"))
            label = str(hz.get("label", "고온 인두기"))

            min_dist = 9.9
            approaching_hands: list[str] = []
            for h in hands:
                pts: list[tuple[float, float]] = []
                lm = getattr(h, "landmarks", []) or []
                if len(lm) == 21:
                    for idx in (4, 8, 12, 16, 20, 9, 0):
                        pts.append((float(lm[idx][0]), float(lm[idx][1])))
                b = getattr(h, "bbox", None)
                if b is not None:
                    pts.extend([(b.x1, b.y1), (b.x2, b.y1), (b.x2, b.y2), (b.x1, b.y2), (b.cx, b.cy)])

                hand_d = 9.9
                for px, py in pts:
                    dx = max(x1 - px, 0.0, px - x2)
                    dy = max(y1 - py, 0.0, py - y2)
                    d = _math.hypot(dx, dy)
                    if d < hand_d:
                        hand_d = d
                if hand_d < min_dist:
                    min_dist = hand_d
                if hand_d < warn_margin:
                    approaching_hands.append(str(getattr(h, "handedness", "Right")))

            active = len(approaching_hands) > 0
            overlays.append(
                {
                    "id": zid,
                    "label": label,
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "active": active,
                    "distance": round(min_dist, 4) if min_dist < 9.0 else None,
                    "approaching_hands": approaching_hands,
                }
            )
            if active and (ts - self._last_hazard_alert_ts.get(zid, -1e9)) >= 6.0:
                self._last_hazard_alert_ts[zid] = ts
                warn_txt = str(hz.get("warning_text") or f"주의! {label} 주변에 손이 가까워요. 화상에 조심해 주세요.")
                alerts.append(
                    GuidanceMessage(
                        guidance_id=_new_gid(),
                        ts=ts,
                        created_ts=ts,
                        type=GuidanceType.TIMER_SAFETY_REMIND,
                        step_id=cur_step.id,
                        text=warn_txt,
                        channel=GuidanceChannel.AUDIO_AND_SCREEN,
                        priority=GuidancePriority.URGENT,
                        confidence=1.0,
                    )
                )

        return overlays, alerts

    async def _verify_drawer_label_with_vlm(
        self,
        slot_id: str,
        target_label: str,
        options: list[str],
        label_jpeg: bytes,
        trigger_ts: float,
    ) -> None:
        """Fast (~90ms) blind multiple-choice VLM label check to prevent 아두이노 우노 vs 나노/메가 confusion."""
        import json as _json
        import re as _re
        from handlog.core.schemas import EscalationRecord

        if self.drawer_tracker is None or not label_jpeg:
            return
        now_ts = trigger_ts if self.await_escalation else time.time()
        vlm_label = "unclear"
        confidence = 0.0
        latency_ms = 0.0
        in_tok = 0
        out_tok = 0
        try:
            resp = await self.tier2_client.chat_vision(
                system_prompt=(
                    "You read Korean drawer labels strictly. Pick ONE exact label from the allowed list "
                    "ONLY if the characters match clearly; otherwise pick \"unclear\". Output JSON only."
                ),
                user_prompt=(
                    f"Allowed labels: {options}. Which exact label is printed on this drawer strip? "
                    "JSON: {\"label\": \"...\", \"confidence\": 0.0-1.0}"
                ),
                jpeg_images=[label_jpeg],
                max_tokens=50,
                json_mode=True,
            )
            raw = str(resp.get("content", "")).strip()
            latency_ms = float(resp.get("latency_ms", 0.0))
            in_tok = int(resp.get("input_tokens", 0))
            out_tok = int(resp.get("output_tokens", 0))
            m = _re.search(r"\{.*\}", raw, flags=_re.DOTALL)
            if m:
                parsed = _json.loads(m.group(0))
                vlm_label = str(parsed.get("label", "unclear")).strip()
                confidence = float(parsed.get("confidence", 0.8))
        except Exception:
            vlm_label = "unclear"

        outcome = self.drawer_tracker.apply_vlm_label_result(slot_id, vlm_label, confidence, now_ts)
        rec = EscalationRecord(
            ts=now_ts,
            tier=2,
            reason=f"drawer_label_verify:{slot_id}",
            step_id=self.tracker.state.current_step_id,
            latency_ms=round(latency_ms, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            confidence=round(confidence, 3),
            result_summary=f"target={target_label} vlm={vlm_label} -> {outcome}",
        )
        self.escalation.records.append(rec)
        self.store.emit("escalation", rec.model_dump(), ts=now_ts)

    async def _verify_drawer_pick_with_vlm(
        self,
        slot_id: str,
        label: str,
        frames: list[bytes],
        trigger_ts: float,
    ) -> None:
        """Use local Tier 2 VLM (Qwen3-VL-2B) on 2-3 chronological frames to judge real drawer pickup vs hover."""
        import json as _json
        import re as _re
        from handlog.core.schemas import EscalationRecord, GuidanceChannel, GuidancePriority, GuidanceType
        from handlog.guidance.engine import _new_gid

        if self.drawer_tracker is None or not frames:
            return

        now_ts = trigger_ts if self.await_escalation else time.time()
        cur_step = self.tracker.current_step
        step_id = cur_step.id if cur_step else None

        sys_prompt = (
            "You are a lab-action verifier watching 2-3 chronological camera crops of a plastic parts drawer. "
            "Judge strictly from visible pixels whether the user took a component out of the drawer. "
            "Output ONLY compact JSON with a very short Korean reason (<= 20 chars)."
        )
        user_prompt = (
            f"Target drawer: \"{label}\". Frames are chronological (before -> during -> after interaction).\n"
            "Decide:\n"
            "- action: \"picked\" if the drawer is open (in any frame) AND the person reached inside / took out / holds a component; "
            "\"opening\" if only pulling the handle or opening without taking a part yet; "
            "\"hover\" if the drawer stays closed and hand only passes or hovers.\n"
            "- part_taken_out: true ONLY when action == \"picked\".\n"
            "- wrong_label: if a DIFFERENT sibling label is clearly visible on the pulled drawer "
            "(e.g. \"아두이노 나노\", \"아두이노 메가\", \"기타 아두이노\", \"LED 적\", \"LED 황\"), write that exact label; otherwise \"\".\n"
            "Output ONLY JSON (keep reason_ko under 20 Korean characters): "
            "{\"action\": \"picked\"|\"opening\"|\"hover\", \"part_taken_out\": bool, \"wrong_label\": \"\", \"confidence\": 0.0-1.0, \"reason_ko\": \"짧은 사유\"}"
        )

        action = "hover"
        part_taken_out = False
        wrong_label = ""
        confidence = 0.0
        reason_ko = ""
        latency_ms = 0.0
        in_tok = 0
        out_tok = 0
        parse_ok = False

        try:
            resp = await self.tier2_client.chat_vision(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                jpeg_images=frames[:3],
                max_tokens=220,
                json_mode=True,
            )
            raw = str(resp.get("content", "")).strip()
            latency_ms = float(resp.get("latency_ms", 0.0))
            in_tok = int(resp.get("input_tokens", 0))
            out_tok = int(resp.get("output_tokens", 0))

            m = _re.search(r"\{.*\}", raw, flags=_re.DOTALL)
            if m:
                try:
                    parsed = _json.loads(m.group(0))
                    action = str(parsed.get("action", "hover")).strip().lower()
                    part_taken_out = bool(parsed.get("part_taken_out", action == "picked"))
                    wrong_label = str(parsed.get("wrong_label", "") or "").strip()
                    confidence = float(parsed.get("confidence", 0.75))
                    reason_ko = str(parsed.get("reason_ko", "")).strip()
                    parse_ok = True
                except Exception:
                    parse_ok = False

            # Fallback regex parser in case a long reason_ko ever truncates before the closing '}'
            if not parse_ok and raw:
                m_act = _re.search(r'"action"\s*:\s*"([a-zA-Z_]+)"', raw)
                m_out = _re.search(r'"part_taken_out"\s*:\s*(true|false)', raw, flags=_re.IGNORECASE)
                m_wrg = _re.search(r'"wrong_label"\s*:\s*"([^"]{0,30})"', raw)
                m_conf = _re.search(r'"confidence"\s*:\s*([0-9]+(?:\.[0-9]+)?)', raw)
                m_rea = _re.search(r'"reason_ko"\s*:\s*"([^"]{1,60})', raw)
                if m_act or m_out:
                    if m_act:
                        action = m_act.group(1).lower()
                    part_taken_out = (m_out.group(1).lower() == "true") if m_out else (action == "picked")
                    wrong_label = m_wrg.group(1).strip() if m_wrg else ""
                    confidence = float(m_conf.group(1)) if m_conf else 0.80
                    reason_ko = m_rea.group(1).strip() if m_rea else ""
                    parse_ok = True
        except Exception as exc:
            reason_ko = f"VLM 연결 오류: {exc}"

        # Ignore wrong_label if it accidentally equals target label or is empty/none
        if wrong_label.lower() in ("", "none", "null", "unclear") or wrong_label == label:
            wrong_label = ""

        confirmed = (action == "picked" or part_taken_out) and not wrong_label and confidence >= 0.70
        rec = EscalationRecord(
            ts=now_ts,
            tier=2,
            reason=f"drawer_action_verify:{slot_id}",
            step_id=step_id,
            latency_ms=round(latency_ms, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            confidence=round(confidence, 3),
            result_summary=f"{'PICKED' if confirmed else 'NOT_PICKED'} (action={action}, out={part_taken_out}, wrong={wrong_label}) {reason_ko[:70]}",
        )
        self.escalation.records.append(rec)
        self.store.emit("escalation", rec.model_dump(), ts=now_ts)

        emitted: list[GuidanceMessage] = []
        if wrong_label and (action == "picked" or part_taken_out) and confidence >= 0.75:
            self.drawer_tracker.reject_pick(slot_id, now_ts)
            if cur_step is not None:
                emitted.append(
                    GuidanceMessage(
                        guidance_id=_new_gid(),
                        ts=now_ts,
                        created_ts=now_ts,
                        type=GuidanceType.WRONG_TOOL_NOTICE,
                        step_id=cur_step.id,
                        text=f"'{wrong_label}' 칸에서 꺼내신 것 같아요. '{label}' 칸이 맞을까요?",
                        channel=GuidanceChannel.AUDIO_AND_SCREEN,
                        priority=GuidancePriority.CONFIRM,
                        confidence=confidence,
                    )
                )
        elif confirmed:
            self.drawer_tracker.confirm_picked(slot_id)
            picked_now = sorted(self.drawer_tracker.picked_slots)
            tick = self.tracker.update_frame(
                FramePerception(
                    ts=now_ts,
                    frame_idx=0,
                    drawer_visible=True,
                    picked_drawers=picked_now,
                )
            )
            self.store.emit("tracker_state", tick.state.model_dump(), ts=now_ts)

            if tick.transitioned_to:
                nxt_step = self.sop.get_step(tick.transitioned_to)
                if nxt_step:
                    brief = self.guidance_engine.make_step_briefing(nxt_step, self.sop, now_ts, confidence=confidence)
                    if brief:
                        emitted.append(brief)
            elif cur_step is not None:
                rem_ids = [sid for sid in cur_step.target_drawer_ids if sid not in self.drawer_tracker.picked_slots]
                if rem_ids:
                    nxt_spec = self.sop.drawer_slots.get(rem_ids[0]) or {}
                    nxt_lbl = nxt_spec.get("label", rem_ids[0])
                    hint = f" ({nxt_spec.get('position_hint')})" if nxt_spec.get("position_hint") else ""
                    emitted.append(
                        GuidanceMessage(
                            guidance_id=_new_gid(),
                            ts=now_ts,
                            created_ts=now_ts,
                            type=GuidanceType.TARGET_OBJECT_HIGHLIGHT,
                            step_id=cur_step.id,
                            text=f"{label} 꺼낸 걸 확인했어요. 다음은 {nxt_lbl}{hint} 칸에서 꺼내 주세요.",
                            channel=GuidanceChannel.AUDIO_AND_SCREEN,
                            priority=GuidancePriority.INFO,
                            confidence=confidence,
                        )
                    )
        else:
            self.drawer_tracker.reject_pick(slot_id, now_ts)
            if cur_step is not None and (parse_ok or "연결 오류" in reason_ko):
                detail = f" ({reason_ko})" if reason_ko else ""
                emitted.append(
                    GuidanceMessage(
                        guidance_id=_new_gid(),
                        ts=now_ts,
                        created_ts=now_ts,
                        type=GuidanceType.TARGET_OBJECT_HIGHLIGHT,
                        step_id=cur_step.id,
                        text=f"VLM 확인: {label} 아직 꺼내지 않은 것으로 보여요{detail}",
                        channel=GuidanceChannel.SCREEN_ONLY,
                        priority=GuidancePriority.INFO,
                        confidence=max(0.55, confidence),
                    )
                )

        for msg in emitted:
            self.emitted_guidances.append(msg)
            self.store.emit("guidance_emitted", msg.model_dump(), ts=now_ts)

        if self.on_async_update:
            self.on_async_update(
                {
                    "type": "async_escalation_update",
                    "ts": now_ts,
                    "tracker_state": self.tracker.state.model_dump(),
                    "guidances": [g.model_dump() for g in emitted],
                    "escalation_records": [rec.model_dump()],
                    "escalation_stats": self.escalation.stats(max(1.0, now_ts - (self._started_ts or now_ts))),
                    "privacy_audit": self.privacy_guard.summary(),
                }
            )

    async def _verify_bench_placement_with_vlm(
        self,
        cur_step: Any,
        frame_jpeg: bytes,
        trigger_ts: float,
    ) -> None:
        """Tier 2 VLM verification for Step 2 (confirms BOTH Arduino board & Breadboard rest on work mat)."""
        import json as _json
        import re as _re
        from handlog.core.schemas import EscalationRecord, GuidanceChannel, GuidancePriority, GuidanceType
        from handlog.guidance.engine import _new_gid

        now_ts = trigger_ts if self.await_escalation else time.time()
        arduino_on_mat = False
        breadboard_on_mat = False
        both_placed = False
        confidence = 0.0
        reason_ko = ""
        latency_ms = 0.0
        in_tok = 0
        out_tok = 0
        parse_ok = False

        try:
            resp = await self.tier2_client.chat_vision(
                system_prompt=(
                    "You are a strict electronics workbench verifier. Do NOT confuse the white gridded cutting mat, "
                    "soldering iron stand, yellow multimeter, plastic drawers, or jumper wires with electronic boards. "
                    "Output compact JSON only."
                ),
                user_prompt=(
                    "Check if TWO separate flat electronic boards are placed side-by-side ON TOP of the white gridded cutting mat:\n"
                    "1. arduino_on_mat: true ONLY if a blue/dark Arduino PCB is resting flat on the cutting mat "
                    "(false if held in hand or absent).\n"
                    "2. second_board_on_mat: true ONLY if a SECOND rectangular board (a brown/orange copper board/plate OR a white breadboard) "
                    "is resting flat on the cutting mat beside the Arduino (false if only wires, multimeter, soldering stand, or empty cutting mat).\n"
                    "3. both_placed: true ONLY when BOTH arduino_on_mat AND second_board_on_mat are true.\n"
                    "JSON: {\"arduino_on_mat\": bool, \"second_board_on_mat\": bool, \"both_placed\": bool, \"confidence\": 0.0-1.0, \"reason_ko\": \"20자 이내\"}"
                ),
                jpeg_images=[frame_jpeg],
                max_tokens=160,
                json_mode=True,
            )
            raw = str(resp.get("content", "")).strip()
            latency_ms = float(resp.get("latency_ms", 0.0))
            in_tok = int(resp.get("input_tokens", 0))
            out_tok = int(resp.get("output_tokens", 0))

            m = _re.search(r"\{.*\}", raw, flags=_re.DOTALL)
            if m:
                try:
                    parsed = _json.loads(m.group(0))
                    arduino_on_mat = bool(parsed.get("arduino_on_mat", False))
                    breadboard_on_mat = bool(parsed.get("second_board_on_mat", parsed.get("breadboard_on_mat", False)))
                    both_placed = bool(parsed.get("both_placed", arduino_on_mat and breadboard_on_mat))
                    confidence = float(parsed.get("confidence", 0.75))
                    reason_ko = str(parsed.get("reason_ko", "")).strip()
                    parse_ok = True
                except Exception:
                    parse_ok = False

            if not parse_ok and raw:
                m_a = _re.search(r'"arduino_on_mat"\s*:\s*(true|false)', raw, flags=_re.IGNORECASE)
                m_b = _re.search(r'"(?:second_board_on_mat|breadboard_on_mat)"\s*:\s*(true|false)', raw, flags=_re.IGNORECASE)
                m_c = _re.search(r'"confidence"\s*:\s*([0-9]+(?:\.[0-9]+)?)', raw)
                if m_a and m_b:
                    arduino_on_mat = m_a.group(1).lower() == "true"
                    breadboard_on_mat = m_b.group(1).lower() == "true"
                    both_placed = arduino_on_mat and breadboard_on_mat
                    confidence = float(m_c.group(1)) if m_c else 0.80
                    parse_ok = True
        except Exception as exc:
            reason_ko = f"VLM 연결 오류: {exc}"
        finally:
            self._bench_vlm_running = False

        # Ignore stale result if step already changed
        if self.tracker.current_step is None or self.tracker.current_step.id != cur_step.id:
            return

        confirmed = arduino_on_mat and breadboard_on_mat and both_placed and confidence >= 0.72
        rec = EscalationRecord(
            ts=now_ts,
            tier=2,
            reason=f"bench_placement_verify:{cur_step.id}",
            step_id=cur_step.id,
            latency_ms=round(latency_ms, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            confidence=round(confidence, 3),
            result_summary=f"{'DONE' if confirmed else 'WAITING'} (uno={arduino_on_mat}, bb={breadboard_on_mat}) {reason_ko[:70]}",
        )
        self.escalation.records.append(rec)
        self.store.emit("escalation", rec.model_dump(), ts=now_ts)

        emitted: list[GuidanceMessage] = []
        if confirmed:
            tick = self.tracker.complete_current_step_by_vlm(cur_step.id, now_ts)
            self.store.emit("tracker_state", tick.state.model_dump(), ts=now_ts)
            if tick.transitioned_to:
                nxt = self.sop.get_step(tick.transitioned_to)
                if nxt:
                    emitted.append(
                        GuidanceMessage(
                            guidance_id=_new_gid(),
                            ts=now_ts,
                            created_ts=now_ts,
                            type=GuidanceType.STEP_BRIEFING,
                            step_id=nxt.id,
                            text=f"아두이노와 브레드보드 배치를 확인했어요! 다음은 {nxt.name} 단계예요.",
                            channel=GuidanceChannel.AUDIO_AND_SCREEN,
                            priority=GuidancePriority.INFO,
                            confidence=confidence,
                        )
                    )
        elif parse_ok:
            if arduino_on_mat and not breadboard_on_mat:
                hint_txt = "VLM 확인: 아두이노는 배치됐어요 — 브레드보드도 매트 위에 놓아 주세요"
            elif breadboard_on_mat and not arduino_on_mat:
                hint_txt = "VLM 확인: 브레드보드는 확인됐어요 — 아두이노 우노도 매트 위에 놓아 주세요"
            else:
                hint_txt = "VLM 확인: 매트 위에 아두이노 우노와 브레드보드를 나란히 배치해 주세요"
            emitted.append(
                GuidanceMessage(
                    guidance_id=_new_gid(),
                    ts=now_ts,
                    created_ts=now_ts,
                    type=GuidanceType.TARGET_OBJECT_HIGHLIGHT,
                    step_id=cur_step.id,
                    text=hint_txt,
                    channel=GuidanceChannel.SCREEN_ONLY,
                    priority=GuidancePriority.INFO,
                    confidence=confidence,
                )
            )

        for msg in emitted:
            self.emitted_guidances.append(msg)
            self.store.emit("guidance_emitted", msg.model_dump(), ts=now_ts)

        if self.on_async_update:
            self.on_async_update(
                {
                    "type": "async_escalation_update",
                    "ts": now_ts,
                    "tracker_state": self.tracker.state.model_dump(),
                    "guidances": [g.model_dump() for g in emitted],
                    "escalation_records": [rec.model_dump()],
                    "escalation_stats": self.escalation.stats(max(1.0, now_ts - (self._started_ts or now_ts))),
                    "privacy_audit": self.privacy_guard.summary(),
                }
            )

    async def verify_current_step_with_vlm(self) -> dict[str, Any]:
        """Run on-demand Tier 2 VLM visual inspection on the latest frame for the active assembly step."""
        from handlog.core.schemas import GuidanceChannel, GuidancePriority, GuidanceType
        from handlog.guidance.engine import _new_gid

        now_ts = time.time()
        cur = self.tracker.current_step
        if cur is None or self._last_frame_jpeg is None:
            return {"type": "vlm_check", "status": "no_frame", "guidances": []}

        if self.unified_mode and self.unified_tracker is not None:
            self.unified_tracker.set_vlm_busy(True, status_text="Gemma-4 수동 점검 중...")
            res = await self._run_unified_gemma4_step(
                cur,
                UnifiedVLMTrigger(
                    reason="manual_check",
                    frames_jpeg=[self._last_frame_jpeg],
                    ts=now_ts,
                    latest_rgb=self._last_frame_rgb,
                    som_candidates=list(self.unified_tracker._latest_som_candidates),
                ),
                force_announce=True,
            )
            res["type"] = "vlm_check"
            return res

        wiring_txt = "\n".join(f"- {w}" for w in cur.wiring_guide) if cur.wiring_guide else cur.description
        sys_prompt = (
            "당신은 친절하고 중립적인 전자회로 조립 코치입니다. "
            "절대 '틀렸어요/잘못했어요'라고 단정하지 말고, 사진에서 보이는 상태만 1~2문장으로 간결하게 한국어로 안내하고 "
            "확인이 필요한 점은 질문형으로 물어보세요."
        )
        user_prompt = (
            f"현재 단계: {cur.order}. {cur.name}\n"
            f"목표 안내:\n{wiring_txt}\n"
            f"완료 기준: {cur.completion_cue}\n\n"
            "현재 작업대 사진에서 보이는 부품 배치나 배선 상태를 짧게 확인해 주고, "
            "다음으로 진행해도 괜찮을지 부드럽게 물어봐 주세요."
        )
        try:
            resp = await self.tier2_client.chat_vision(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                jpeg_images=[self._last_frame_jpeg],
                max_tokens=160,
                json_mode=False,
            )
            answer = str(resp.get("content", "")).strip() or "화면을 확인했어요. 다음 단계로 넘어갈까요?"
            self.store.emit(
                "escalation",
                {
                    "ts": now_ts,
                    "tier": 2,
                    "reason": "manual_vlm_check",
                    "step_id": cur.id,
                    "latency_ms": resp.get("latency_ms", 0.0),
                    "input_tokens": resp.get("input_tokens", 0),
                    "output_tokens": resp.get("output_tokens", 0),
                    "confidence": 0.9,
                    "result_summary": answer[:140],
                },
                ts=now_ts,
            )
        except Exception as exc:
            answer = f"로컬 VLM(Tier 2)에 연결할 수 없어 현재 단계 체크리스트를 참고해 주세요. ({exc})"

        msg = GuidanceMessage(
            guidance_id=_new_gid(),
            ts=now_ts,
            created_ts=now_ts,
            type=GuidanceType.VOICE_QA,
            step_id=cur.id,
            text=answer,
            citation=f"로컬 VLM 시각 점검 · {cur.order}단계",
            channel=GuidanceChannel.AUDIO_AND_SCREEN,
            priority=GuidancePriority.CONFIRM,
            confidence=0.92,
        )
        self.emitted_guidances.append(msg)
        self.store.emit("guidance_emitted", msg.model_dump(), ts=now_ts)
        return {
            "type": "vlm_check",
            "ts": now_ts,
            "tracker_state": self.tracker.state.model_dump(),
            "guidances": [msg.model_dump()],
            "privacy_audit": self.privacy_guard.summary(),
        }

    async def process_voice_text(self, raw_text: str, ts: float | None = None) -> dict[str, Any]:
        """Process transcribed speech (or manual voice-text input) into metrics, transitions, or Q&A."""
        now_ts = time.time() if ts is None else ts
        if self._started_ts is None:
            self._started_ts = now_ts
        self._last_ts = now_ts

        # Direct voice trigger for on-demand Tier 2 VLM visual inspection ("확인해줘", "봐줘", "점검해줘")
        if any(k in raw_text for k in ("확인해줘", "확인해 줘", "점검해줘", "점검해 줘", "봐줘", "봐 줘")):
            return await self.verify_current_step_with_vlm()

        voice_evt = self.rule_parser.parse(
            raw_text, ts=now_ts, sop=self.sop, current_step=self.tracker.current_step
        )
        self.store.emit("voice_event", voice_evt.model_dump(), ts=now_ts)

        candidates: list[GuidanceMessage] = []
        qa_payload: dict[str, Any] | None = None

        if voice_evt.intent.value == "QUESTION":
            # Fast on-device drawer location answer if user asks where a part is ("어디 있어?")
            if any(k in voice_evt.raw_text for k in ("어디", "위치", "몇 번 칸", "어느 칸")) and self.sop.drawer_slots:
                for slot in self.sop.drawer_slots.values():
                    lbl = str(slot.get("label", ""))
                    short_key = lbl.split("(")[0].strip()
                    if short_key and short_key in voice_evt.raw_text:
                        ans_txt = f"{lbl}은(는) 서랍 {slot.get('position_hint', '')} 칸에 있어요."
                        qa_payload = {"answer": ans_txt, "citation": "부품 서랍 6×11 위치 맵", "used_llm": False}
                        candidates.append(
                            self.guidance_engine.make_qa_guidance(
                                answer=ans_txt,
                                citation=qa_payload["citation"],
                                step_id=self.tracker.state.current_step_id,
                                ts=now_ts,
                            )
                        )
                        break

            # Fast on-device answer if user asks where the current tool is on the bench
            if qa_payload is None and any(k in voice_evt.raw_text for k in ("어디", "위치")) and self.tracker.current_step is not None:
                dir_cue = self.guidance_engine.make_target_direction_cue(
                    self._last_highlights, self.tracker.current_step, self._last_held_tools, now_ts, force=True
                )
                if dir_cue is not None:
                    candidates.append(dir_cue)
                    qa_payload = {"answer": dir_cue.text, "citation": "실시간 작업대 카메라(YOLOE)", "used_llm": False}

            if qa_payload is None:
                qa_payload = await self.qa_assistant.answer_question(
                    question=voice_evt.raw_text,
                    sop=self.sop,
                    state=self.tracker.state,
                    previous_notes_text=self.previous_notes_text,
                )
                self.store.emit(
                    "escalation",
                    {
                        "ts": now_ts,
                        "tier": 3,
                        "reason": "voice_qa",
                        "step_id": self.tracker.state.current_step_id,
                        "latency_ms": qa_payload.get("latency_ms", 0.0),
                        "input_tokens": qa_payload.get("input_tokens", 0),
                        "output_tokens": qa_payload.get("output_tokens", 0),
                        "confidence": 0.95,
                        "result_summary": qa_payload["answer"][:120],
                    },
                    ts=now_ts,
                )
                candidates.append(
                    self.guidance_engine.make_qa_guidance(
                        answer=qa_payload["answer"],
                        citation=qa_payload["citation"],
                        step_id=self.tracker.state.current_step_id,
                        ts=now_ts,
                    )
                )
        else:
            prev_completed = set(self.tracker.state.completed_steps)
            tick = self.tracker.update_voice(voice_evt)
            self.store.emit("tracker_state", tick.state.model_dump(), ts=now_ts)

            if tick.recorded_metric is not None:
                candidates.append(self.guidance_engine.make_metric_echo(tick.recorded_metric, now_ts))
            if tick.value_diff_alert is not None:
                candidates.append(self.guidance_engine.make_value_diff_question(tick.value_diff_alert, now_ts))
            if (
                self.sop.strict_sequential
                and len(self.sop.steps) > 0
                and len(tick.state.completed_steps) == len(self.sop.steps)
                and len(prev_completed) < len(self.sop.steps)
            ):
                from handlog.core.schemas import GuidanceChannel, GuidancePriority, GuidanceType
                from handlog.guidance.engine import _new_gid

                candidates.append(
                    GuidanceMessage(
                        guidance_id=_new_gid(),
                        ts=now_ts,
                        created_ts=now_ts,
                        type=GuidanceType.STEP_BRIEFING,
                        step_id=tick.state.current_step_id,
                        text="모든 조립 단계를 완료했어요. 수고하셨습니다!",
                        channel=GuidanceChannel.AUDIO_AND_SCREEN,
                        priority=GuidancePriority.CONFIRM,
                        confidence=1.0,
                    )
                )
            elif tick.transitioned_to:
                step = self.sop.get_step(tick.transitioned_to)
                if step:
                    if self.unified_mode and self.unified_tracker is not None:
                        self.unified_tracker.reset_for_step(
                            step.id, initial_guide=step.cautions[0] if step.cautions else step.name
                        )
                    brief = self.guidance_engine.make_step_briefing(step, self.sop, now_ts, confidence=0.95)
                    if brief:
                        candidates.append(brief)
            for omit_id in tick.newly_suspected_omissions:
                omit_step = self.sop.get_step(omit_id)
                if omit_step:
                    candidates.append(self.guidance_engine.make_omission_question(omit_step, now_ts))
                    self.tracker.register_pending_question("omission", omit_id, now_ts)
            for exited_id, missing_label in tick.missing_metrics_on_exit:
                rem = self.guidance_engine.make_missing_record_remind(exited_id, missing_label, now_ts)
                if rem is not None:
                    candidates.append(rem)

        decision = self.guidance_policy.evaluate(
            candidates,
            now_ts=now_ts,
            hand_motion_state=self._last_hand_motion,
            current_step_id=self.tracker.state.current_step_id,
        )
        for msg in decision.emitted:
            self.emitted_guidances.append(msg)
            self.store.emit("guidance_emitted", msg.model_dump(), ts=now_ts)

        return {
            "type": "voice_update",
            "ts": now_ts,
            "voice_event": voice_evt.model_dump(),
            "tracker_state": self.tracker.state.model_dump(),
            "guidances": [g.model_dump() for g in decision.emitted],
            "qa": qa_payload,
            "privacy_audit": self.privacy_guard.summary(),
        }

    async def process_audio_pcm(self, pcm_int16_bytes: bytes, ts: float | None = None) -> dict[str, Any] | None:
        now_ts = time.time() if ts is None else ts
        chunk = self.pcm_buffer.push_int16_bytes(pcm_int16_bytes, ts=now_ts)
        if chunk is None:
            return None
        evt = await asyncio.to_thread(
            self.stt_engine.transcribe_chunk,
            chunk.pcm_float32,
            chunk.ts,
            self.sop,
            self.tracker.current_step,
        )
        if evt is None or not evt.raw_text:
            return None
        return await self.process_voice_text(evt.raw_text, ts=evt.ts)

    async def finalize(self, prev_store: SessionStore | None = None) -> dict[str, Any]:
        """Stop background tasks, export privacy audit + MD/Excel lab notes + diff & next-run tips."""
        for task in list(self._bg_tasks):
            if not task.done():
                task.cancel()
        self.video_recorder.close()
        if self.hand_tracker is not None:
            self.hand_tracker.close()

        # Close active step timing cleanly
        cur_id = self.tracker.state.current_step_id
        if cur_id and cur_id in self.tracker.state.step_timings:
            if self.tracker.state.step_timings[cur_id].ended_ts is None:
                self.tracker.state.step_timings[cur_id].ended_ts = self._last_ts or time.time()
                self.store.emit("tracker_state", self.tracker.state.model_dump(), ts=self._last_ts or time.time())

        self.privacy_guard.export_audit(self.store.audit_path)
        rows = build_notebook_rows(self.sop, self.store)

        diff_rows: list[dict[str, Any]] | None = None
        diff_summary_txt: str | None = None
        next_run_tips: dict[str, list[str]] = {}
        if prev_store is not None:
            diff_rows = compute_run_diff(self.sop, prev_store, self.store)
            llm_client = self.tier3_client if self.escalation.enable_tier3 else None
            summary_obj = await summarize_diff_and_tips(self.sop, diff_rows, rows, vlm_client=llm_client)
            diff_summary_txt = summary_obj["cause_summary"]
            next_run_tips = summary_obj["next_run_tips"]

        md_path = export_markdown_notebook(
            self.sop, self.store, rows=rows, next_run_tips=next_run_tips, diff_summary=diff_summary_txt
        )
        xlsx_path = export_excel_notebook(self.sop, self.store, rows=rows, diff_rows=diff_rows)

        duration_sec = max(1.0, self._last_ts - (self._started_ts or self._last_ts))
        esc_stats = self.escalation.stats(duration_sec)
        audit_summary = self.privacy_guard.summary()

        self.store.write_meta(
            {
                "status": "completed",
                "duration_sec": round(duration_sec, 1),
                "escalation_stats": esc_stats,
                "privacy_audit": audit_summary,
                "notebook_md": md_path.name,
                "notebook_xlsx": xlsx_path.name,
                "diff_rows": diff_rows,
                "diff_summary": diff_summary_txt,
                "next_run_tips": next_run_tips,
            }
        )
        return {
            "session_id": self.store.session_id,
            "duration_sec": round(duration_sec, 1),
            "notebook_md": str(md_path),
            "notebook_xlsx": str(xlsx_path),
            "escalation_stats": esc_stats,
            "privacy_audit": audit_summary,
            "diff_rows": diff_rows,
            "diff_summary": diff_summary_txt,
            "next_run_tips": next_run_tips,
        }
