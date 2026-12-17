"""Tests for SOPViterbiTracker, 4-tier EscalationController, and Design Doc 4.2 GuidancePolicy."""

from __future__ import annotations

import pytest

from handlog.core.schemas import (
    BBox,
    FramePerception,
    GestureType,
    GuidanceChannel,
    GuidanceMessage,
    GuidancePriority,
    GuidanceType,
    HandMotionState,
    HandObservation,
    RunMode,
    ToolDetection,
    UserMode,
    VLMVerificationResult,
)
from handlog.guidance.policy import GuidancePolicy
from handlog.perception.stt_parser import KoreanRuleParser
from handlog.sop.converter import create_sample_wetlab_sop
from handlog.tracker.escalation import EscalationController
from handlog.tracker.viterbi_tracker import SOPViterbiTracker


def _fake_perception(
    ts: float,
    held: list[str],
    zone: str | None = None,
    motion: HandMotionState = HandMotionState.MOVING,
    gesture: GestureType = GestureType.NONE,
) -> FramePerception:
    hand = HandObservation(
        handedness="Right",
        bbox=BBox(x1=0.4, y1=0.4, x2=0.6, y2=0.6),
        state=motion,
        gesture=gesture,
        gesture_confirmed=gesture != GestureType.NONE,
        confidence=0.95,
    )
    tools = [
        ToolDetection(
            prompt_label=name,
            ko_name=name,
            distinct_group="solid_tool" if name == "스패튀라" else "liquid_tool",
            bbox=BBox(x1=0.42, y1=0.42, x2=0.58, y2=0.58),
            confidence=0.9,
        )
        for name in held
    ]
    return FramePerception(
        ts=ts,
        frame_idx=int(ts * 10),
        hands=[hand],
        tools=tools,
        held_tools=held,
        active_zone=zone,
        hand_motion_state=motion,
        confirmed_gesture=gesture,
    )


def test_viterbi_tracker_tracks_steps_and_detects_omission() -> None:
    sop = create_sample_wetlab_sop()
    tracker = SOPViterbiTracker(sop)

    # Work on step 1 (weighing) for several frames
    for i in range(1, 10):
        tracker.update_frame(_fake_perception(ts=i * 0.5, held=["스패튀라"], zone="balance_zone"))
    assert tracker.state.current_step_id == "step_1"
    assert tracker.state.completion_confidences["step_1"] >= 0.5

    # Skip step 2 (pipetting) completely and jump straight to step 3 (stirring)!
    omissions_seen: list[str] = []
    for i in range(10, 20):
        tick = tracker.update_frame(_fake_perception(ts=i * 0.5, held=["비커"], zone="mixing_zone"))
        omissions_seen.extend(tick.newly_suspected_omissions)

    assert tracker.state.current_step_id == "step_3"
    assert "step_2" in omissions_seen


def test_value_diff_check_and_thumb_confirmation() -> None:
    sop = create_sample_wetlab_sop()
    tracker = SOPViterbiTracker(sop)
    parser = KoreanRuleParser()

    # Previous value on step_1 is 0.48g (tol 5%). Speaking 0.55g triggers value_diff_alert.
    voice_evt = parser.parse("영점 오오 그램", ts=5.0, sop=sop, current_step=tracker.current_step)
    tick = tracker.update_voice(voice_evt)
    assert tick.recorded_metric is not None
    assert tick.recorded_metric.value == pytest.approx(0.55)
    assert tick.value_diff_alert is not None

    # User gives Thumb_Up -> marks intentional_change=True!
    tick2 = tracker.update_frame(_fake_perception(ts=6.0, held=[], gesture=GestureType.THUMB_UP))
    assert tick2.user_confirmed_action == "intentional_change_confirmed"
    assert tracker.state.recorded_metrics[0].intentional_change is True


def test_stale_vlm_result_is_rejected() -> None:
    sop = create_sample_wetlab_sop()
    tracker = SOPViterbiTracker(sop, stale_response_sec=10.0)
    stale = VLMVerificationResult(
        tier=2,
        trigger_ts=1.0,
        response_ts=20.0,
        epoch=0,
        active_step_id="step_4",
        completed_step_ids=["step_1", "step_2", "step_3"],
        confidence=0.95,
    )
    tracker.apply_vlm_result(stale, now_ts=20.0)
    assert stale.stale is True
    assert tracker.state.current_step_id == "step_1"


def test_guidance_policy_4_2_rules() -> None:
    # 1) Research mode suppresses omission questions by default
    policy_res = GuidancePolicy(user_mode=UserMode.RESEARCH, cooldown_sec=10.0, defer_while_moving=True)
    omit_msg = GuidanceMessage(
        guidance_id="g1",
        ts=10.0,
        created_ts=10.0,
        type=GuidanceType.OMISSION_ORDER_QUESTION,
        step_id="step_2",
        text="용매 분주 기록이 없어요. 건너뛰셨나요?",
        priority=GuidancePriority.CONFIRM,
        confidence=0.9,
    )
    dec = policy_res.evaluate([omit_msg], now_ts=10.0, hand_motion_state=HandMotionState.PAUSED, current_step_id="step_3")
    assert len(dec.emitted) == 0
    assert dec.suppressed[0].suppressed_reason == "research_mode_omission_off"

    # 2) Onboarding mode allows omission questions
    policy_onb = GuidancePolicy(user_mode=UserMode.ONBOARDING, cooldown_sec=10.0, defer_while_moving=True)
    dec2 = policy_onb.evaluate([omit_msg.model_copy()], now_ts=10.0, hand_motion_state=HandMotionState.PAUSED, current_step_id="step_3")
    assert len(dec2.emitted) == 1

    # 3) 10s cooldown suppresses duplicate within 10s
    dec3 = policy_onb.evaluate([omit_msg.model_copy()], now_ts=15.0, hand_motion_state=HandMotionState.PAUSED, current_step_id="step_3")
    assert len(dec3.emitted) == 0
    assert dec3.suppressed[0].suppressed_reason == "cooldown_10.0s"

    # 4) Motion deferral holds INFO audio while moving and releases on PAUSED
    info_msg = GuidanceMessage(
        guidance_id="g2",
        ts=20.0,
        created_ts=20.0,
        type=GuidanceType.STEP_BRIEFING,
        step_id="step_2",
        text="용매 분주 단계예요.",
        priority=GuidancePriority.INFO,
        confidence=0.9,
    )
    dec_mov = policy_onb.evaluate([info_msg], now_ts=20.0, hand_motion_state=HandMotionState.MOVING, current_step_id="step_2")
    assert len(dec_mov.emitted) == 0
    assert dec_mov.deferred_count == 1
    dec_pause = policy_onb.evaluate([], now_ts=22.0, hand_motion_state=HandMotionState.PAUSED, current_step_id="step_2")
    assert len(dec_pause.emitted) == 1
    assert dec_pause.emitted[0].guidance_id == "g2"

    # 5) Low confidence downgrades channel to SCREEN_ONLY
    low_msg = GuidanceMessage(
        guidance_id="g3",
        ts=30.0,
        created_ts=30.0,
        type=GuidanceType.MISSING_RECORD_REMIND,
        step_id="step_1",
        text="투입량을 아직 안 말씀하셨어요.",
        priority=GuidancePriority.INFO,
        confidence=0.4,
    )
    dec_low = policy_onb.evaluate([low_msg], now_ts=30.0, hand_motion_state=HandMotionState.PAUSED, current_step_id="step_2")
    assert dec_low.emitted[0].channel == GuidanceChannel.SCREEN_ONLY

    # 6) Run 1 SILENT_RECORD suppresses everything
    policy_silent = GuidancePolicy(run_mode=RunMode.SILENT_RECORD)
    dec_s = policy_silent.evaluate([info_msg.model_copy()], now_ts=40.0, hand_motion_state=HandMotionState.PAUSED, current_step_id="step_2")
    assert len(dec_s.emitted) == 0


@pytest.mark.asyncio
async def test_escalation_ladder_phone_vs_hub_vs_upper() -> None:
    sop = create_sample_wetlab_sop()

    class MockVerifier:
        def __init__(self, tier: int, conf: float) -> None:
            self.tier = tier
            self.conf = conf

        async def verify(self, sop, state, keyframes_jpeg, trigger_ts, check_completion=False):
            return VLMVerificationResult(
                tier=self.tier,
                trigger_ts=trigger_ts,
                response_ts=trigger_ts + 0.5,
                epoch=state.epoch,
                active_step_id="step_2",
                completed_step_ids=["step_1"],
                confidence=self.conf,
                latency_ms=420.0,
                reason="mock_ok",
            )

    tracker = SOPViterbiTracker(sop)

    # Phone tier: no Tier 2/3 -> falls directly to Tier 4 user confirmation
    esc_phone = EscalationController(enable_tier2=False, enable_tier3=False, enable_tier4_confirm=True)
    esc_phone.push_keyframe(1.0, b"fake_jpeg")
    out_phone = await esc_phone.escalate(sop, tracker.state, "hand_pause", 1.0)
    assert out_phone.needs_user_confirmation is True
    assert [r.tier for r in out_phone.records] == [4]

    # Hub tier: Tier 2 confident (0.85) -> stops at Tier 2!
    esc_hub = EscalationController(
        enable_tier2=True, enable_tier3=False, tier2_verifier=MockVerifier(2, 0.85)  # type: ignore[arg-type]
    )
    esc_hub.push_keyframe(1.0, b"fake_jpeg")
    out_hub = await esc_hub.escalate(sop, tracker.state, "hand_pause", 1.0)
    assert out_hub.needs_user_confirmation is False
    assert [r.tier for r in out_hub.records] == [2]

    # Upper tier: Tier 2 uncertain (0.40) -> climbs to Tier 3 (0.90) -> resolved!
    esc_upper = EscalationController(
        enable_tier2=True,
        enable_tier3=True,
        tier2_verifier=MockVerifier(2, 0.40),  # type: ignore[arg-type]
        tier3_verifier=MockVerifier(3, 0.90),  # type: ignore[arg-type]
    )
    esc_upper.push_keyframe(1.0, b"fake_jpeg")
    out_upper = await esc_upper.escalate(sop, tracker.state, "hand_pause", 1.0)
    assert out_upper.needs_user_confirmation is False
    assert [r.tier for r in out_upper.records] == [2, 3]


def test_gloved_thumb_mask_silhouette_classifier() -> None:
    import numpy as np
    from handlog.perception.tool_detector import classify_glove_mask_thumb, extract_mask_contour

    # Synthetic Thumbs-Up mask: narrow thumb on top, wide fist below (height=140, width=90)
    up_mask = np.zeros((200, 200), dtype=np.uint8)
    up_mask[20:70, 95:125] = 1   # narrow top thumb (width 30)
    up_mask[70:160, 55:145] = 1  # wide fist/palm below (width 90)
    assert classify_glove_mask_thumb(up_mask) == GestureType.THUMB_UP
    contour = extract_mask_contour(up_mask)
    assert len(contour) >= 4
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in contour)

    # Synthetic Thumbs-Down mask: wide fist on top, narrow thumb below
    down_mask = np.zeros((200, 200), dtype=np.uint8)
    down_mask[20:110, 55:145] = 1
    down_mask[110:160, 95:125] = 1
    assert classify_glove_mask_thumb(down_mask) == GestureType.THUMB_DOWN

    # Synthetic Open-Hand mask: wide spread fingers across top
    open_mask = np.zeros((200, 200), dtype=np.uint8)
    open_mask[20:90, 40:150] = 1
    open_mask[90:155, 65:130] = 1
    assert classify_glove_mask_thumb(open_mask) == GestureType.NONE


def test_hoi_edge_gap_detects_side_handle_grip() -> None:
    from handlog.perception.hoi_analyzer import HOIAnalyzer

    sop = create_sample_wetlab_sop()
    hoi = HOIAnalyzer(proximity_threshold=0.15, edge_gap_threshold=0.05, smooth_window_frames=3)
    # Large mug/beaker on right, hand gripping its left edge (center dist ~0.26 > 0.15, but edge gap = 0.02!)
    hand = HandObservation(handedness="Right", bbox=BBox(x1=0.10, y1=0.35, x2=0.33, y2=0.75), confidence=0.9)
    beaker = ToolDetection(
        prompt_label="beaker", ko_name="비커", distinct_group="vessel", bbox=BBox(x1=0.35, y1=0.30, x2=0.65, y2=0.75), confidence=0.9
    )
    held, _ = hoi.analyze([hand], [beaker], sop)
    assert "비커" in held


def test_passive_bench_tools_do_not_cause_instant_step_jump() -> None:
    sop = create_sample_wetlab_sop()
    tracker = SOPViterbiTracker(sop, min_dwell_sec=2.0)

    # Step 2 tool (피펫) & Step 3 tool (비커) merely sit visible on desk, hand NOT holding them!
    passive_tools = [
        ToolDetection(prompt_label="pipette", ko_name="피펫", distinct_group="liquid_tool", bbox=BBox(x1=0.7, y1=0.1, x2=0.8, y2=0.3), confidence=0.9),
        ToolDetection(prompt_label="beaker", ko_name="비커", distinct_group="vessel", bbox=BBox(x1=0.8, y1=0.4, x2=0.95, y2=0.6), confidence=0.9),
    ]
    for i in range(1, 20):
        fp = FramePerception(ts=i * 0.25, frame_idx=i, hands=[], tools=passive_tools, held_tools=[], active_zone=None)
        tracker.update_frame(fp)

    # Must remain calmly on step_1 without jumping to step_2/step_3!
    assert tracker.state.current_step_id == "step_1"


def test_korean_particle_and_once_per_metric_reminder() -> None:
    from handlog.guidance.engine import GuidanceEngine

    eng = GuidanceEngine()
    m1 = eng.make_missing_record_remind("step_1", "시약 A 질량", ts=10.0)
    assert m1 is not None and "질량을 아직" in m1.text
    # Second reminder for same metric on same step must be suppressed (None)
    assert eng.make_missing_record_remind("step_1", "시약 A 질량", ts=25.0) is None

    m2 = eng.make_missing_record_remind("step_2", "용매 부피", ts=30.0)
    assert m2 is not None and "부피를 아직" in m2.text


def test_directional_voice_cue_and_everyday_sop_presets() -> None:
    from pathlib import Path
    from handlog.core.schemas import HighlightBox, SOPGraph
    from handlog.guidance.engine import GuidanceEngine

    sops_dir = Path(__file__).resolve().parents[1] / "data" / "sops"
    for fname in ("powder_dissolution_v1.json", "syringe_dilution_v1.json"):
        g = SOPGraph.model_validate_json((sops_dir / fname).read_text(encoding="utf-8"))
        assert len(g.steps) == 4
        prompts, _ = g.all_visual_prompts()
        assert len(prompts) >= 4

    sop = create_sample_wetlab_sop()
    eng = GuidanceEngine()
    hb = HighlightBox(
        ko_name="스패튀라",
        bbox=BBox(x1=0.6, y1=0.2, x2=0.75, y2=0.35),
        role="current",
        direction_hint="오른손 오른쪽 앞쪽",
    )
    cue = eng.make_target_direction_cue([hb], sop.steps[0], held_tools=[], ts=5.0)
    assert cue is not None
    assert "스패튀라는 오른손 오른쪽 앞쪽에 있어요" in cue.text
    # Second automatic call on same step suppressed unless force=True
    assert eng.make_target_direction_cue([hb], sop.steps[0], held_tools=[], ts=6.0) is None
    assert eng.make_target_direction_cue([hb], sop.steps[0], held_tools=[], ts=6.0, force=True) is not None


@pytest.mark.asyncio
async def test_qa_assistant_falls_back_from_tier3_to_tier2() -> None:
    from handlog.core.schemas import StepTrackerState
    from handlog.vlm.qa_assistant import VoiceQAAssistant

    class FailingClient:
        async def chat_text(self, **kwargs):
            raise RuntimeError("tier3 offline")

    class WorkingTier2Client:
        async def chat_text(self, **kwargs):
            return {
                "content": '{"answer": "저울 영점을 맞추기 위해 필요합니다.", "citation": "SOP 1단계 주의사항"}',
                "latency_ms": 210.0,
                "input_tokens": 50,
                "output_tokens": 20,
                "model": "Qwen/Qwen3-VL-2B-Instruct",
            }

    sop = create_sample_wetlab_sop()
    qa = VoiceQAAssistant(client=FailingClient(), fallback_client=WorkingTier2Client())  # type: ignore[arg-type]
    ans = await qa.answer_question("이거 왜 해?", sop, StepTrackerState(ts=1.0, current_step_id="step_1"))
    assert ans["used_llm"] is True
    assert "영점" in ans["answer"]
    assert "SOP 1단계" in ans["citation"]


def test_landmark_hand_contour_and_polygon_simplify() -> None:
    import numpy as np
    from handlog.perception.hand_tracker import build_hand_contour_from_landmarks
    from handlog.perception.tool_detector import _simplify_normalized_polygon

    # Standard 21-point open hand normalized landmarks
    lm = [
        (0.50, 0.80),  # 0 wrist
        (0.43, 0.74), (0.38, 0.66), (0.35, 0.58), (0.33, 0.50),  # 1-4 thumb
        (0.45, 0.58), (0.44, 0.46), (0.44, 0.37), (0.44, 0.29),  # 5-8 index
        (0.50, 0.56), (0.50, 0.43), (0.50, 0.34), (0.50, 0.25),  # 9-12 middle
        (0.55, 0.58), (0.56, 0.46), (0.56, 0.37), (0.56, 0.30),  # 13-16 ring
        (0.60, 0.62), (0.62, 0.52), (0.63, 0.45), (0.64, 0.38),  # 17-20 pinky
    ]
    contour = build_hand_contour_from_landmarks(lm, aspect_ratio=4.0 / 3.0)
    assert 12 <= len(contour) <= 64
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in contour)
    assert build_hand_contour_from_landmarks(lm[:10]) == []

    # Simplify dense circular polygon
    theta = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    dense = np.stack([0.5 + 0.2 * np.cos(theta), 0.5 + 0.2 * np.sin(theta)], axis=1)
    simp = _simplify_normalized_polygon(dense, max_points=64)
    assert 8 <= len(simp) <= 64
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in simp)


def test_strict_sequential_lift_vs_overlap_and_flanking_placement() -> None:
    from pathlib import Path
    from handlog.perception.hoi_analyzer import HOIAnalyzer
    from handlog.sop.repository import SOPRepository

    sop = SOPRepository(Path("data")).get("practice_phone_cup_mouse_v1")
    assert sop is not None and sop.strict_sequential is True

    hoi = HOIAnalyzer()
    trk = SOPViterbiTracker(sop)

    def _run_frame(t: float, idx: int, hands: list[HandObservation], tools: list[ToolDetection]):
        held, zone = hoi.analyze(hands, tools, sop)
        fp = FramePerception(
            ts=t, frame_idx=idx, hands=hands, tools=tools,
            held_tools=held, held_by_hand=dict(hoi.last_held_by_hand),
            lifted_tools=list(hoi.last_lifted_tools), active_zone=zone,
        )
        return trk.update_frame(fp), held, list(hoi.last_lifted_tools)

    cup_rest = ToolDetection(prompt_label="plastic cup", ko_name="커피컵", distinct_group="cup_obj", bbox=BBox(x1=0.05, y1=0.40, x2=0.22, y2=0.90), confidence=0.95)
    mouse_rest = ToolDetection(prompt_label="computer mouse", ko_name="마우스", distinct_group="anchor_obj", bbox=BBox(x1=0.38, y1=0.72, x2=0.52, y2=0.88), confidence=0.95)
    phone_rest = ToolDetection(prompt_label="cell phone", ko_name="핸드폰", distinct_group="phone_obj", bbox=BBox(x1=0.65, y1=0.72, x2=0.82, y2=0.96), confidence=0.95)

    # 1) Establish resting desk baseline (no hands)
    for i in range(1, 12):
        _run_frame(i * 0.2, i, [], [cup_rest, mouse_rest, phone_rest])

    # 2) Hand merely overlaps stationary cup & hovers near mouse during Step 1 -> must NOT lift cup or jump to step 2/3!
    hand_over_cup = HandObservation(handedness="Right", bbox=BBox(x1=0.08, y1=0.45, x2=0.24, y2=0.75), confidence=0.95)
    for i in range(12, 24):
        tick, held, lifted = _run_frame(i * 0.2, i, [hand_over_cup], [cup_rest, mouse_rest, phone_rest])
    assert trk.state.current_step_id == "step_1"
    assert trk.state.completion_confidences["step_1"] == 0.0
    assert trk.state.completion_confidences["step_2"] == 0.0
    assert trk.state.completion_confidences["step_3"] == 0.0
    assert "커피컵" not in lifted

    # 3) Lift phone with LEFT hand -> completes step_1 (100%) and advances to step_2
    phone_lifted = ToolDetection(prompt_label="cell phone", ko_name="핸드폰", distinct_group="phone_obj", bbox=BBox(x1=0.66, y1=0.25, x2=0.83, y2=0.55), confidence=0.95)
    left_hand = HandObservation(handedness="Left", bbox=BBox(x1=0.64, y1=0.28, x2=0.84, y2=0.58), confidence=0.95)
    for i in range(24, 42):
        _run_frame(i * 0.2, i, [left_hand], [cup_rest, mouse_rest, phone_lifted])
    assert trk.state.current_step_id == "step_2"
    assert "step_1" in trk.state.completed_steps
    assert trk.state.completion_confidences["step_1"] == 1.0

    # 4) Lift coffee cup with RIGHT hand (even if hand occluded behind cup!) -> completes step_2 and advances to step_3
    cup_lifted = ToolDetection(prompt_label="plastic cup", ko_name="커피컵", distinct_group="cup_obj", bbox=BBox(x1=0.06, y1=0.15, x2=0.22, y2=0.62), confidence=0.96)
    for i in range(42, 60):
        _run_frame(i * 0.2, i, [left_hand], [cup_lifted, mouse_rest, phone_lifted])
    assert trk.state.current_step_id == "step_3"
    assert "step_2" in trk.state.completed_steps

    # 5) Place both back down flanking left & right of mouse -> completes step_3 (100%)
    for i in range(60, 80):
        _run_frame(i * 0.2, i, [], [cup_rest, mouse_rest, phone_rest])
    assert "step_3" in trk.state.completed_steps
    assert trk.state.completion_confidences["step_3"] == 1.0


def test_markerless_drawer_tracker_and_arduino_6step_flow() -> None:
    from pathlib import Path
    import cv2
    import numpy as np
    from handlog.perception.drawer_tracker import MarkerlessDrawerTracker
    from handlog.perception.hoi_analyzer import HOIAnalyzer
    from handlog.sop.repository import SOPRepository

    sop = SOPRepository(Path("data")).get("arduino_assembly_v1")
    assert sop is not None and sop.strict_sequential is True and len(sop.steps) == 5
    assert sop.drawer_ref_image and Path(sop.drawer_ref_image).exists()
    assert sop.steps[0].target_drawer_ids == ["arduino_uno", "ultrasonic_sensor", "led_green"]
    assert sop.steps[1].vlm_verify_complete is True
    assert sop.hazard_zones == []
    assert sop.visual_hazards == []

    dt = MarkerlessDrawerTracker(sop.drawer_ref_image, sop.drawer_slots)
    ref_bgr = cv2.imread(sop.drawer_ref_image)
    ref_rgb = cv2.cvtColor(cv2.resize(ref_bgr, (640, 480)), cv2.COLOR_BGR2RGB)

    # Simulate tilted 512x384 1st-person phone view of the drawer cabinet
    M = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [640, 0], [640, 480], [0, 480]]),
        np.float32([[35, 25], [495, 50], [475, 368], [18, 352]]),
    )
    tilted_rgb = cv2.warpPerspective(ref_rgb, M, (512, 384))
    res = dt.process(tilted_rgb, [], ["arduino_uno", "ultrasonic_sensor", "led_green"], ts=1.0)
    assert res["visible"] is True
    assert res["inliers"] >= 30
    assert len(res["slots"]) == 3

    # Simulate hand fingertips reaching into all 3 target drawers -> auto-picks all 3!
    for slot_idx, slot in enumerate(res["slots"]):
        cx, cy = slot["cx"], slot["cy"]
        hand = HandObservation(handedness="Right", bbox=BBox(x1=cx - 0.04, y1=cy - 0.04, x2=cx + 0.04, y2=cy + 0.04), confidence=0.95)
        for k in range(1, 7):
            res = dt.process(tilted_rgb, [hand], ["arduino_uno", "ultrasonic_sensor", "led_green"], ts=2.0 + slot_idx * 2.0 + k * 0.15)
    assert set(res["picked_ids"]) >= {"arduino_uno", "ultrasonic_sensor", "led_green"}

    # Full 5-step Arduino tracker progression (Step 1 drawer picks 3 items, Step 2 bench placement, Step 3-5 voice/thumb)
    trk = SOPViterbiTracker(sop)
    parser = KoreanRuleParser()
    # Step 1 complete via picked drawers (arduino_uno, ultrasonic_sensor, led_green)
    tick = trk.update_frame(
        FramePerception(ts=5.0, frame_idx=1, drawer_visible=True, picked_drawers=["arduino_uno", "ultrasonic_sensor", "led_green"])
    )
    assert tick.transitioned_to == "step_2"
    # Step 2 bench placement with Workspace ROI filtering out clutter outside mat
    hoi = HOIAnalyzer()
    hoi.set_workspace_roi(BBox(x1=0.20, y1=0.35, x2=0.80, y2=0.95))
    clutter = ToolDetection(prompt_label="wire cutters", ko_name="니퍼", bbox=BBox(x1=0.88, y1=0.10, x2=0.96, y2=0.25), confidence=0.9)
    board = ToolDetection(prompt_label="arduino board", ko_name="아두이노 보드", bbox=BBox(x1=0.30, y1=0.55, x2=0.48, y2=0.75), confidence=0.9)
    filtered = hoi.stabilize_tools([clutter, board], [], ts=7.0, sop=sop)
    assert [t.ko_name for t in filtered] == ["아두이노 보드"]
    for k in range(1, 12):
        trk.update_frame(FramePerception(ts=7.0 + k * 0.25, frame_idx=2 + k, tools=[board], drawer_visible=False))
    # Step 2 (vlm_verify_complete=True) must NOT auto-skip just from 1 YOLO box -> stays on step_2 until VLM confirms!
    assert trk.state.current_step_id == "step_2"
    assert trk.state.completion_confidences["step_2"] <= 0.82
    tick_s2 = trk.complete_current_step_by_vlm("step_2", ts=10.5)
    assert tick_s2.transitioned_to == "step_3"
    assert trk.state.current_step_id == "step_3"
    # Step 3 (manual_confirm_complete) must NOT auto-skip just from hands working, completes cleanly on voice
    for k in range(1, 30):
        trk.update_frame(FramePerception(ts=12.0 + k * 0.5, frame_idx=20 + k, hands=[HandObservation(handedness="Right", bbox=BBox(x1=0.4, y1=0.5, x2=0.6, y2=0.7), confidence=0.9)], tools=[board]))
    assert trk.state.current_step_id == "step_3"
    assert trk.state.completion_confidences["step_3"] <= 0.85
    tick_v = trk.update_voice(parser.parse("꽂았어", ts=30.0, sop=sop, current_step=trk.current_step))
    assert tick_v.transitioned_to == "step_4"
    tick_v2 = trk.update_voice(parser.parse("배선 끝", ts=40.0, sop=sop, current_step=trk.current_step))
    assert tick_v2.transitioned_to == "step_5"
    trk.update_voice(parser.parse("확인했어", ts=50.0, sop=sop, current_step=trk.current_step))
    assert len(trk.state.completed_steps) == 5


def test_drawer_ocr_partial_view_and_divider_outline() -> None:
    from pathlib import Path
    import cv2
    import numpy as np
    from handlog.perception.drawer_label_ocr import score_text_for_slot, snap_drawer_quad_from_text_box
    from handlog.perception.drawer_tracker import MarkerlessDrawerTracker
    from handlog.sop.repository import SOPRepository

    # 1) Hangul Jamo fuzzy matching & strict sibling disambiguation
    assert score_text_for_slot("아두이노 우노", "arduino_uno", "아두이노 우노") >= 0.95
    assert score_text_for_slot("아두이노우느", "arduino_uno", "아두이노 우노") >= 0.80
    assert score_text_for_slot("아두이노 나노", "arduino_uno", "아두이노 우노") == 0.0
    assert score_text_for_slot("아두이노 메가", "arduino_uno", "아두이노 우노") == 0.0
    assert score_text_for_slot("브래드보드", "breadboard", "브레드보드") >= 0.85
    assert score_text_for_slot("초음파센서", "ultrasonic_sensor", "초음파센서") >= 0.95
    assert score_text_for_slot("컬러센서", "ultrasonic_sensor", "초음파센서") == 0.0
    assert score_text_for_slot("LED 녹", "led_green", "LED 녹") >= 0.90
    assert score_text_for_slot("LED 적", "led_green", "LED 녹") == 0.0
    assert score_text_for_slot("전선", "jumper_wires", "전선/점퍼선") >= 0.90
    assert score_text_for_slot("전원", "jumper_wires", "전선/점퍼선") == 0.0

    # 2) Physical white-divider compartment outline snapping on real reference cabinet
    sop = SOPRepository(Path("data")).get("arduino_assembly_v1")
    assert sop is not None and sop.drawer_ref_image
    ref_bgr = cv2.imread(sop.drawer_ref_image)
    gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    uno_text_px = np.float32([[0.215 * W, 0.065 * H], [0.285 * W, 0.065 * H], [0.285 * W, 0.080 * H], [0.215 * W, 0.080 * H]])
    quad, _ = snap_drawer_quad_from_text_box(gray, uno_text_px)
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    assert abs(min(xs) - 0.195) < 0.025 and abs(max(xs) - 0.305) < 0.025
    assert abs(min(ys) - 0.062) < 0.020 and abs(max(ys) - 0.145) < 0.025

    # 3) Partial close-up view (ONLY 3x4 mid-left drawers visible; whole cabinet NOT visible!)
    ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
    crop_mid = cv2.resize(
        ref_rgb[int(H * 0.56) : int(H * 0.90), int(W * 0.16) : int(W * 0.56)],
        None,
        fx=2.0,
        fy=2.0,
        interpolation=cv2.INTER_CUBIC,
    )
    dt = MarkerlessDrawerTracker(sop.drawer_ref_image, sop.drawer_slots, sync_ocr=True)
    # Disable SIFT ref to prove OCR + divider snapping finds breadboard & ultrasonic purely from text!
    dt._available = False
    res = dt.process(crop_mid, [], ["breadboard", "ultrasonic_sensor"], ts=1.0)
    assert res["visible"] is True
    assert res["mode"] in ("ocr", "ocr_grid")
    found_ids = {s["id"] for s in res["slots"]}
    assert "breadboard" in found_ids and "ultrasonic_sensor" in found_ids
    # KLT carry-over on slightly shifted next frame with OCR paused
    dt.sync_ocr = False
    dt._last_ocr_dispatch_ts = 10.0
    shifted = cv2.warpAffine(crop_mid, np.float32([[1, 0, -8], [0, 1, 4]]), (crop_mid.shape[1], crop_mid.shape[0]))
    res_klt = dt.process(shifted, [], ["breadboard", "ultrasonic_sensor"], ts=1.05)
    assert res_klt["visible"] is True and len(res_klt["slots"]) == 2

    # 4) VLM action verification gate: mere 2D hand hover must NEVER auto-pick; emits multi-frame clip instead!
    dt_vlm = MarkerlessDrawerTracker(sop.drawer_ref_image, sop.drawer_slots, sync_ocr=True, require_vlm_confirm=True)
    dt_vlm._available = False
    r0 = dt_vlm.process(crop_mid, [], ["breadboard", "ultrasonic_sensor"], ts=1.0)
    bb_slot = next(s for s in r0["slots"] if s["id"] == "breadboard")
    cx, cy = bb_slot["cx"], bb_slot["cy"]
    hand = HandObservation(handedness="Right", bbox=BBox(x1=cx - 0.04, y1=cy - 0.04, x2=cx + 0.04, y2=cy + 0.04), confidence=0.95)
    # Hover over drawer for 0.6s -> must NOT auto-pick!
    dt_vlm.sync_ocr = False
    dt_vlm._last_ocr_dispatch_ts = 20.0
    for k in range(1, 5):
        r_hov = dt_vlm.process(crop_mid, [hand], ["breadboard", "ultrasonic_sensor"], ts=1.0 + k * 0.15)
        assert "breadboard" not in r_hov["picked_ids"]
    # Withdraw hand -> emits multi-frame clip for Tier 2 VLM judge (still NOT picked until VLM confirms!)
    r_out = dt_vlm.process(crop_mid, [], ["breadboard", "ultrasonic_sensor"], ts=1.8)
    assert "breadboard" not in r_out["picked_ids"]
    assert len(r_out["pending_vlm_picks"]) == 1
    assert r_out["pending_vlm_picks"][0]["slot_id"] == "breadboard"
    assert len(r_out["pending_vlm_picks"][0]["frames"]) >= 2
    # VLM rejects hover -> stays unpicked; VLM confirms actual pick -> marked picked!
    dt_vlm.reject_pick("breadboard", ts=2.0)
    assert "breadboard" not in dt_vlm.picked_slots
    dt_vlm.confirm_picked("breadboard")
    assert "breadboard" in dt_vlm.picked_slots

    # 5) False THUMB_UP while pulling drawer handle must NEVER skip Step 1 drawer phase!
    trk = SOPViterbiTracker(sop)
    tick_t = trk.update_frame(
        FramePerception(ts=3.0, frame_idx=1, drawer_visible=True, picked_drawers=["arduino_uno"], confirmed_gesture=GestureType.THUMB_UP)
    )
    assert tick_t.transitioned_to is None
    assert trk.state.current_step_id == "step_1"

    # 6) VLM blind label disambiguation: if OCR mis-locked onto '아두이노 나노', VLM shifts box 1 row UP to '아두이노 우노'!
    dt_vlm._ocr_tracked["arduino_uno"] = {
        "quad": [(0.20, 0.40), (0.45, 0.40), (0.45, 0.58), (0.20, 0.58)],
        "text_quad": None,
        "read_text": "아두이노 우노",
        "source": "ocr",
        "score": 0.80,
        "vlm_verified": False,
        "last_seen_ts": 5.0,
    }
    outcome = dt_vlm.apply_vlm_label_result("arduino_uno", "아두이노 나노", 0.96, ts=5.1)
    assert outcome == "shifted_from:아두이노 나노"
    shifted = dt_vlm._ocr_tracked["arduino_uno"]
    assert shifted["vlm_verified"] is True
    # Shifted 1 drawer UP (y center moved from ~0.49 up to ~0.30)
    assert sum(p[1] for p in shifted["quad"]) * 0.25 < 0.35

    # 7) Real object-detected soldering iron hazard warning works across ALL steps (drawer & bench) & stays off when absent!
    from tempfile import TemporaryDirectory
    from handlog.core.event_bus import SessionStore
    from handlog.core.pipeline import HandLogPipeline
    with TemporaryDirectory() as td:
        pipe = HandLogPipeline(
            sop=sop,
            cfg={"escalation": {"enable_tier2": False, "enable_tier3": False}},
            store=SessionStore(td),
            hand_tracker=object(),
            tool_detector=type("DummyTD", (), {"configure_for_sop": lambda self, s: None})(),
            stt_engine=object(),
        )
        # No soldering iron detected in camera -> 0 overlays, 0 warnings!
        ov_none, al_none = pipe._evaluate_hazard_zones(
            [HandObservation(handedness="Right", bbox=BBox(x1=0.70, y1=0.60, x2=0.85, y2=0.75), confidence=0.9)],
            sop.steps[1],
            ts=10.0,
            detected_hazards=[],
        )
        assert ov_none == [] and al_none == []
        det_iron = [
            {
                "id": "soldering_iron",
                "label": "고온 인두기",
                "bbox": [0.68, 0.48, 0.99, 0.90],
                "warn_margin": 0.11,
                "warning_text": "주의! 인두기가 가까이 있어요.",
            }
        ]
        # Step 1 (drawer phase!) with detected soldering iron & hand approaching -> ACTIVE red warning + URGENT alert!
        ov_s1, al_s1 = pipe._evaluate_hazard_zones(
            [HandObservation(handedness="Right", bbox=BBox(x1=0.58, y1=0.55, x2=0.70, y2=0.70), confidence=0.9)],
            sop.steps[0],
            ts=11.0,
            detected_hazards=det_iron,
        )
        assert len(ov_s1) == 1 and ov_s1[0]["active"] is True
        assert "Right" in ov_s1[0]["approaching_hands"]
        assert len(al_s1) == 1 and al_s1[0].priority.value == "URGENT"
        # Step 2 (bench phase) with hand far on left -> inactive outline, no alert
        ov_far, al_far = pipe._evaluate_hazard_zones(
            [HandObservation(handedness="Left", bbox=BBox(x1=0.10, y1=0.20, x2=0.25, y2=0.35), confidence=0.9)],
            sop.steps[1],
            ts=12.0,
            detected_hazards=det_iron,
        )
        assert len(ov_far) == 1 and ov_far[0]["active"] is False and al_far == []







