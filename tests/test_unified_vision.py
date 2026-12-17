"""Unit tests for Unified 2-Tier architecture:
  - Tier 1: YOLOE 10ms Visual-Prompt self-lock + OpenCV KLT forward-warp (zero snap-back)
  - Tier 2: Gemma-4-31B compact SoM verifier (~25 tok -> ~0.9s)
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from handlog.core.config import load_config
from handlog.core.event_bus import SessionStore
from handlog.core.pipeline import HandLogPipeline
from handlog.core.schemas import BBox, ToolDetection
from handlog.perception.unified_vision import UnifiedMotionArrowTracker
from handlog.sop.repository import SOPRepository


def _make_textured_scene(w: int = 320, h: int = 240, shift_x: int = 0, shift_y: int = 0) -> np.ndarray:
    rng = np.random.default_rng(42)
    big = np.full((h + 80, w + 80, 3), 210, dtype=np.uint8)
    for y in range(10, h + 70, 20):
        cv2.line(big, (0, y), (w + 80, y), (140, 140, 140), 1)
    for x in range(10, w + 80, 20):
        cv2.line(big, (x, 0), (x, h + 80), (140, 140, 140), 1)
    for _ in range(45):
        cx = int(rng.integers(20, w + 60))
        cy = int(rng.integers(20, h + 60))
        r = int(rng.integers(5, 14))
        col = tuple(int(c) for c in rng.integers(30, 180, size=3))
        cv2.rectangle(big, (cx - r, cy - r), (cx + r, cy + r), col, -1)
    x0 = 40 - shift_x
    y0 = 40 - shift_y
    return big[y0 : y0 + h, x0 : x0 + w].copy()


def test_unified_klt_forward_warp_eliminates_vlm_latency_snapback() -> None:
    """When camera pans DURING a 1s VLM call, forward-warp maps the old box onto the LIVE frame."""
    tracker = UnifiedMotionArrowTracker(locate_interval_sec=99.0, idle_check_sec=99.0)
    f0 = _make_textured_scene(shift_x=0, shift_y=0)
    tracker.process(f0, ts=1.0, frame_jpeg=b"f0", allow_trigger=False)

    # Simulate camera panning +20px right (+0.0625 normalized) AFTER VLM trigger at ts=1.0
    for step in range(1, 6):
        fi = _make_textured_scene(shift_x=step * 4, shift_y=0)
        tracker.process(fi, ts=1.0 + step * 0.1, frame_jpeg=b"fi", allow_trigger=False)

    # VLM finishes at ts=1.6 with a box measured on frame ts=1.0 ([400, 400, 600, 600] -> cx=0.50)
    tracker.apply_vlm_result(
        ts=1.6,
        targets=[{"id": "arduino_uno", "label": "아두이노 우노", "box": [400, 400, 600, 600]}],
        source_ts=1.0,
    )

    arrows = tracker.get_overlay_dict(ts=1.6)["arrows"]
    assert len(arrows) == 1
    # Forward-warped cx should be ~0.5625 (NOT snapped back to 0.50!)
    assert 0.54 <= arrows[0]["cx"] <= 0.59, f"Expected forward-warped cx ~0.5625, got {arrows[0]['cx']}"
    assert 0.48 <= arrows[0]["cy"] <= 0.52


def test_unified_motion_then_settle_emits_3frame_trigger() -> None:
    tracker = UnifiedMotionArrowTracker(
        motion_active_thresh=0.025,
        motion_quiet_thresh=0.015,
        min_active_sec=0.25,
        settle_duration_sec=0.50,
        action_cooldown_sec=1.0,
        locate_interval_sec=99.0,
        idle_check_sec=99.0,
    )
    base = _make_textured_scene()

    r0 = tracker.process(base, ts=1.0, frame_jpeg=b"before", allow_trigger=True)
    assert r0.trigger is not None and r0.trigger.reason == "locate_target"

    for i in range(4):
        moving = base.copy()
        x = 40 + i * 35
        cv2.rectangle(moving, (x, 60), (x + 110, 190), (20, 40, 220), -1)
        ri = tracker.process(moving, ts=1.1 + i * 0.1, frame_jpeg=f"during_{i}".encode(), allow_trigger=True)
        assert ri.motion_state == "active"
        assert ri.trigger is None

    fired = None
    for j in range(8):
        rj = tracker.process(base, ts=1.5 + j * 0.1, frame_jpeg=f"after_{j}".encode(), allow_trigger=True)
        if rj.trigger is not None:
            fired = rj.trigger
            break

    assert fired is not None
    assert fired.reason == "action_settled"
    assert len(fired.frames_jpeg) == 3
    assert fired.frames_jpeg[0] == b"before"


class _FakeUnifiedVLMClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat_vision(
        self,
        system_prompt: str,
        user_prompt: str,
        jpeg_images: list[bytes],
        max_tokens: int = 256,
        json_mode: bool = True,
    ) -> dict[str, Any]:
        self.calls.append({"user_prompt": user_prompt, "num_images": len(jpeg_images), "max_tokens": max_tokens})
        payload = self._responses.pop(0) if self._responses else {"d": False, "c": 0.5, "g": "대기"}
        return {
            "content": json.dumps(payload, ensure_ascii=False),
            "input_tokens": 420,
            "output_tokens": 26,
            "latency_ms": 880.0,
            "model": "gemma-4",
        }


class _FakeYOLOEWithVP:
    """Fake YOLOE detector with a real target + a decoy box to test SoM filtering & Visual Prompt self-lock."""

    def __init__(self) -> None:
        self.vp_locked: dict[str, tuple[float, float, float, float]] = {}

    def configure_for_sop(self, sop: Any) -> list[str]:
        return ["arduino board", "breadboard"]

    def is_visual_locked(self, ko_name: str) -> bool:
        return ko_name in self.vp_locked

    def clear_visual_prompts(self) -> None:
        self.vp_locked.clear()

    def register_visual_prompt(
        self, ko_name: str, image_rgb: np.ndarray, norm_box: tuple[float, float, float, float], distinct_group: str = "general"
    ) -> bool:
        self.vp_locked[ko_name] = norm_box
        return True

    def detect(self, image_rgb: np.ndarray) -> list[ToolDetection]:
        return [
            # Candidate [1]: Real Arduino board
            ToolDetection(
                prompt_label="__vp__" if "아두이노 보드" in self.vp_locked else "arduino board",
                ko_name="아두이노 보드",
                distinct_group="board_obj",
                bbox=BBox(x1=0.15, y1=0.20, x2=0.38, y2=0.48),
                confidence=0.82,
            ),
            # Candidate [2]: Decoy soldering iron misdetected as breadboard!
            ToolDetection(
                prompt_label="breadboard",
                ko_name="브레드보드",
                distinct_group="breadboard_obj",
                bbox=BBox(x1=0.68, y1=0.58, x2=0.92, y2=0.88),
                confidence=0.61,
            ),
        ]


class _DummySTT:
    def configure_for_sop(self, sop: Any) -> None:
        pass

    def transcribe_chunk(self, *args: Any, **kwargs: Any) -> None:
        return None


def test_unified_som_visual_prompt_self_lock_and_step_flow(tmp_path: Path) -> None:
    cfg = load_config(tier_profile="unified")
    cfg["perception"]["unified"]["locate_interval_sec"] = 0.0
    cfg["perception"]["unified"]["action_cooldown_sec"] = 0.0
    cfg["perception"]["unified"]["idle_check_sec"] = 0.1

    sop_repo = SOPRepository(Path(__file__).resolve().parents[1] / "data")
    sop = sop_repo.get("arduino_assembly_v1")
    assert sop is not None

    store = SessionStore(tmp_path, session_id="unified_som_e2e")
    fake_yoloe = _FakeYOLOEWithVP()
    pipe = HandLogPipeline(
        sop=sop,
        cfg=cfg,
        store=store,
        tool_detector=fake_yoloe,
        stt_engine=_DummySTT(),
        save_raw_video=False,
        await_escalation=True,
    )

    assert pipe.unified_mode is True
    assert pipe.hand_tracker is None
    assert pipe.drawer_tracker is None
    assert pipe.tool_detector is fake_yoloe

    fake_vlm = _FakeUnifiedVLMClient(
        [
            # 1) Step 1 locate arduino_uno
            {"d": False, "c": 0.92, "b": [100, 200, 300, 400], "g": "아두이노 우노 꺼내세요"},
            # 2..4) Step 1 pick 3 drawers -> advances to step_2
            {"d": True, "w": "", "c": 0.95, "b": None, "g": "초음파센서로 이동"},
            {"d": True, "w": "", "c": 0.94, "b": None, "g": "LED 녹으로 이동"},
            {"d": True, "w": "", "c": 0.96, "b": None, "g": "작업대로 이동"},
            # 5) Step 2 Gemma-4-First LOC: locates both unlocked boards -> registers BOTH into YOLOE-VP!
            {
                "d": False,
                "c": 0.5,
                "boxes": {"아두이노 보드": [200, 600, 650, 900], "브레드보드": [200, 180, 650, 550]},
                "g": "두 보드를 나란히 놓아주세요",
            },
            # 6) Step 2 FAST check (all targets VP-locked -> max_tokens=45!): complete -> auto-advances to step_3!
            {"d": True, "c": 0.95, "g": "센서와 LED를 꽂아주세요"},
            # 7) Step 3 manual_confirm_complete -> asks confirmation & bumps progress bar to 0.85!
            {"d": True, "c": 0.92, "boxes": {}, "g": "장착 완료! 완료라고 해주세요"},
        ]
    )
    pipe.tier2_client = fake_vlm  # type: ignore[assignment]

    frame = _make_textured_scene()

    async def _run() -> None:
        # Step 1: locate + pick 3 drawers -> step_2
        await pipe.process_frame(frame, ts=1.0, frame_idx=0)
        assert len(pipe.unified_tracker.get_overlay_dict(1.0)["arrows"]) == 1
        await pipe.process_frame(frame, ts=1.5, frame_idx=1)
        await pipe.process_frame(frame, ts=2.0, frame_idx=2)
        await pipe.process_frame(frame, ts=2.5, frame_idx=3)
        assert pipe.tracker.state.current_step_id == "step_2"

        # Step 2 Frame 4: Gemma-4-First LOC (max_tokens=115) -> registers BOTH boards into YOLOE-VP!
        await pipe.process_frame(frame, ts=3.0, frame_idx=4)
        assert pipe.tracker.state.current_step_id == "step_2"
        assert fake_vlm.calls[-1]["max_tokens"] == 115
        assert fake_yoloe.is_visual_locked("아두이노 보드") is True
        assert fake_yoloe.is_visual_locked("브레드보드") is True

        # Step 2 Frame 5: Both targets already VP-locked -> ultra-fast FAST check (max_tokens=45!) -> step_3
        await pipe.process_frame(frame, ts=3.5, frame_idx=5)
        assert fake_vlm.calls[-1]["max_tokens"] == 45
        assert pipe.tracker.state.current_step_id == "step_3"

        # Step 3 Frame 6: manual_confirm -> prompts user, bumps progress to 0.85, advances on voice "네"
        await pipe.process_frame(frame, ts=4.0, frame_idx=6)
        assert pipe.tracker.state.current_step_id == "step_3"
        assert pipe.tracker.state.completion_confidences["step_3"] >= 0.85
        assert any(g.type.value == "user_confirm" for g in pipe.emitted_guidances)
        await pipe.process_voice_text("네", ts=4.5)
        assert pipe.tracker.state.current_step_id == "step_4"

        await pipe.finalize()

    asyncio.run(_run())


def test_unified_lookalike_never_shows_unverified_arrow_and_vp_auto_unlocks() -> None:
    tracker = UnifiedMotionArrowTracker()
    decoy_det = ToolDetection(
        prompt_label="smartphone",
        ko_name="핸드폰",
        distinct_group="phone_obj",
        bbox=BBox(x1=0.2, y1=0.2, x2=0.65, y2=0.75),
        confidence=0.38,  # Low-confidence lookalike (e.g. tablet misread as phone)
    )
    # 1) Low-conf unverified candidate goes to SoM for Gemma-4, but draws ZERO arrow on screen!
    cands = tracker.update_yoloe_detections([decoy_det], ["핸드폰"], ts=1.0)
    assert len(cands) == 1
    assert tracker.get_overlay_dict(ts=1.0)["arrows"] == []

    # 2) If a VP-locked object is rejected by Gemma-4 twice in a row (ids=[]), it auto-unlocks!
    vp_det = ToolDetection(
        prompt_label="__vp__",
        ko_name="핸드폰",
        distinct_group="phone_obj",
        bbox=BBox(x1=0.2, y1=0.2, x2=0.5, y2=0.5),
        confidence=0.80,
    )
    c1 = tracker.update_yoloe_detections([vp_det], ["핸드폰"], ts=2.0, vp_locked_names={"핸드폰"})
    assert len(tracker.get_overlay_dict(ts=2.0)["arrows"]) == 1
    _, unlock1 = tracker.apply_som_verdict(ts=2.1, som_candidates=c1, selected_ids=[], vp_locked_names={"핸드폰"})
    assert unlock1 == []
    _, unlock2 = tracker.apply_som_verdict(ts=3.1, som_candidates=c1, selected_ids=[], vp_locked_names={"핸드폰"})
    assert unlock2 == ["핸드폰"]
    assert tracker.get_overlay_dict(ts=3.1)["arrows"] == []


def test_unified_som_obs_fixes_swapped_yoloe_arduino_breadboard_labels() -> None:
    """If YOLOE swaps Arduino and Breadboard labels, Gemma-4 obs overrides both AND VP cross-class suppresses raw swaps."""
    from handlog.core.schemas import ToolSpec

    tracker = UnifiedMotionArrowTracker()
    specs = [
        ToolSpec(ko_name="아두이노 보드", visual_prompts=["arduino board"], distinct_group="board_obj"),
        ToolSpec(ko_name="브레드보드", visual_prompts=["white breadboard"], distinct_group="breadboard_obj"),
    ]
    # YOLOE mistakenly labels left white breadboard as 아두이노 보드 and right blue Arduino as 브레드보드
    swapped_dets = [
        ToolDetection(
            prompt_label="arduino board",
            ko_name="아두이노 보드",
            distinct_group="board_obj",
            bbox=BBox(x1=0.18, y1=0.25, x2=0.55, y2=0.65),
            confidence=0.72,
        ),
        ToolDetection(
            prompt_label="white breadboard",
            ko_name="브레드보드",
            distinct_group="breadboard_obj",
            bbox=BBox(x1=0.60, y1=0.25, x2=0.90, y2=0.65),
            confidence=0.68,
        ),
    ]
    cands = tracker.update_yoloe_detections(swapped_dets, ["아두이노 보드", "브레드보드"], ts=1.0)
    # Before Gemma-4 certifies them, uncertified swapped raw arrows are NOT shown
    assert tracker.get_overlay_dict(ts=1.0)["arrows"] == []

    # Gemma-4 blindly identifies true objects via obs -> fixes both labels!
    confirmed, _ = tracker.apply_som_verdict(
        ts=1.5,
        som_candidates=cands,
        selected_ids=[1, 2],
        obs_labels={"1": "브레드보드", "2": "아두이노 보드"},
        target_tools=specs,
    )
    by_id = {c["id"]: c["ko_name"] for c in confirmed}
    assert by_id == {1: "브레드보드", 2: "아두이노 보드"}

    # Live arrows now point to the TRUE boards!
    arrows = {a["label"]: a["cx"] for a in tracker.get_overlay_dict(ts=1.5)["arrows"]}
    assert arrows["브레드보드"] < 0.45
    assert arrows["아두이노 보드"] > 0.65

    # Next frame: VP-locked breadboard on left + conflicting raw text arduino on same left box -> raw swap suppressed!
    next_dets = [
        ToolDetection(
            prompt_label="__vp__",
            ko_name="브레드보드",
            distinct_group="breadboard_obj",
            bbox=BBox(x1=0.18, y1=0.25, x2=0.55, y2=0.65),
            confidence=0.88,
        ),
        ToolDetection(
            prompt_label="arduino board",
            ko_name="아두이노 보드",
            distinct_group="board_obj",
            bbox=BBox(x1=0.19, y1=0.26, x2=0.54, y2=0.64),
            confidence=0.75,
        ),
    ]
    tracker.update_yoloe_detections(next_dets, ["아두이노 보드", "브레드보드"], ts=2.7, vp_locked_names={"브레드보드"})
    labels_now = [a["label"] for a in tracker.get_overlay_dict(ts=2.7)["arrows"]]
    assert labels_now == ["브레드보드"]


def test_stale_voice_next_step_never_jumps_backwards_into_completed_step() -> None:
    """Regression: delayed Whisper STT matching Step 3 while on Step 4 must NOT jump backwards and freeze the session."""
    from handlog.core.schemas import VoiceEvent, VoiceIntent
    from handlog.tracker.viterbi_tracker import SOPViterbiTracker

    sop = SOPRepository(Path(__file__).resolve().parents[1] / "data").get("arduino_led_mvp_v1")
    assert sop is not None
    trk = SOPViterbiTracker(sop=sop)
    trk.complete_current_step_by_vlm("step_1", ts=1.0)
    trk.complete_current_step_by_vlm("step_2", ts=2.0)
    trk.complete_current_step_by_vlm("step_3", ts=3.0)
    assert trk.state.current_step_id == "step_4"

    # Delayed Whisper event matching step_3 ("점프선 연결") arrives late while user is on step_4
    stale_voice = VoiceEvent(ts=4.0, raw_text="점프선 연결", intent=VoiceIntent.NEXT_STEP, step_hint="step_3")
    trk.update_voice(stale_voice)
    assert trk.state.current_step_id == "step_4"
    assert "step_4" not in trk.state.completed_steps


def test_casual_step_keyword_does_not_skip_uncompleted_step() -> None:
    """Regression: casual speech mentioning a future step ('이제 점퍼선 연결') must NOT skip step_2 as 대기."""
    from handlog.core.schemas import VoiceEvent, VoiceIntent
    from handlog.perception.stt_parser import KoreanRuleParser
    from handlog.tracker.viterbi_tracker import SOPViterbiTracker

    sop = SOPRepository(Path(__file__).resolve().parents[1] / "data").get("arduino_led_mvp_v1")
    assert sop is not None
    parser = KoreanRuleParser()
    trk = SOPViterbiTracker(sop=sop)
    trk.complete_current_step_by_vlm("step_1", ts=1.0)
    assert trk.state.current_step_id == "step_2"

    # 1) Casual speech mentioning step_3 keyword must parse as OTHER (not NEXT_STEP)
    casual = parser.parse("이제 점퍼선 연결", ts=2.0, sop=sop, current_step=trk.current_step)
    assert casual.intent == VoiceIntent.OTHER
    trk.update_voice(casual)
    assert trk.state.current_step_id == "step_2"
    assert "step_2" not in trk.state.active_omission_suspects

    # 2) Explicit NEXT_STEP with a future step_hint in strict_sequential advances strictly 1 step & marks step_2 done
    explicit_next = VoiceEvent(ts=3.0, raw_text="점퍼선 연결 다음 단계", intent=VoiceIntent.NEXT_STEP, step_hint="step_4")
    trk.update_voice(explicit_next)
    assert trk.state.current_step_id == "step_3"
    assert "step_2" in trk.state.completed_steps
    assert trk.state.completion_confidences["step_2"] == 1.0
    assert "step_2" not in trk.state.active_omission_suspects


def test_multi_target_small_led_merges_with_vp_breadboard_and_triggers_locate() -> None:
    """Simultaneous tracking: VP-locked breadboard must NOT hide KLT green LED or block locating missing targets."""
    tracker = UnifiedMotionArrowTracker()
    bb_det = ToolDetection(
        prompt_label="__vp__",
        ko_name="브레드보드",
        distinct_group="breadboard_obj",
        bbox=BBox(x1=0.03, y1=0.46, x2=0.41, y2=0.86),
        confidence=0.98,
    )
    tracker.update_yoloe_detections([bb_det], ["브레드보드", "녹색 LED"], ts=1.0, vp_locked_names={"브레드보드"})

    # Only 1 of 2 expected targets is visible -> process() should emit locate_target immediately to find 녹색 LED!
    frame = _make_textured_scene()
    res = tracker.process(frame, ts=1.1, frame_jpeg=b"jpg", allow_trigger=True, expected_target_count=2)
    assert res.trigger is not None
    assert res.trigger.reason == "locate_target"

    # Gemma-4 locates tiny green LED (area = 0.00479) -> overlay must show BOTH 브레드보드 and 녹색 LED simultaneously!
    tracker.apply_vlm_result(
        ts=1.5,
        targets=[{"id": "vlm:녹색 LED", "label": "녹색 LED", "box": [344, 112, 395, 206], "status": "target", "confidence": 0.9}],
        replace_anchors=True,
    )
    labels = {a["label"] for a in tracker.get_overlay_dict(ts=1.5)["arrows"]}
    assert labels == {"브레드보드", "녹색 LED"}


def test_sub_checks_hand_off_gate_and_one_shot_milestone_tts(tmp_path: Path) -> None:
    """Verify: (1) Step 1 opening briefing fires on frame_idx=1, (2) locate_target never auto-completes,
    (3) partial sub_checks speaks one-shot TTS exactly once and raises progress, (4) h=False blocks completion."""
    cfg = load_config(tier_profile="unified")
    cfg["perception"]["unified"]["locate_interval_sec"] = 0.0
    cfg["perception"]["unified"]["action_cooldown_sec"] = 0.0
    cfg["perception"]["unified"]["idle_check_sec"] = 0.1

    sop_repo = SOPRepository(Path(__file__).resolve().parents[1] / "data")
    sop = sop_repo.get("arduino_led_mvp_v1")
    assert sop is not None
    assert len(sop.steps[0].sub_checks) == 2

    store = SessionStore(tmp_path, session_id="subcheck_e2e")
    fake_yoloe = _FakeYOLOEWithVP()
    pipe = HandLogPipeline(
        sop=sop,
        cfg=cfg,
        store=store,
        tool_detector=fake_yoloe,
        stt_engine=_DummySTT(),
        save_raw_video=False,
        await_escalation=True,
    )

    fake_vlm = _FakeUnifiedVLMClient(
        [
            # 1) frame_idx=1 locate_target: even if d=True, locate_target MUST NOT auto-complete bench step!
            {"d": True, "c": 0.99, "boxes": {"브레드보드": [200, 180, 650, 550]}, "g": "브레드보드 확인"},
            # 2) periodic_check: breadboard placed, arduino missing -> speaks one-shot milestone TTS ONCE!
            {"h": True, "chk": [False, True], "c": 0.90, "g": "아두이노를 놓아주세요"},
            # 3) periodic_check repeated same state -> MUST NOT repeat milestone TTS!
            {"h": True, "chk": [False, True], "c": 0.90, "g": "아두이노를 놓아주세요"},
            # 4) periodic_check both placed BUT hand still touching (h=False) -> MUST NOT complete yet!
            {"h": False, "chk": [True, True], "c": 0.95, "g": "손을 떼어주세요"},
            # 5) periodic_check both placed AND hand off (h=True) -> completes step_1 -> step_2 with action cue!
            {"h": True, "chk": [True, True], "c": 0.95, "g": "잘 배치하셨습니다"},
        ]
    )
    pipe.tier2_client = fake_vlm  # type: ignore[assignment]
    frame = _make_textured_scene()

    async def _run() -> None:
        # Frame 1 (note frame_idx=1 like real app.py!) -> Step 1 opening briefing fires, locate_target does NOT skip step_1
        await pipe.process_frame(frame, ts=1.0, frame_idx=1)
        assert pipe.tracker.state.current_step_id == "step_1"
        opening_tts = [g for g in pipe.emitted_guidances if g.type.value == "step_briefing" and g.step_id == "step_1"]
        assert len(opening_tts) == 1

        # Frame 2 -> breadboard milestone fires ONCE via AUDIO_AND_SCREEN + progress bar > 0.35
        await pipe.process_frame(frame, ts=1.5, frame_idx=2)
        assert pipe.tracker.state.current_step_id == "step_1"
        assert pipe.tracker.state.completion_confidences["step_1"] >= 0.40
        bb_tts = [g for g in pipe.emitted_guidances if "브레드보드 확인되었어요" in g.text and g.channel.value == "AUDIO_AND_SCREEN"]
        assert len(bb_tts) == 1

        # Frame 3 -> same partial state, MUST NOT repeat milestone TTS!
        await pipe.process_frame(frame, ts=2.0, frame_idx=3)
        bb_tts_after = [g for g in pipe.emitted_guidances if "브레드보드 확인되었어요" in g.text]
        assert len(bb_tts_after) == 1

        # Frame 4 -> both true but h=False (hand still touching) -> still step_1!
        await pipe.process_frame(frame, ts=2.5, frame_idx=4)
        assert pipe.tracker.state.current_step_id == "step_1"

        # Frame 5 -> h=True & chk=[True, True] -> advances to step_2 with Step 2 caution cue!
        await pipe.process_frame(frame, ts=3.0, frame_idx=5)
        assert pipe.tracker.state.current_step_id == "step_2"
        step2_tts = [g for g in pipe.emitted_guidances if g.step_id == "step_2" and g.type.value == "step_briefing"]
        assert len(step2_tts) == 1
        assert "서로 다른 행" in step2_tts[0].text

        # Advance to step_4 (min_connected_wires=2): even if VLM returns chk=[True, True], w=1 MUST block completion!
        pipe.tracker.complete_current_step_by_vlm("step_2", ts=3.1)
        pipe.tracker.complete_current_step_by_vlm("step_3", ts=3.2)
        pipe.unified_tracker.reset_for_step("step_4")
        fake_vlm._responses.extend(
            [
                {"d": False, "c": 0.5, "boxes": {"점퍼선": [100, 100, 300, 300]}, "g": "선 확인"},
                {"h": True, "w": 1, "chk": [True, True], "c": 0.95, "g": "1가닥만 연결됨"},
                {"h": True, "w": 2, "chk": [True, True], "c": 0.95, "g": "2가닥 연결 완료"},
            ]
        )
        await pipe.process_frame(frame, ts=4.0, frame_idx=6)  # locate_target
        await pipe.process_frame(frame, ts=4.5, frame_idx=7)  # w=1 < 2 -> MUST stay on step_4!
        assert pipe.tracker.state.current_step_id == "step_4"
        await pipe.process_frame(frame, ts=5.0, frame_idx=8)  # w=2 >= 2 -> advances to step_5!
        assert pipe.tracker.state.current_step_id == "step_5"

        await pipe.finalize()

    asyncio.run(_run())


def test_loc_skips_vp_lock_when_hand_is_occluding_led(tmp_path: Path) -> None:
    """Regression: pinching a small green LED with fingers (h=False) must NOT permanently poison YOLOE-VP."""
    cfg = load_config(tier_profile="unified")
    cfg["perception"]["unified"]["locate_interval_sec"] = 0.0
    cfg["perception"]["unified"]["action_cooldown_sec"] = 0.0
    cfg["perception"]["unified"]["idle_check_sec"] = 99.0

    sop = SOPRepository(Path(__file__).resolve().parents[1] / "data").get("arduino_led_mvp_v1")
    assert sop is not None
    fake_yoloe = _FakeYOLOEWithVP()
    pipe = HandLogPipeline(
        sop=sop,
        cfg=cfg,
        store=SessionStore(tmp_path, session_id="led_hand_vp"),
        tool_detector=fake_yoloe,
        stt_engine=_DummySTT(),
        save_raw_video=False,
        await_escalation=True,
    )
    pipe.tracker.complete_current_step_by_vlm("step_1", ts=0.5)
    pipe.unified_tracker.reset_for_step("step_2")

    fake_vlm = _FakeUnifiedVLMClient(
        [
            # 1) Hand pinching LED (hand_touching=True) -> MUST NOT register poisoned VP lock!
            {"obs": "hand pinching green LED", "hand_touching": True, "d": False, "c": 0.85, "boxes": {"녹색 LED": [613, 237, 682, 296]}, "g": "LED를 꽂아주세요"},
            # 2) Clean hand-free LED (hand_touching=False, Qwen xyxy box) -> locks cleanly into YOLOE-VP!
            {"obs": "green LED clear on desk", "hand_touching": False, "d": False, "c": 0.90, "boxes": {"녹색 LED": [169, 344, 209, 394]}, "g": "LED를 꽂아주세요"},
        ]
    )
    pipe.tier2_client = fake_vlm  # type: ignore[assignment]
    frame = _make_textured_scene()

    async def _run() -> None:
        await pipe.process_frame(frame, ts=1.0, frame_idx=1)
        assert fake_yoloe.is_visual_locked("녹색 LED") is False

        await pipe.process_frame(frame, ts=6.0, frame_idx=2)
        assert fake_yoloe.is_visual_locked("녹색 LED") is True
        # Verify xyxy -> normalized box conversion put LED at x~0.17..0.21, y~0.34..0.39!
        reg_box = fake_yoloe.vp_locked["녹색 LED"]
        assert abs(reg_box[0] - 0.169) < 0.01 and abs(reg_box[1] - 0.344) < 0.01
        await pipe.finalize()

    asyncio.run(_run())







