"""Unit tests for SAM2ToolTracker, AR polygon contours, and unified pipeline backend selection."""

from __future__ import annotations

import time
import numpy as np

from handlog.core.config import load_config
from handlog.core.pipeline import HandLogPipeline
from handlog.core.schemas import SOPGraph, SOPStep, ToolSpec
from handlog.core.event_bus import SessionStore
from handlog.perception.sam2_tracker import SAM2ToolTracker, _extract_bbox_and_contour
from handlog.perception.tool_detector import YOLOEToolDetector
from handlog.perception.unified_vision import UnifiedMotionArrowTracker


class _FakeSAM2Predictor:
    """Fast offline mock of _PerSlotSAM2Predictor for deterministic unit testing."""

    def __init__(self, score: float = 0.96) -> None:
        self.score = score
        self.slots: dict[int, np.ndarray] = {}
        self.recent_flags: list[bool] = []

    def register_slot_box(
        self, image_bgr: np.ndarray, obj_id: int, xyxy: list[float]
    ) -> tuple[np.ndarray, float]:
        ih, iw = image_bgr.shape[:2]
        mh, mw = 144, 256
        mask = np.zeros((mh, mw), dtype=bool)
        x1 = max(0, min(mw - 1, int(round(xyxy[0] / iw * mw))))
        y1 = max(0, min(mh - 1, int(round(xyxy[1] / ih * mh))))
        x2 = max(x1 + 2, min(mw, int(round(xyxy[2] / iw * mw))))
        y2 = max(y1 + 2, min(mh, int(round(xyxy[3] / ih * mh))))
        mask[y1:y2, x1:x2] = True
        self.slots[obj_id] = mask
        return mask, self.score

    def remove_slot(self, obj_id: int) -> None:
        self.slots.pop(obj_id, None)

    def clear_all_slots(self) -> None:
        self.slots.clear()

    def track_frame(
        self, image_bgr: np.ndarray, update_recent: bool = False, recent_min_score: float = 0.85
    ) -> dict[int, tuple[np.ndarray, float]]:
        self.recent_flags.append(update_recent)
        return {sid: (m.copy(), self.score) for sid, m in self.slots.items()}


def test_extract_bbox_and_contour_handles_small_led_and_rejects_speckles() -> None:
    mask = np.zeros((144, 256), dtype=bool)
    # 5mm green LED sized blob (~10x6 px -> 60 / 36864 = 0.00163)
    mask[50:56, 30:40] = True
    # Tiny 1px noise speckle far away should be dropped from bbox & contour
    mask[130, 240] = True

    parsed = _extract_bbox_and_contour(mask, max_points=32)
    assert parsed is not None
    bbox, contour, area_ratio = parsed
    assert 0.11 <= bbox.x1 <= 0.12
    assert 0.15 <= bbox.x2 <= 0.17
    assert 0.34 <= bbox.y1 <= 0.35
    assert 0.38 <= bbox.y2 <= 0.40
    assert len(contour) >= 4
    assert 0.001 < area_ratio < 0.003

    # Empty mask returns None
    assert _extract_bbox_and_contour(np.zeros((144, 256), dtype=bool)) is None


def test_sam2_tracker_lifecycle_eviction_and_stale_unlock() -> None:
    fake = _FakeSAM2Predictor(score=0.95)
    tracker = SAM2ToolTracker(
        max_obj_num=2,
        recent_update_interval=3,
        conf_threshold=0.30,
        stale_unlock_sec=0.05,
        predictor=fake,
    )
    img = np.zeros((360, 640, 3), dtype=np.uint8)

    # Before locking anything, detect returns [] without touching predictor
    assert tracker.detect(img) == []
    assert fake.recent_flags == []

    # Lock two targets
    assert tracker.register_visual_prompt("브레드보드", img, (0.05, 0.45, 0.40, 0.85), "breadboard_obj")
    assert tracker.register_visual_prompt("녹색 LED", img, (0.12, 0.34, 0.20, 0.40), "sensor_obj")
    assert tracker.is_visual_locked("브레드보드")
    assert tracker.is_visual_locked("녹색 LED")

    dets = tracker.detect(img)
    assert len(dets) == 2
    by_name = {d.ko_name: d for d in dets}
    assert by_name["녹색 LED"].prompt_label == "__sam2__"
    assert len(by_name["녹색 LED"].contour) >= 4

    # Registering a 3rd object when max_obj_num=2 cleanly evicts LRU slot
    tracker._ko_to_slot["브레드보드"].last_used_ts -= 10.0
    assert tracker.register_visual_prompt("아두이노 보드", img, (0.45, 0.50, 0.75, 0.90), "board_obj")
    assert not tracker.is_visual_locked("브레드보드")
    assert tracker.is_visual_locked("아두이노 보드")
    assert tracker.is_visual_locked("녹색 LED")

    # Unregister one target
    assert tracker.unregister_visual_prompt("녹색 LED")
    assert not tracker.is_visual_locked("녹색 LED")
    assert len(tracker.detect(img)) == 1

    # Stale unlock: if object isn't hit for > stale_unlock_sec, is_visual_locked returns False so VLM can re-seed
    time.sleep(0.06)
    assert not tracker.is_visual_locked("아두이노 보드")

    # Clear all
    tracker.clear_visual_prompts()
    assert tracker.detect(img) == []


def test_unified_overlay_propagates_sam2_contour() -> None:
    fake = _FakeSAM2Predictor(score=0.94)
    tracker = SAM2ToolTracker(max_obj_num=4, predictor=fake)
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    assert tracker.register_visual_prompt("아두이노 보드", img, (0.42, 0.54, 0.73, 0.94), "board_obj")
    dets = tracker.detect(img)

    ut = UnifiedMotionArrowTracker()
    ut.update_yoloe_detections(dets, ["아두이노 보드"], ts=1.0, vp_locked_names={"아두이노 보드"})
    ov = ut.get_overlay_dict(ts=1.0)
    assert len(ov["arrows"]) == 1
    ar = ov["arrows"][0]
    assert ar["label"] == "아두이노 보드"
    assert ar["source"] == "sam2"
    assert isinstance(ar["contour"], list)
    assert len(ar["contour"]) >= 4


def test_pipeline_selects_sam2_or_yoloe_from_unified_config(tmp_path) -> None:
    sop = SOPGraph(
        sop_id="test_sam2_sop",
        title="Test",
        steps=[
            SOPStep(
                id="step_1",
                order=1,
                name="배치",
                target_tools=[ToolSpec(ko_name="아두이노 보드", visual_prompts=["arduino"])],
            )
        ],
    )
    cfg = load_config(tier_profile="unified")
    pipe_sam2 = HandLogPipeline(sop=sop, cfg=cfg, store=SessionStore(tmp_path / "s1"))
    assert isinstance(pipe_sam2.tool_detector, SAM2ToolTracker)

    cfg_yoloe = load_config(tier_profile="unified")
    cfg_yoloe["perception"]["unified"]["tracker_backend"] = "yoloe"
    pipe_yoloe = HandLogPipeline(sop=sop, cfg=cfg_yoloe, store=SessionStore(tmp_path / "s2"))
    assert isinstance(pipe_yoloe.tool_detector, YOLOEToolDetector)
