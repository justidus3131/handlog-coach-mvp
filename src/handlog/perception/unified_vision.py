"""Unified 2-Tier Vision Helper:
  - Tier 1a (Bench/Desk): YOLOE-11s-seg (~10ms, 30 FPS) with Gemma-4 Visual-Prompt self-lock & Set-of-Mark (SoM)
  - Tier 1b (Motion/Drawer): OpenCV camera-compensated motion/settle trigger + KLT affine forward-warp (zero snap-back)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class TargetArrowAnchor:
    """A single target object / drawer slot arrow displayed smoothly at 30 FPS."""

    anchor_id: str
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    status: str = "target"  # "target" | "done" | "warning"
    confidence: float = 0.9
    updated_ts: float = 0.0
    source: str = "vlm"  # "vlm" | "yoloe" | "yoloe_vp" | "sam2"
    contour: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class UnifiedVLMTrigger:
    """Trigger emitted by Tier 1 to wake Tier 2 Gemma-4-31B."""

    reason: str  # "action_settled" | "locate_target" | "periodic_check" | "manual_check"
    frames_jpeg: list[bytes]
    ts: float
    latest_rgb: np.ndarray | None = None
    som_candidates: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class UnifiedFrameResult:
    """Per-frame lightweight perception output."""

    motion_state: str  # "idle" | "active" | "settling"
    motion_score: float
    cam_shift: float
    trigger: UnifiedVLMTrigger | None = None
    overlay: dict[str, Any] = field(default_factory=dict)


def _iou_tuple(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def build_som_image(
    image_rgb: np.ndarray,
    candidates: list[dict[str, Any]],
    max_side: int = 960,
    quality: int = 82,
) -> bytes:
    """Render clean numbered Set-of-Mark [1], [2], ... tags onto a frame copy for 2-token VLM selection."""
    h, w = image_rgb.shape[:2]
    scale = min(1.0, max_side / max(1, max(h, w)))
    nw, nh = max(64, int(round(w * scale))), max(48, int(round(h * scale)))
    vis = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

    palette = [
        (0, 255, 255),  # yellow
        (0, 255, 128),  # mint
        (255, 190, 0),  # cyan-blue
        (255, 110, 255),  # magenta
        (80, 180, 255),  # orange
        (160, 255, 80),  # lime
    ]
    for c in candidates:
        cid = int(c["id"])
        x1, y1, x2, y2 = c["box"]
        px1, py1 = int(x1 * nw), int(y1 * nh)
        px2, py2 = int(x2 * nw), int(y2 * nh)
        col = palette[(cid - 1) % len(palette)]
        cv2.rectangle(vis_bgr, (px1, py1), (px2, py2), col, 2)
        tag = f"[{cid}]"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        tx = max(2, min(nw - tw - 8, px1))
        ty = max(th + 8, py1)
        cv2.rectangle(vis_bgr, (tx, ty - th - 6), (tx + tw + 8, ty + 2), (10, 14, 24), -1)
        cv2.rectangle(vis_bgr, (tx, ty - th - 6), (tx + tw + 8, ty + 2), col, 1)
        cv2.putText(vis_bgr, tag, (tx + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


class UnifiedMotionArrowTracker:
    """Tier 1 tracker combining:
    - Live YOLOE 30 FPS object arrows (with Gemma-4 SoM certification & Visual Prompt self-lock)
    - Camera-compensated OpenCV motion/settle trigger (captures before -> during -> after 3-frame clips)
    - Frame-history KLT affine forward-warp so Step 1 drawer arrows NEVER snap back after 1s VLM latency
    """

    def __init__(
        self,
        motion_active_thresh: float = 0.030,
        motion_quiet_thresh: float = 0.016,
        min_active_sec: float = 0.30,
        settle_duration_sec: float = 0.55,
        action_cooldown_sec: float = 1.6,
        locate_interval_sec: float = 2.4,
        idle_check_sec: float = 3.5,
        anchor_ttl_sec: float = 10.0,
        work_max_side: int = 320,
    ) -> None:
        self.motion_active_thresh = motion_active_thresh
        self.motion_quiet_thresh = motion_quiet_thresh
        self.min_active_sec = min_active_sec
        self.settle_duration_sec = settle_duration_sec
        self.action_cooldown_sec = action_cooldown_sec
        self.locate_interval_sec = locate_interval_sec
        self.idle_check_sec = idle_check_sec
        self.anchor_ttl_sec = anchor_ttl_sec
        self.work_max_side = work_max_side

        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._work_w: int = 320
        self._work_h: int = 180
        # Recent per-frame camera transforms (ts, M_2x3 in normalized 0..1 coordinates) for forward-warping VLM boxes
        self._affine_history: deque[tuple[float, np.ndarray]] = deque(maxlen=180)

        # Motion -> Settle state machine
        self._state: str = "idle"
        self._motion_started_ts: float = 0.0
        self._quiet_started_ts: float = 0.0
        self._active_accum_sec: float = 0.0
        self._last_ts: float = 0.0

        # Chronological 3-frame clip buffers
        self._quiet_before_jpeg: bytes | None = None
        self._before_jpeg: bytes | None = None
        self._peak_jpeg: bytes | None = None
        self._peak_motion_score: float = 0.0

        # VLM & overlay state
        self.vlm_busy: bool = False
        self.last_vlm_latency_ms: float = 0.0
        self.next_guide: str = ""
        self.status_text: str = "화면 확인 준비 중..."
        self._last_trigger_ts: float = -1e9
        self._last_locate_ts: float = -1e9
        self._last_any_vlm_ts: float = -1e9
        self._active_step_id: str | None = None

        # Drawer/KLT anchors (used when YOLOE is off, e.g. Step 1 Korean drawers)
        self._klt_anchors: list[TargetArrowAnchor] = []
        # Live 30 FPS YOLOE arrows (used on bench/desk steps)
        self._yoloe_anchors: dict[str, TargetArrowAnchor] = {}
        self._latest_som_candidates: list[dict[str, Any]] = []
        # Gemma-4 SoM rejected decoy regions: list of (expire_ts, ko_name, box_tuple)
        self._rejected_zones: list[tuple[float, str, tuple[float, float, float, float]]] = []
        self._certified_names: set[str] = set()
        self._vp_reject_streaks: dict[str, int] = {}
        self._last_fb_box: dict[str, tuple[float, float, float, float]] = {}
        self._picked_drawers: set[str] = set()

    @property
    def picked_drawers(self) -> set[str]:
        return self._picked_drawers

    def mark_drawer_picked(self, slot_id: str) -> None:
        self._picked_drawers.add(slot_id)
        self._klt_anchors = [a for a in self._klt_anchors if a.anchor_id != slot_id]
        self._last_locate_ts = -1e9

    def reset_for_step(self, step_id: str | None, initial_guide: str = "") -> None:
        if step_id == self._active_step_id:
            return
        self._active_step_id = step_id
        self._klt_anchors.clear()
        self._yoloe_anchors.clear()
        self._latest_som_candidates.clear()
        self._rejected_zones.clear()
        self._vp_reject_streaks.clear()
        self._last_fb_box.clear()
        self._state = "idle"
        self._active_accum_sec = 0.0
        self._before_jpeg = None
        self._peak_jpeg = None
        self._peak_motion_score = 0.0
        self._last_locate_ts = -1e9
        self._last_any_vlm_ts = -1e9
        if initial_guide:
            self.next_guide = initial_guide
        self.status_text = "목표 위치 탐색 중..."

    def clear_anchors(self) -> None:
        self._klt_anchors.clear()
        self._yoloe_anchors.clear()
        self._rejected_zones.clear()
        self._certified_names.clear()
        self._vp_reject_streaks.clear()
        self._last_fb_box.clear()
        self._last_locate_ts = -1e9

    def set_vlm_busy(self, busy: bool, status_text: str | None = None) -> None:
        self.vlm_busy = busy
        if status_text is not None:
            self.status_text = status_text

    def _forward_warp_box(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        source_ts: float | None,
    ) -> tuple[float, float, float, float] | None:
        """Compose all camera transforms captured AFTER source_ts so VLM boxes never snap back."""
        if source_ts is None or not self._affine_history:
            return (x1, y1, x2, y2)

        H = np.eye(3, dtype=np.float64)
        applied = 0
        for t_hist, M_norm in self._affine_history:
            if t_hist > source_ts:
                H_step = np.eye(3, dtype=np.float64)
                H_step[:2, :] = M_norm
                H = H_step @ H
                applied += 1
        if applied == 0:
            return (x1, y1, x2, y2)

        pts = np.array(
            [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
            dtype=np.float64,
        )
        warped = pts @ H[:2, :].T
        xs = warped[:, 0]
        ys = warped[:, 1]
        nx1, nx2 = float(xs.min()), float(xs.max())
        ny1, ny2 = float(ys.min()), float(ys.max())
        ncx, ncy = (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5
        if ncx < -0.08 or ncx > 1.08 or ncy < -0.08 or ncy > 1.08:
            return None
        return (
            max(0.0, min(1.0, nx1)),
            max(0.0, min(1.0, ny1)),
            max(0.0, min(1.0, nx2)),
            max(0.0, min(1.0, ny2)),
        )

    def apply_vlm_result(
        self,
        ts: float,
        targets: list[dict[str, Any]] | None = None,
        next_guide: str | None = None,
        status_text: str | None = None,
        latency_ms: float | None = None,
        replace_anchors: bool = True,
        source_ts: float | None = None,
    ) -> None:
        """Update KLT drawer/fallback arrows (with forward-warp compensation) & next-action guide."""
        self._last_any_vlm_ts = ts
        if latency_ms is not None and latency_ms > 0:
            self.last_vlm_latency_ms = round(float(latency_ms), 1)
        if next_guide:
            self.next_guide = next_guide.strip()
        if status_text:
            self.status_text = status_text.strip()

        if targets is not None:
            new_anchors: list[TargetArrowAnchor] = []
            for idx, item in enumerate(targets):
                box = item.get("box") or item.get("box_2d")
                if not box or len(box) != 4:
                    continue
                try:
                    ymin, xmin, ymax, xmax = [float(v) for v in box]
                except Exception:
                    continue
                if max(abs(ymin), abs(xmin), abs(ymax), abs(xmax)) > 1.5:
                    ymin, xmin, ymax, xmax = ymin / 1000.0, xmin / 1000.0, ymax / 1000.0, xmax / 1000.0
                x1 = max(0.0, min(1.0, min(xmin, xmax)))
                x2 = max(0.0, min(1.0, max(xmin, xmax)))
                y1 = max(0.0, min(1.0, min(ymin, ymax)))
                y2 = max(0.0, min(1.0, max(ymin, ymax)))
                bw, bh = x2 - x1, y2 - y1
                if bw < 0.010 or bh < 0.010 or (bw * bh) > 0.88:
                    continue
                warped = self._forward_warp_box(x1, y1, x2, y2, source_ts=source_ts)
                if warped is None:
                    continue
                wx1, wy1, wx2, wy2 = warped
                new_anchors.append(
                    TargetArrowAnchor(
                        anchor_id=str(item.get("id") or f"t{idx}"),
                        label=str(item.get("label") or "목표").strip(),
                        x1=wx1,
                        y1=wy1,
                        x2=wx2,
                        y2=wy2,
                        cx=(wx1 + wx2) * 0.5,
                        cy=(wy1 + wy2) * 0.5,
                        status=str(item.get("status") or "target"),
                        confidence=float(item.get("confidence", 0.9)),
                        updated_ts=ts,
                        source="vlm",
                    )
                )
            if replace_anchors or new_anchors:
                self._klt_anchors = new_anchors

    def update_yoloe_detections(
        self,
        detections: list[Any],
        target_names: list[str],
        ts: float,
        vp_locked_names: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Update live 30 FPS YOLOE object arrows & build numbered Set-of-Mark candidate list."""
        vp_locked = vp_locked_names or set()
        self._rejected_zones = [rz for rz in self._rejected_zones if rz[0] > ts]

        target_set = set(target_names)
        # Filter detections relevant to current step (or all detections if step has no named target tools)
        relevant = [d for d in detections if (not target_set or d.ko_name in target_set)]

        # Build deduplicated numbered SoM candidates (up to 6 boxes, highest confidence first)
        sorted_rel = sorted(
            relevant,
            key=lambda d: (1 if getattr(d, "prompt_label", "") in ("__vp__", "__sam2__") else 0, float(d.confidence)),
            reverse=True,
        )
        som_cands: list[dict[str, Any]] = []
        for d in sorted_rel:
            b = (float(d.bbox.x1), float(d.bbox.y1), float(d.bbox.x2), float(d.bbox.y2))
            if any(_iou_tuple(b, c["box"]) > 0.55 and c["ko_name"] == d.ko_name for c in som_cands):
                continue
            plbl = str(getattr(d, "prompt_label", ""))
            som_cands.append(
                {
                    "id": len(som_cands) + 1,
                    "ko_name": str(d.ko_name),
                    "distinct_group": str(getattr(d, "distinct_group", "general")),
                    "box": b,
                    "conf": round(float(d.confidence), 3),
                    "is_vp": plbl in ("__vp__", "__sam2__"),
                    "is_sam2": plbl == "__sam2__",
                    "contour": list(getattr(d, "contour", []) or []),
                }
            )
            if len(som_cands) >= 6:
                break
        self._latest_som_candidates = som_cands

        # Pick best live 30 FPS arrow per target object (ignoring Gemma-4 rejected decoy boxes!)
        # Collect boxes already claimed by a Visual-Prompt locked class so raw text guesses for a DIFFERENT
        # class on the exact same physical object (e.g. raw 'arduino' on VP-locked 'breadboard') are suppressed!
        vp_claimed_boxes: list[tuple[str, tuple[float, float, float, float]]] = [
            (str(c["ko_name"]), c["box"]) for c in som_cands if c["is_vp"]
        ]

        best_per_name: dict[str, dict[str, Any]] = {}
        for c in som_cands:
            ko = c["ko_name"]
            # If this object is already Visual-Prompt locked, prefer VP detections over raw text guesses
            if ko in vp_locked and not c["is_vp"]:
                if any(other["ko_name"] == ko and other["is_vp"] for other in som_cands):
                    continue
            # Suppress raw text detections that overlap a different VP-locked physical object
            if not c["is_vp"] and any(
                vp_ko != ko and _iou_tuple(c["box"], vp_box) > 0.45 for vp_ko, vp_box in vp_claimed_boxes
            ):
                continue
            # Suppress boxes overlapping Gemma-4 rejected decoy zones
            if any(rz_ko == ko and _iou_tuple(c["box"], rz_box) > 0.35 for _, rz_ko, rz_box in self._rejected_zones):
                continue
            # Only show live arrows once certified by Gemma-4 (or VP-locked) so unverified YOLOE label swaps don't flash
            is_trusted = c["is_vp"] or (ko in vp_locked) or (ko in self._certified_names)
            if not is_trusted:
                continue
            if ko not in best_per_name:
                best_per_name[ko] = c

        for ko, c in best_per_name.items():
            x1, y1, x2, y2 = c["box"]
            prev = self._yoloe_anchors.get(ko)
            if prev is not None and (ts - prev.updated_ts) <= 1.2:
                # Adaptive EMA: snap instantly (alpha=0.92) on sudden object/camera movement, smooth (0.45) when steady!
                ncx, ncy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                move_dist = float(np.hypot(ncx - prev.cx, ncy - prev.cy))
                alpha = 0.92 if move_dist >= 0.022 else 0.45
                x1 = prev.x1 * (1.0 - alpha) + x1 * alpha
                y1 = prev.y1 * (1.0 - alpha) + y1 * alpha
                x2 = prev.x2 * (1.0 - alpha) + x2 * alpha
                y2 = prev.y2 * (1.0 - alpha) + y2 * alpha
            src = "sam2" if c.get("is_sam2") else ("yoloe_vp" if (c["is_vp"] or ko in vp_locked) else "yoloe")
            self._yoloe_anchors[ko] = TargetArrowAnchor(
                anchor_id=f"yoloe:{ko}",
                label=ko,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                cx=(x1 + x2) * 0.5,
                cy=(y1 + y2) * 0.5,
                status="target",
                confidence=float(c["conf"]),
                updated_ts=ts,
                source=src,
                contour=list(c.get("contour") or []),
            )

        # Hold briefly (1.1s, bridged smoothly by KLT optical flow!) across fast motion blur / hand occlusion
        for ko in list(self._yoloe_anchors.keys()):
            if (ts - self._yoloe_anchors[ko].updated_ts) > 1.10 or (target_set and ko not in target_set):
                self._yoloe_anchors.pop(ko, None)

        return som_cands

    def confirm_fallback_box_consistent(
        self, ko_name: str, box: tuple[float, float, float, float]
    ) -> bool:
        """Require 2 consistent fallback detections (IoU >= 0.40) before VP-locking without YOLOE agreement."""
        prev = self._last_fb_box.get(ko_name)
        self._last_fb_box[ko_name] = box
        if prev is None:
            return False
        return _iou_tuple(prev, box) >= 0.40

    def apply_som_verdict(
        self,
        ts: float,
        som_candidates: list[dict[str, Any]],
        selected_ids: list[int],
        vp_locked_names: set[str] | None = None,
        obs_labels: dict[str, str] | None = None,
        target_tools: list[Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Certify Gemma-4-selected SoM boxes using Gemma-4's TRUE obs identity (fixing YOLOE label swaps!),
        suppress rejected decoys, and auto-unlock stale VP locks."""
        vp_locked = vp_locked_names or set()
        obs_map = obs_labels or {}
        sel_set = set(selected_ids)
        confirmed: list[dict[str, Any]] = []
        confirmed_names: set[str] = set()

        def _resolve_true_tool(raw_obs: str, fallback_ko: str, fallback_grp: str) -> tuple[str, str]:
            """Map Gemma-4's observed Korean name to the matching SOP target tool if unambiguous."""
            if not raw_obs or not target_tools:
                return fallback_ko, fallback_grp
            obs_norm = raw_obs.replace(" ", "").lower()
            if not obs_norm:
                return fallback_ko, fallback_grp
            best_match: tuple[int, str, str] | None = None
            for tt in target_tools:
                ko_name = str(tt.ko_name)
                ko_norm = ko_name.replace(" ", "").lower()
                # Check exact / substring / primary keyword overlap (e.g. "아두이노" in "아두이노 보드")
                score = 0
                if obs_norm == ko_norm:
                    score = 100
                elif obs_norm in ko_norm or ko_norm in obs_norm:
                    score = 80
                else:
                    parts = [p.lower() for p in ko_name.split() if len(p) >= 2]
                    for p in parts:
                        if p in obs_norm:
                            score = max(score, 60 + len(p))
                    # Also check English visual prompts if VLM answered in English (e.g. "arduino", "breadboard")
                    for vp_txt in getattr(tt, "visual_prompts", []) or []:
                        for w in str(vp_txt).lower().split():
                            if len(w) >= 4 and w in obs_norm:
                                score = max(score, 55)
                if score > 0 and (best_match is None or score > best_match[0]):
                    best_match = (score, ko_name, str(getattr(tt, "distinct_group", "general")))
            if best_match is not None:
                return best_match[1], best_match[2]
            return fallback_ko, fallback_grp

        for c in som_candidates:
            cid = int(c["id"])
            if cid in sel_set:
                orig_ko = str(c["ko_name"])
                orig_grp = str(c.get("distinct_group", "general"))
                raw_obs = str(obs_map.get(str(cid), "") or "").strip()
                true_ko, true_grp = _resolve_true_tool(raw_obs, orig_ko, orig_grp)

                # If YOLOE had swapped the label on this box, reject the WRONG YOLOE label at this location!
                if true_ko != orig_ko:
                    self._rejected_zones.append((ts + 12.0, orig_ko, tuple(c["box"])))
                    cur_wrong = self._yoloe_anchors.get(orig_ko)
                    if cur_wrong is not None and _iou_tuple((cur_wrong.x1, cur_wrong.y1, cur_wrong.x2, cur_wrong.y2), c["box"]) > 0.35:
                        self._yoloe_anchors.pop(orig_ko, None)

                resolved = dict(c)
                resolved["ko_name"] = true_ko
                resolved["distinct_group"] = true_grp
                resolved["obs_label"] = raw_obs
                confirmed.append(resolved)
                confirmed_names.add(true_ko)
                self._certified_names.add(true_ko)
                self._vp_reject_streaks[true_ko] = 0

                # Immediately publish/correct the live arrow with Gemma-4's true label
                x1, y1, x2, y2 = resolved["box"]
                self._yoloe_anchors[true_ko] = TargetArrowAnchor(
                    anchor_id=f"yoloe:{true_ko}",
                    label=true_ko,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    cx=(x1 + x2) * 0.5,
                    cy=(y1 + y2) * 0.5,
                    status="target",
                    confidence=float(resolved["conf"]),
                    updated_ts=ts,
                    source="yoloe_vp" if true_ko in vp_locked else "yoloe",
                )

        unlock_names: list[str] = []
        if som_candidates:
            seen_rejected_names: set[str] = set()
            for c in som_candidates:
                if int(c["id"]) not in sel_set:
                    ko = str(c["ko_name"])
                    if (ko in confirmed_names) or (len(sel_set) == 0):
                        self._rejected_zones.append((ts + 8.0, ko, tuple(c["box"])))
                        cur_a = self._yoloe_anchors.get(ko)
                        if cur_a is not None and _iou_tuple((cur_a.x1, cur_a.y1, cur_a.x2, cur_a.y2), c["box"]) > 0.35:
                            self._yoloe_anchors.pop(ko, None)
                    if ko not in confirmed_names and (c.get("is_vp") or ko in vp_locked):
                        seen_rejected_names.add(ko)

            for ko in seen_rejected_names:
                streak = self._vp_reject_streaks.get(ko, 0) + 1
                self._vp_reject_streaks[ko] = streak
                if streak >= 2:
                    unlock_names.append(ko)
                    self._vp_reject_streaks[ko] = 0
                    self._certified_names.discard(ko)
                    self._yoloe_anchors.pop(ko, None)

        return confirmed, unlock_names

    def _to_work_gray(self, image_rgb: np.ndarray) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        scale = min(1.0, self.work_max_side / max(1, max(h, w)))
        nw = max(64, int(round(w * scale)))
        nh = max(48, int(round(h * scale)))
        small = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        self._work_w, self._work_h = nw, nh
        return gray

    def _estimate_camera_transform(
        self, prev_gray: np.ndarray, curr_gray: np.ndarray
    ) -> tuple[np.ndarray | None, float, float]:
        if self._prev_pts is None or len(self._prev_pts) < 30:
            self._prev_pts = cv2.goodFeaturesToTrack(
                prev_gray, maxCorners=80, qualityLevel=0.02, minDistance=14, blockSize=7
            )
        if self._prev_pts is None or len(self._prev_pts) < 8:
            return None, 0.0, 0.0

        nxt_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            self._prev_pts,
            None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        if nxt_pts is None or status is None:
            self._prev_pts = None
            return None, 0.0, 0.0

        ok = status.ravel() == 1
        p0 = self._prev_pts[ok].reshape(-1, 2)
        p1 = nxt_pts[ok].reshape(-1, 2)
        if len(p0) < 8:
            self._prev_pts = None
            return None, 0.0, 0.0

        M, inliers = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=200
        )
        if M is None or inliers is None:
            self._prev_pts = None
            return None, 0.0, 0.0

        inlier_mask = inliers.ravel() == 1
        inlier_ratio = float(inlier_mask.sum()) / max(1, len(p0))
        sx = float(np.hypot(M[0, 0], M[1, 0]))
        if inlier_ratio < 0.35 or sx < 0.85 or sx > 1.18:
            self._prev_pts = None
            return None, inlier_ratio, 0.0

        kept = p1[inlier_mask].reshape(-1, 1, 2).astype(np.float32)
        self._prev_pts = kept if len(kept) >= 35 else None

        dx_norm = float(M[0, 2]) / max(1, self._work_w)
        dy_norm = float(M[1, 2]) / max(1, self._work_h)
        cam_shift = float(np.hypot(dx_norm, dy_norm))
        return M, inlier_ratio, cam_shift

    def _to_norm_affine(self, M_px: np.ndarray) -> np.ndarray:
        """Convert pixel-space 2x3 affine matrix on (work_w, work_h) to normalized [0,1]x[0,1] space."""
        w, h = float(self._work_w), float(self._work_h)
        M_norm = np.zeros((2, 3), dtype=np.float64)
        M_norm[0, 0] = M_px[0, 0]
        M_norm[0, 1] = M_px[0, 1] * (h / max(1.0, w))
        M_norm[0, 2] = M_px[0, 2] / max(1.0, w)
        M_norm[1, 0] = M_px[1, 0] * (w / max(1.0, h))
        M_norm[1, 1] = M_px[1, 1]
        M_norm[1, 2] = M_px[1, 2] / max(1.0, h)
        return M_norm

    def _warp_klt_anchors(self, M_norm: np.ndarray, ts: float) -> None:
        if not self._klt_anchors:
            return
        kept: list[TargetArrowAnchor] = []
        for a in self._klt_anchors:
            if (ts - a.updated_ts) > self.anchor_ttl_sec:
                continue
            pts = np.array(
                [[a.x1, a.y1, 1.0], [a.x2, a.y1, 1.0], [a.x2, a.y2, 1.0], [a.x1, a.y2, 1.0]],
                dtype=np.float64,
            )
            warped = pts @ M_norm.T
            xs = warped[:, 0]
            ys = warped[:, 1]
            nx1, nx2 = float(xs.min()), float(xs.max())
            ny1, ny2 = float(ys.min()), float(ys.max())
            ncx, ncy = (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5
            if ncx < -0.05 or ncx > 1.05 or ncy < -0.05 or ncy > 1.05:
                continue
            a.x1 = max(0.0, min(1.0, nx1))
            a.y1 = max(0.0, min(1.0, ny1))
            a.x2 = max(0.0, min(1.0, nx2))
            a.y2 = max(0.0, min(1.0, ny2))
            a.cx = max(0.0, min(1.0, ncx))
            a.cy = max(0.0, min(1.0, ncy))
            kept.append(a)
        self._klt_anchors = kept

    def _compute_local_motion(
        self, prev_gray: np.ndarray, curr_gray: np.ndarray, M: np.ndarray | None
    ) -> float:
        if M is not None:
            warped_prev = cv2.warpAffine(
                prev_gray, M, (self._work_w, self._work_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            mh = max(2, int(self._work_h * 0.06))
            mw = max(2, int(self._work_w * 0.06))
            p_roi = warped_prev[mh:-mh, mw:-mw]
            c_roi = curr_gray[mh:-mh, mw:-mw]
        else:
            p_roi = prev_gray
            c_roi = curr_gray

        diff = cv2.absdiff(cv2.GaussianBlur(p_roi, (5, 5), 0), cv2.GaussianBlur(c_roi, (5, 5), 0))
        return float((diff > 24).mean())

    def process(
        self,
        image_rgb: np.ndarray,
        ts: float,
        frame_jpeg: bytes,
        allow_trigger: bool = True,
        expected_target_count: int = 1,
    ) -> UnifiedFrameResult:
        """Process one frame in ~1.5ms: update KLT transform history, warp drawer anchors, emit VLM triggers."""
        curr_gray = self._to_work_gray(image_rgb)
        dt = max(0.0, min(0.5, ts - self._last_ts)) if self._last_ts > 0 else 0.05
        self._last_ts = ts

        cam_shift = 0.0
        motion_score = 0.0

        if self._prev_gray is not None and self._prev_gray.shape == curr_gray.shape:
            M_px, _, cam_shift = self._estimate_camera_transform(self._prev_gray, curr_gray)
            if M_px is not None:
                M_norm = self._to_norm_affine(M_px)
                self._affine_history.append((ts, M_norm))
                self._warp_klt_anchors(M_norm, ts)
                # Also KLT-bridge any YOLOE-VP anchor that was NOT freshly detected on this exact frame (blur/occlusion)
                for ko, ya in list(self._yoloe_anchors.items()):
                    if (ts - ya.updated_ts) > 0.02:
                        pts = np.array(
                            [[ya.x1, ya.y1, 1.0], [ya.x2, ya.y1, 1.0], [ya.x2, ya.y2, 1.0], [ya.x1, ya.y2, 1.0]],
                            dtype=np.float64,
                        )
                        wpts = pts @ M_norm.T
                        xs, ys = wpts[:, 0], wpts[:, 1]
                        nx1, nx2 = float(xs.min()), float(xs.max())
                        ny1, ny2 = float(ys.min()), float(ys.max())
                        ncx, ncy = (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5
                        if -0.05 <= ncx <= 1.05 and -0.05 <= ncy <= 1.05:
                            ya.x1 = max(0.0, min(1.0, nx1))
                            ya.y1 = max(0.0, min(1.0, ny1))
                            ya.x2 = max(0.0, min(1.0, nx2))
                            ya.y2 = max(0.0, min(1.0, ny2))
                            ya.cx = max(0.0, min(1.0, ncx))
                            ya.cy = max(0.0, min(1.0, ncy))
                        else:
                            self._yoloe_anchors.pop(ko, None)
            elif cam_shift > 0.12:
                self._klt_anchors = [a for a in self._klt_anchors if (ts - a.updated_ts) < 2.0]
            motion_score = self._compute_local_motion(self._prev_gray, curr_gray, M_px)
        else:
            self._prev_pts = None

        self._prev_gray = curr_gray
        self._klt_anchors = [a for a in self._klt_anchors if (ts - a.updated_ts) <= self.anchor_ttl_sec]

        trigger: UnifiedVLMTrigger | None = None
        is_panning_fast = cam_shift > 0.045

        if self._state == "idle":
            if not is_panning_fast and motion_score >= self.motion_active_thresh:
                self._state = "active"
                self._motion_started_ts = ts
                self._active_accum_sec = dt
                self._before_jpeg = self._quiet_before_jpeg or frame_jpeg
                self._peak_jpeg = frame_jpeg
                self._peak_motion_score = motion_score
            elif not is_panning_fast and motion_score <= self.motion_quiet_thresh:
                self._quiet_before_jpeg = frame_jpeg

        elif self._state == "active":
            if motion_score >= self.motion_quiet_thresh:
                self._active_accum_sec += dt
                if motion_score > self._peak_motion_score:
                    self._peak_motion_score = motion_score
                    self._peak_jpeg = frame_jpeg
            else:
                if self._active_accum_sec >= self.min_active_sec:
                    self._state = "settling"
                    self._quiet_started_ts = ts
                else:
                    self._state = "idle"
                    self._active_accum_sec = 0.0

        elif self._state == "settling":
            if motion_score >= self.motion_active_thresh:
                self._state = "active"
                self._active_accum_sec += dt
                if motion_score > self._peak_motion_score:
                    self._peak_motion_score = motion_score
                    self._peak_jpeg = frame_jpeg
            elif (ts - self._quiet_started_ts) >= self.settle_duration_sec:
                self._state = "idle"
                self._active_accum_sec = 0.0
                if allow_trigger and not self.vlm_busy and (ts - self._last_trigger_ts) >= self.action_cooldown_sec:
                    frames_clip: list[bytes] = []
                    if self._before_jpeg is not None:
                        frames_clip.append(self._before_jpeg)
                    if self._peak_jpeg is not None and self._peak_jpeg is not self._before_jpeg:
                        frames_clip.append(self._peak_jpeg)
                    frames_clip.append(frame_jpeg)
                    trigger = UnifiedVLMTrigger(
                        reason="action_settled",
                        frames_jpeg=frames_clip[:3],
                        ts=ts,
                        latest_rgb=image_rgb.copy(),
                        som_candidates=list(self._latest_som_candidates),
                    )
                    self._last_trigger_ts = ts
                    self._last_any_vlm_ts = ts
                self._quiet_before_jpeg = frame_jpeg
                self._before_jpeg = None
                self._peak_jpeg = None
                self._peak_motion_score = 0.0

        # Periodic locate / safety-net completion check when idle & steady
        if trigger is None and allow_trigger and not self.vlm_busy and not is_panning_fast:
            visible_labels = set(self._yoloe_anchors.keys()) | {a.label for a in self._klt_anchors}
            need_more_targets = len(visible_labels) < max(1, expected_target_count)
            loc_interval = self.locate_interval_sec if len(visible_labels) == 0 else max(self.locate_interval_sec, 4.2)
            # Run periodic_check once initial locate has happened so completion checks are never starved by missing targets
            # or prolonged motion/webcam noise keeping self._state == "active"
            last_vlm_or_loc = max(self._last_any_vlm_ts, self._last_locate_ts)
            overdue_check = last_vlm_or_loc > -1e8 and (ts - last_vlm_or_loc) >= max(5.2, self.idle_check_sec * 1.6)
            if (
                (self._state == "idle" or overdue_check)
                and self._last_locate_ts > -1e8
                and (ts - self._last_any_vlm_ts) >= self.idle_check_sec
                and (ts - self._last_trigger_ts) >= self.action_cooldown_sec
            ):
                trigger = UnifiedVLMTrigger(
                    reason="periodic_check",
                    frames_jpeg=[frame_jpeg],
                    ts=ts,
                    latest_rgb=image_rgb.copy(),
                    som_candidates=list(self._latest_som_candidates),
                )
                self._last_trigger_ts = ts
                self._last_any_vlm_ts = ts
            elif need_more_targets and (ts - self._last_locate_ts) >= loc_interval:
                trigger = UnifiedVLMTrigger(
                    reason="locate_target",
                    frames_jpeg=[frame_jpeg],
                    ts=ts,
                    latest_rgb=image_rgb.copy(),
                    som_candidates=list(self._latest_som_candidates),
                )
                self._last_locate_ts = ts

        overlay = self.get_overlay_dict(ts=ts, motion_score=motion_score)
        return UnifiedFrameResult(
            motion_state=self._state,
            motion_score=round(motion_score, 4),
            cam_shift=round(cam_shift, 4),
            trigger=trigger,
            overlay=overlay,
        )

    def get_overlay_dict(self, ts: float, motion_score: float = 0.0) -> dict[str, Any]:
        # Merge live 30 FPS YOLOE-VP arrows with forward-warped KLT/Gemma-4 anchors per label
        # so multi-object tracking never hides a KLT target just because another target is VP-locked!
        active_arrows: list[TargetArrowAnchor] = list(self._yoloe_anchors.values())
        covered_labels = {a.label for a in active_arrows}
        for ka in self._klt_anchors:
            if ka.label not in covered_labels:
                active_arrows.append(ka)
                covered_labels.add(ka.label)

        return {
            "enabled": True,
            "mode": "unified_yoloe_gemma4",
            "motion_state": self._state,
            "motion_score": round(motion_score, 4),
            "vlm_busy": self.vlm_busy,
            "last_vlm_ms": self.last_vlm_latency_ms,
            "next_guide": self.next_guide,
            "status_text": self.status_text,
            "picked_drawers": sorted(self._picked_drawers),
            "arrows": [
                {
                    "id": a.anchor_id,
                    "label": a.label,
                    "x1": round(a.x1, 4),
                    "y1": round(a.y1, 4),
                    "x2": round(a.x2, 4),
                    "y2": round(a.y2, 4),
                    "cx": round(a.cx, 4),
                    "cy": round(a.cy, 4),
                    "status": a.status,
                    "source": a.source,
                    "confidence": round(a.confidence, 3),
                    "age_sec": round(max(0.0, ts - a.updated_ts), 2),
                    "contour": [[round(p[0], 4), round(p[1], 4)] for p in a.contour] if a.contour else [],
                }
                for a in active_arrows
            ],
        }
