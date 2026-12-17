"""Hand-Object Interaction (HOI) estimator, camera-invariant lift verifier, and anti-teleport target tracker."""

from __future__ import annotations

import math
from collections import Counter, deque

from handlog.core.schemas import BBox, HandObservation, SOPGraph, ToolDetection

# MediaPipe grip-relevant landmarks: thumb tip(4), index MCP/tip(5,8), middle MCP/tip(9,12), ring tip(16), pinky tip(20)
_GRIP_LM_INDICES: tuple[int, ...] = (4, 5, 8, 9, 12, 16, 20)


def _bbox_iou(a: BBox, b: BBox, pad: float = 0.02) -> float:
    ax1, ay1, ax2, ay2 = a.x1 - pad, a.y1 - pad, a.x2 + pad, a.y2 + pad
    ix1 = max(ax1, b.x1)
    iy1 = max(ay1, b.y1)
    ix2 = min(ax2, b.x2)
    iy2 = min(ay2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, (ax2 - ax1) * (ay2 - ay1) + b.area - inter)
    return inter / union


def describe_direction(target: BBox, hands: list[HandObservation]) -> str:
    """Return short Korean spatial guidance relative to dominant/nearest hand (e.g., '오른손 앞쪽')."""
    if hands:
        ref_hand = next((h for h in hands if h.handedness.lower() == "right"), hands[0])
        hand_label = "오른손" if ref_hand.handedness.lower() == "right" else "왼손"
        dx = target.cx - ref_hand.bbox.cx
        dy = target.cy - ref_hand.bbox.cy
        if abs(dx) < 0.08 and abs(dy) < 0.08:
            return f"{hand_label} 바로 근처"
        horiz = "오른쪽" if dx > 0.08 else ("왼쪽" if dx < -0.08 else "")
        vert = "앞쪽" if dy < -0.08 else ("가까운 쪽" if dy > 0.08 else "")
        combo = " ".join(p for p in (horiz, vert) if p)
        return f"{hand_label} {combo}".strip()

    horiz = "오른쪽" if target.cx > 0.6 else ("왼쪽" if target.cx < 0.4 else "가운데")
    vert = "앞쪽" if target.cy < 0.4 else ("아래쪽" if target.cy > 0.65 else "")
    return f"작업대 {horiz} {vert}".strip()


def _bbox_edge_gap(a: BBox, b: BBox) -> float:
    """Minimum Euclidean gap between two normalized boxes (0.0 if touching or overlapping)."""
    dx = max(0.0, max(a.x1 - b.x2, b.x1 - a.x2))
    dy = max(0.0, max(a.y1 - b.y2, b.y1 - a.y2))
    return math.hypot(dx, dy)


def _hand_contacts_tool(hand: HandObservation, tool: ToolDetection, edge_gap_threshold: float) -> bool:
    """Tight physical contact check (avoids false positives when hand hovers away or sweeps behind a cup)."""
    tb = tool.bbox
    if len(hand.landmarks) == 21:
        pad = 0.015
        inside = 0
        for idx in _GRIP_LM_INDICES:
            lx, ly = hand.landmarks[idx]
            if (tb.x1 - pad) <= lx <= (tb.x2 + pad) and (tb.y1 - pad) <= ly <= (tb.y2 + pad):
                inside += 1
        if inside >= 2:
            return True
        return _bbox_iou(hand.bbox, tb, pad=0.01) >= 0.12

    iou = _bbox_iou(hand.bbox, tb, pad=0.02)
    edge_gap = _bbox_edge_gap(hand.bbox, tb)
    return iou >= 0.05 or edge_gap <= min(edge_gap_threshold, 0.03)


class HOIAnalyzer:
    """Fuses anti-teleport foreground tracking, camera-compensated dual-edge lift, and hand-object grip."""

    def __init__(
        self,
        proximity_threshold: float = 0.18,
        edge_gap_threshold: float = 0.045,
        smooth_window_frames: int = 5,
        lift_threshold: float = 0.085,
    ) -> None:
        self.proximity_threshold = proximity_threshold
        self.edge_gap_threshold = edge_gap_threshold
        self.smooth_window_frames = max(1, smooth_window_frames)
        self.lift_threshold = lift_threshold

        self._held_history: deque[set[str]] = deque(maxlen=self.smooth_window_frames)
        self._lifted_history: deque[set[str]] = deque(maxlen=self.smooth_window_frames)
        self._hand_map_history: deque[dict[str, str]] = deque(maxlen=self.smooth_window_frames)
        self._zone_history: deque[str | None] = deque(maxlen=self.smooth_window_frames)

        # Anti-teleport foreground object tracks (prevents jumping to background cups/wallets/screen mirrors)
        self._tool_tracks: dict[str, dict[str, object]] = {}
        self._last_raw_tools: list[ToolDetection] = []
        self._manual_pins: dict[str, tuple[float, float]] = {}
        self.workspace_roi: BBox | None = None

        # Per-tool resting desk baseline (both absolute & anchor-relative for head-mounted camera motion)
        self._frame_count: int = 0
        self._rest_y1: dict[str, float] = {}
        self._rest_y2: dict[str, float] = {}
        self._rest_cy: dict[str, float] = {}
        self._rest_cx: dict[str, float] = {}
        self._rest_area: dict[str, float] = {}
        self._rest_rel_y1: dict[str, float] = {}
        self._rest_rel_y2: dict[str, float] = {}
        self._rest_rel_area: dict[str, float] = {}
        self._rest_samples: dict[str, int] = {}
        self._prev_pos: dict[str, tuple[float, float, float, float]] = {}
        self._still_frames: dict[str, int] = {}
        self._active_lifted: set[str] = set()
        self._active_lifted_hand: dict[str, str] = {}

        # Exposed latest rich HOI metadata for pipeline / tracker
        self.last_held_by_hand: dict[str, str] = {}
        self.last_lifted_tools: list[str] = []

    def set_workspace_roi(self, roi: BBox | None) -> None:
        """Restrict bench tool detection to a user-defined work mat ROI (ignores cluttered bench background)."""
        self.workspace_roi = roi
        self._tool_tracks.clear()

    def reset_target_locks(self) -> None:
        """Clear locked object tracks and baselines so targets re-lock cleanly onto current desk layout."""
        self._tool_tracks.clear()
        self._manual_pins.clear()
        self._rest_y1.clear()
        self._rest_y2.clear()
        self._rest_cy.clear()
        self._rest_cx.clear()
        self._rest_area.clear()
        self._rest_rel_y1.clear()
        self._rest_rel_y2.clear()
        self._rest_rel_area.clear()
        self._rest_samples.clear()
        self._prev_pos.clear()
        self._still_frames.clear()
        self._active_lifted.clear()
        self._active_lifted_hand.clear()
        self._frame_count = 0

    def lock_target_at_point(self, nx: float, ny: float, ts: float) -> str | None:
        """Pin the detected object containing/nearest to normalized click (nx, ny) as the locked target."""
        best: ToolDetection | None = None
        best_dist = 0.20
        for det in self._last_raw_tools:
            b = det.bbox
            inside = b.x1 <= nx <= b.x2 and b.y1 <= ny <= b.y2
            d = math.hypot(b.cx - nx, b.cy - ny)
            eff = d * 0.25 if inside else d
            if eff < best_dist:
                best_dist = eff
                best = det
        if best is None:
            return None

        name = best.ko_name
        self._manual_pins[name] = (best.bbox.cx, best.bbox.cy)
        self._tool_tracks[name] = {"det": best, "last_ts": ts, "streak": 4, "missed": 0}
        # Re-seed resting baseline at the user-selected foreground object
        self._rest_y1[name] = best.bbox.y1
        self._rest_y2[name] = best.bbox.y2
        self._rest_cy[name] = best.bbox.cy
        self._rest_cx[name] = best.bbox.cx
        self._rest_area[name] = best.bbox.area
        self._rest_samples[name] = 6
        self._rest_rel_y1.pop(name, None)
        self._rest_rel_y2.pop(name, None)
        self._rest_rel_area.pop(name, None)
        self._active_lifted.discard(name)
        self._active_lifted_hand.pop(name, None)
        return name

    def _find_anchor_name(self, sop: SOPGraph | None) -> str | None:
        if sop is None:
            return None
        for step in sop.steps:
            if step.placement_anchor:
                return step.placement_anchor
        for step in sop.steps:
            for t in step.target_tools:
                if t.distinct_group in {"anchor_obj", "equipment"}:
                    return t.ko_name
        return None

    def stabilize_tools(
        self,
        tools: list[ToolDetection],
        hands: list[HandObservation],
        ts: float,
        sop: SOPGraph | None = None,
    ) -> list[ToolDetection]:
        """Lock onto foreground workspace instances, prevent teleporting to background distractors, and smooth dips."""
        self._last_raw_tools = list(tools)

        # Group valid detections by ko_name (filter tiny laptop-screen mirror boxes < 0.004 & outside bench ROI)
        grouped: dict[str, list[ToolDetection]] = {}
        for t in tools:
            if t.bbox.area < 0.004:
                continue
            if self.workspace_roi is not None:
                r = self.workspace_roi
                if not (r.x1 <= t.bbox.cx <= r.x2 and r.y1 <= t.bbox.cy <= r.y2):
                    continue
            grouped.setdefault(t.ko_name, []).append(t)

        # Estimate global camera pan/tilt shift (cam_dx, cam_dy) from stationary anchor if present
        anchor_name = self._find_anchor_name(sop)
        cam_dx, cam_dy = 0.0, 0.0
        anchor_y2_ref: float | None = None
        if anchor_name and anchor_name in grouped:
            tr_a = self._tool_tracks.get(anchor_name)
            if tr_a is not None:
                prev_a = tr_a["det"]
                assert isinstance(prev_a, ToolDetection)
                cand_a = min(
                    grouped[anchor_name],
                    key=lambda c: math.hypot(c.bbox.cx - prev_a.bbox.cx, c.bbox.cy - prev_a.bbox.cy)
                    - 0.15 * c.confidence,
                )
                d_a = math.hypot(cand_a.bbox.cx - prev_a.bbox.cx, cand_a.bbox.cy - prev_a.bbox.cy)
                if d_a <= 0.35:
                    cam_dx = cand_a.bbox.cx - prev_a.bbox.cx
                    cam_dy = cand_a.bbox.cy - prev_a.bbox.cy
                anchor_y2_ref = cand_a.bbox.y2
            else:
                best_a = max(grouped[anchor_name], key=lambda c: c.confidence * (0.4 + c.bbox.y2))
                anchor_y2_ref = best_a.bbox.y2

        out: list[ToolDetection] = []
        seen_names: set[str] = set()

        for name, cands in grouped.items():
            tr = self._tool_tracks.get(name)
            chosen: ToolDetection | None = None

            if tr is not None:
                # Anti-teleportation matching: match ONLY detections near the camera-compensated track position
                prev_det = tr["det"]
                assert isinstance(prev_det, ToolDetection)
                exp_cx = prev_det.bbox.cx + (0.0 if name == anchor_name else cam_dx)
                exp_cy = prev_det.bbox.cy + (0.0 if name == anchor_name else cam_dy)
                max_jump = 0.34 if name in self._active_lifted else 0.27
                near = [
                    (math.hypot(c.bbox.cx - exp_cx, c.bbox.cy - exp_cy), c)
                    for c in cands
                    if math.hypot(c.bbox.cx - exp_cx, c.bbox.cy - exp_cy) <= max_jump
                ]
                if near:
                    # Prefer closest match with high confidence (prevents snapping to background cup/wallet!)
                    near.sort(key=lambda pair: pair[0] - 0.12 * pair[1].confidence)
                    chosen = near[0][1]
            else:
                # Initial target selection: strongly prefer large foreground desk objects over background clutter
                def _fg_score(c: ToolDetection) -> float:
                    # Favor lower desk foreground (higher y2) & larger physical area; penalize far-back distractors
                    area_factor = min(1.35, math.sqrt(max(0.001, c.bbox.area) / 0.025))
                    fg_factor = 0.20 + 1.15 * c.bbox.y2
                    score = c.confidence * fg_factor * area_factor
                    if anchor_y2_ref is not None and name != anchor_name and c.bbox.y2 < (anchor_y2_ref - 0.36):
                        score *= 0.25  # Heavily penalize background objects way behind the desk anchor
                    if c.bbox.y2 < 0.45:
                        score *= 0.40  # Penalize top-of-frame background / laptop screen mirror
                    return score

                best_c = max(cands, key=_fg_score)
                # Don't initially lock onto a tiny far-background distractor (e.g., background cup at y2<0.45)
                if best_c.bbox.y2 >= 0.42 or best_c.confidence >= 0.70:
                    chosen = best_c

            if chosen is None:
                continue

            seen_names.add(name)
            if tr is not None:
                prev_det = tr["det"]
                assert isinstance(prev_det, ToolDetection)
                gap = ts - float(tr["last_ts"])  # type: ignore[arg-type]
                move = math.hypot(chosen.bbox.cx - prev_det.bbox.cx, chosen.bbox.cy - prev_det.bbox.cy)
                if 0.0 <= gap <= 0.5 and move < 0.055:
                    a = 0.72
                    sb = BBox(
                        x1=round(prev_det.bbox.x1 * (1 - a) + chosen.bbox.x1 * a, 4),
                        y1=round(prev_det.bbox.y1 * (1 - a) + chosen.bbox.y1 * a, 4),
                        x2=round(prev_det.bbox.x2 * (1 - a) + chosen.bbox.x2 * a, 4),
                        y2=round(prev_det.bbox.y2 * (1 - a) + chosen.bbox.y2 * a, 4),
                    )
                    chosen = chosen.model_copy(update={"bbox": sb})
                streak = int(tr["streak"]) + 1  # type: ignore[arg-type]
            else:
                streak = 1

            self._tool_tracks[name] = {"det": chosen, "last_ts": ts, "streak": streak, "missed": 0}
            out.append(chosen)

        # Bridge brief YOLOE dips & hand occlusions WITHOUT teleporting to background distractors
        expired: list[str] = []
        for name, tr in list(self._tool_tracks.items()):
            if name in seen_names:
                continue
            age = ts - float(tr["last_ts"])  # type: ignore[arg-type]
            streak = int(tr["streak"])  # type: ignore[arg-type]
            prev_det = tr["det"]
            assert isinstance(prev_det, ToolDetection)
            hand_over = any(_bbox_iou(h.bbox, prev_det.bbox, pad=0.04) > 0.04 for h in hands)
            # Keep foreground track locked longer while a hand hovers over it so background cup cannot hijack it!
            max_hold = 1.4 if hand_over else 1.0
            if streak >= 2 and 0.0 <= age <= max_hold:
                missed = int(tr["missed"]) + 1  # type: ignore[arg-type]
                tr["missed"] = missed
                # Shift cached box gently by camera motion so track stays aligned with desk during head movement
                if name != anchor_name and (abs(cam_dx) > 1e-4 or abs(cam_dy) > 1e-4):
                    b = prev_det.bbox
                    shifted = BBox(
                        x1=max(0.0, min(1.0, round(b.x1 + cam_dx, 4))),
                        y1=max(0.0, min(1.0, round(b.y1 + cam_dy, 4))),
                        x2=max(0.0, min(1.0, round(b.x2 + cam_dx, 4))),
                        y2=max(0.0, min(1.0, round(b.y2 + cam_dy, 4))),
                    )
                    if shifted.area >= 0.004:
                        prev_det = prev_det.model_copy(update={"bbox": shifted})
                        tr["det"] = prev_det
                decayed = prev_det.model_copy(
                    update={"confidence": round(max(0.12, prev_det.confidence * (0.95 ** missed)), 4)}
                )
                out.append(decayed)
            elif age > 2.2 or streak < 2:
                expired.append(name)

        for name in expired:
            tr_old = self._tool_tracks.pop(name, None)
            self._active_lifted.discard(name)
            self._active_lifted_hand.pop(name, None)
            # Only wipe resting baseline if the expired track was a tiny/brief distractor;
            # keep established desk baselines across brief occlusions while picking up real objects.
            old_det = tr_old["det"] if (tr_old and isinstance(tr_old.get("det"), ToolDetection)) else None
            if old_det is None or old_det.bbox.area < 0.015 or self._rest_samples.get(name, 0) < 5:
                self._rest_y1.pop(name, None)
                self._rest_y2.pop(name, None)
                self._rest_cy.pop(name, None)
                self._rest_cx.pop(name, None)
                self._rest_area.pop(name, None)
                self._rest_rel_y1.pop(name, None)
                self._rest_rel_y2.pop(name, None)
                self._rest_rel_area.pop(name, None)
                self._rest_samples.pop(name, None)
                self._still_frames.pop(name, None)
        return out

    def analyze(
        self,
        hands: list[HandObservation],
        tools: list[ToolDetection],
        sop: SOPGraph,
    ) -> tuple[list[str], str | None]:
        self._frame_count += 1

        # Deduplicate duplicate detections of the same tool per frame (if stabilize_tools was not called directly)
        best_tools: dict[str, ToolDetection] = {}
        for tool in tools:
            if tool.bbox.area < 0.0015:
                continue
            prev = best_tools.get(tool.ko_name)
            if prev is None or tool.confidence > prev.confidence:
                best_tools[tool.ko_name] = tool

        lift_required_tools: set[str] = set()
        for step in sop.steps:
            if step.require_lift:
                for t in step.target_tools:
                    lift_required_tools.add(t.ko_name)

        # Stationary desk anchor (e.g., mouse) cancels head-mounted phone camera tilt completely!
        anchor_name = self._find_anchor_name(sop)
        anchor_det = best_tools.get(anchor_name) if anchor_name else None

        frame_held: set[str] = set()
        frame_lifted: set[str] = set()
        frame_hand_map: dict[str, str] = {}

        for name, tool in best_tools.items():
            if tool.distinct_group == "equipment":
                continue

            contacting: list[tuple[float, HandObservation]] = []
            nearest_hand: HandObservation | None = None
            nearest_dist = 999.0
            for hand in hands:
                d = math.hypot(hand.bbox.cx - tool.bbox.cx, hand.bbox.cy - tool.bbox.cy)
                if d < nearest_dist:
                    nearest_dist = d
                    nearest_hand = hand
                if _hand_contacts_tool(hand, tool, self.edge_gap_threshold):
                    contacting.append((d, hand))
            contacting.sort(key=lambda x: x[0])

            y1, y2, cy, cx, area = tool.bbox.y1, tool.bbox.y2, tool.bbox.cy, tool.bbox.cx, tool.bbox.area
            use_anchor = anchor_det is not None and name != anchor_name
            rel_y1 = (y1 - anchor_det.bbox.y1) if use_anchor else y1
            rel_y2 = (y2 - anchor_det.bbox.y2) if use_anchor else y2
            rel_area = (area / max(0.004, anchor_det.bbox.area)) if use_anchor else area

            prev_p = self._prev_pos.get(name)
            is_still = (
                prev_p is not None
                and abs(cx - prev_p[0]) < 0.025
                and abs(rel_y1 - prev_p[1]) < 0.025
                and abs(rel_y2 - prev_p[2]) < 0.025
            )
            self._prev_pos[name] = (cx, rel_y1, rel_y2, area)

            samples = self._rest_samples.get(name, 0)
            hand_close = bool(contacting) or nearest_dist <= 0.22
            if not hand_close and is_still:
                self._still_frames[name] = self._still_frames.get(name, 0) + 1
            else:
                self._still_frames[name] = 0

            # Maintain resting desk baseline (both absolute & anchor-relative!)
            if name not in self._active_lifted and not contacting:
                if samples == 0:
                    self._rest_y1[name] = y1
                    self._rest_y2[name] = y2
                    self._rest_cy[name] = cy
                    self._rest_cx[name] = cx
                    self._rest_area[name] = area
                    if use_anchor:
                        self._rest_rel_y1[name] = rel_y1
                        self._rest_rel_y2[name] = rel_y2
                        self._rest_rel_area[name] = rel_area
                    self._rest_samples[name] = 1
                elif self._still_frames.get(name, 0) >= 6 and (
                    self._frame_count <= 40 or y2 >= self._rest_y2[name] - 0.14
                ):
                    self._rest_y1[name] = y1
                    self._rest_y2[name] = y2
                    self._rest_cy[name] = cy
                    self._rest_cx[name] = cx
                    self._rest_area[name] = area
                    if use_anchor:
                        self._rest_rel_y1[name] = rel_y1
                        self._rest_rel_y2[name] = rel_y2
                        self._rest_rel_area[name] = rel_area
                    self._rest_samples[name] = max(samples + 1, 6)
                elif y2 >= self._rest_y2[name] - 0.055 or (use_anchor and name in self._rest_rel_y1 and abs(rel_y1 - self._rest_rel_y1[name]) < 0.05):
                    alpha = 0.25 if samples < 10 else 0.08
                    self._rest_y1[name] = self._rest_y1[name] * (1.0 - alpha) + y1 * alpha
                    self._rest_y2[name] = self._rest_y2[name] * (1.0 - alpha) + y2 * alpha
                    self._rest_cy[name] = self._rest_cy[name] * (1.0 - alpha) + cy * alpha
                    self._rest_cx[name] = self._rest_cx[name] * (1.0 - alpha) + cx * alpha
                    self._rest_area[name] = self._rest_area[name] * (1.0 - alpha) + area * alpha
                    if use_anchor:
                        if name in self._rest_rel_y1:
                            self._rest_rel_y1[name] = self._rest_rel_y1[name] * (1.0 - alpha) + rel_y1 * alpha
                            self._rest_rel_y2[name] = self._rest_rel_y2[name] * (1.0 - alpha) + rel_y2 * alpha
                            self._rest_rel_area[name] = self._rest_rel_area.get(name, rel_area) * (1.0 - alpha) + rel_area * alpha
                        else:
                            self._rest_rel_y1[name] = rel_y1
                            self._rest_rel_y2[name] = rel_y2
                            self._rest_rel_area[name] = rel_area
                    self._rest_samples[name] = samples + 1
            elif samples >= 1 and y2 > self._rest_y2[name] and not use_anchor:
                self._rest_y2[name] = y2

            # Compute camera-motion-compensated DUAL-EDGE lift + anchor-relative PERSPECTIVE SCALE growth
            has_baseline = self._rest_samples.get(name, 0) >= 3
            if has_baseline and use_anchor and name in self._rest_rel_y1 and name in self._rest_rel_y2:
                lift_y1 = self._rest_rel_y1[name] - rel_y1
                lift_y2 = self._rest_rel_y2[name] - rel_y2
            elif has_baseline:
                lift_y1 = self._rest_y1[name] - y1
                lift_y2 = self._rest_y2[name] - y2
            else:
                lift_y1 = 0.0
                lift_y2 = 0.0

            rest_area = max(1e-4, self._rest_area.get(name, area))
            area_ratio = area / rest_area
            if use_anchor and name in self._rest_rel_area and self._rest_rel_area[name] > 1e-4:
                scale_growth = rel_area / self._rest_rel_area[name]
            else:
                scale_growth = area_ratio
            horiz_disp = abs(cx - self._rest_cx[name]) if has_baseline else 0.0

            # Dual-edge lift rejects BOTH head tilt (via anchor_det) AND bottom-occlusion hand hovering (y1 fixed, area shrinks).
            # Perspective scale growth ALSO catches 1st-person lifting straight toward the camera (box grows 1.3x-4x even if y2 stays low!).
            both_edges_lifted = lift_y1 >= 0.065 and lift_y2 >= self.lift_threshold and area_ratio >= 0.65
            brought_closer_lift = scale_growth >= 1.28 and (lift_y1 >= 0.02 or area >= 0.055) and hand_close
            # Even without resting baseline, a huge phone/cup held right up in front of 1st-person cam (>3.5x mouse area!) is clearly lifted!
            closeup_vs_anchor = use_anchor and rel_area >= 3.8 and area >= 0.065
            above_enter = (has_baseline and (both_edges_lifted or brought_closer_lift)) or (closeup_vs_anchor and hand_close)

            strong_occluded_lift = (
                self._frame_count > 30
                and (
                    (
                        self._rest_samples.get(name, 0) >= 10
                        and self._rest_y2[name] < 0.985
                        and lift_y1 >= 0.10
                        and lift_y2 >= 0.12
                        and area_ratio >= 0.70
                    )
                    or (has_baseline and scale_growth >= 1.65 and area >= 0.065)
                    or (closeup_vs_anchor and area >= 0.085)
                )
            )
            keep_thresh = max(0.065, self.lift_threshold * 0.76)
            above_keep = (
                (has_baseline and lift_y1 >= 0.05 and lift_y2 >= keep_thresh)
                or (has_baseline and scale_growth >= 1.22 and area >= 0.045)
                or (closeup_vs_anchor)
            )
            placed_back_on_desk = (
                not hand_close
                and not closeup_vs_anchor
                and (not has_baseline or scale_growth < 1.30)
                and self._still_frames.get(name, 0) >= 4
                and (
                    (use_anchor and anchor_det is not None and y2 >= anchor_det.bbox.y2 - 0.12)
                    or (use_anchor and name in self._rest_rel_y1 and lift_y1 < 0.10 and lift_y2 < 0.11)
                    or (not use_anchor and y2 >= min(0.78, self._rest_y2.get(name, 0.90) - 0.13))
                )
            )

            def _infer_occluded_hand() -> str | None:
                if len(hands) == 1 and nearest_dist > 0.35:
                    other = hands[0].handedness.strip().lower()
                    return "Right" if other == "left" else "Left"
                return None

            if name in self._active_lifted:
                if above_keep and not placed_back_on_desk:
                    if contacting:
                        self._active_lifted_hand[name] = contacting[0][1].handedness
                    elif nearest_hand is not None and nearest_dist <= 0.28:
                        self._active_lifted_hand[name] = nearest_hand.handedness
                    elif name not in self._active_lifted_hand:
                        inferred = _infer_occluded_hand()
                        if inferred:
                            self._active_lifted_hand[name] = inferred
                else:
                    self._active_lifted.discard(name)
                    self._active_lifted_hand.pop(name, None)
                    if placed_back_on_desk:
                        self._rest_y1[name] = y1
                        self._rest_y2[name] = y2
                        self._rest_cy[name] = cy
                        self._rest_cx[name] = cx
                        self._rest_area[name] = area
                        if use_anchor:
                            self._rest_rel_y1[name] = rel_y1
                            self._rest_rel_y2[name] = rel_y2
            elif (above_enter and hand_close) or strong_occluded_lift:
                self._active_lifted.add(name)
                if contacting:
                    self._active_lifted_hand[name] = contacting[0][1].handedness
                elif nearest_hand is not None and nearest_dist <= 0.28:
                    self._active_lifted_hand[name] = nearest_hand.handedness
                else:
                    inferred = _infer_occluded_hand()
                    if inferred:
                        self._active_lifted_hand[name] = inferred

            is_lifted = name in self._active_lifted
            is_moved = has_baseline and (is_lifted or horiz_disp >= 0.075)

            if is_lifted:
                frame_lifted.add(name)
                frame_held.add(name)
                if name in self._active_lifted_hand:
                    frame_hand_map[name] = self._active_lifted_hand[name]
                continue

            if contacting:
                if has_baseline and (name in lift_required_tools) and not is_moved:
                    continue
                frame_held.add(name)
                frame_hand_map[name] = contacting[0][1].handedness

        self._held_history.append(frame_held)
        self._lifted_history.append(frame_lifted)
        self._hand_map_history.append(frame_hand_map)

        min_votes = 1 if len(self._held_history) <= 2 else max(2, int(math.ceil(len(self._held_history) * 0.40)))

        held_counts: Counter[str] = Counter()
        for s in self._held_history:
            for t in s:
                held_counts[t] += 1
        smoothed_held = sorted([t for t, c in held_counts.items() if c >= min_votes])

        lifted_counts: Counter[str] = Counter()
        for s in self._lifted_history:
            for t in s:
                lifted_counts[t] += 1
        smoothed_lifted = sorted([t for t, c in lifted_counts.items() if c >= min_votes])

        smoothed_hand_map: dict[str, str] = {}
        for t in smoothed_held:
            side_votes = Counter(m[t] for m in self._hand_map_history if t in m)
            if side_votes:
                smoothed_hand_map[t] = side_votes.most_common(1)[0][0]
            elif t in self._active_lifted_hand:
                smoothed_hand_map[t] = self._active_lifted_hand[t]

        self.last_held_by_hand = smoothed_hand_map
        self.last_lifted_tools = smoothed_lifted

        frame_zone: str | None = None
        if hands:
            ref = hands[0].bbox
            for zone_name, roi in sop.zone_rois.items():
                if roi.x1 <= ref.cx <= roi.x2 and roi.y1 <= ref.cy <= roi.y2:
                    frame_zone = zone_name
                    break

            if frame_zone is None:
                equip_to_zone: dict[str, str] = {}
                for step in sop.steps:
                    for tspec in step.target_tools:
                        if tspec.distinct_group == "equipment":
                            equip_to_zone[tspec.ko_name] = step.work_zone
                best_dist = 0.35
                for tool in best_tools.values():
                    if tool.ko_name in equip_to_zone:
                        d = math.hypot(ref.cx - tool.bbox.cx, ref.cy - tool.bbox.cy)
                        if d < best_dist:
                            best_dist = d
                            frame_zone = equip_to_zone[tool.ko_name]

        self._zone_history.append(frame_zone)
        non_null_zones = [z for z in self._zone_history if z is not None]
        smoothed_zone = Counter(non_null_zones).most_common(1)[0][0] if non_null_zones else None
        return smoothed_held, smoothed_zone
