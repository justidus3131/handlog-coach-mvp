"""Text-first Korean OCR + edge-snapped compartment + fast 320px KLT + VLM action-clip drawer tracker."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

from handlog.perception.drawer_label_ocr import DrawerLabelOCR, OCRSlotHit


def _point_in_quad(px: float, py: float, quad: list[tuple[float, float]], margin: float = 0.018) -> bool:
    """Return True if normalized point (px, py) lies inside (or within margin of) convex 4-pt quad."""
    if len(quad) != 4:
        return False
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    if px < min(xs) - margin or px > max(xs) + margin or py < min(ys) - margin or py > max(ys) + margin:
        return False
    cx = sum(xs) * 0.25
    cy = sum(ys) * 0.25
    exp_quad: list[tuple[float, float]] = []
    for x, y in quad:
        dx, dy = x - cx, y - cy
        d = max(1e-6, math.hypot(dx, dy))
        exp_quad.append((x + dx / d * margin, y + dy / d * margin))

    signs: list[float] = []
    for i in range(4):
        x1, y1 = exp_quad[i]
        x2, y2 = exp_quad[(i + 1) % 4]
        cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        signs.append(cross)
    return all(s >= -1e-6 for s in signs) or all(s <= 1e-6 for s in signs)


def _quad_is_valid(
    quad: np.ndarray,
    H_norm: np.ndarray | None = None,
    ref_bounds: np.ndarray | None = None,
) -> bool:
    """Verify projected cabinet quad is convex, orientation-preserving, and valid even for close-up POV."""
    if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
        return False
    if np.min(quad) < -4.0 or np.max(quad) > 5.0:
        return False
    if H_norm is not None and ref_bounds is not None:
        ws = H_norm[2, 0] * ref_bounds[:, 0] + H_norm[2, 1] * ref_bounds[:, 1] + H_norm[2, 2]
        if np.any(ws <= 0.08):
            return False
    x = quad[:, 0]
    y = quad[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area < 0.03 or area > 14.0:
        return False
    crosses = []
    for i in range(4):
        v1 = quad[(i + 1) % 4] - quad[i]
        v2 = quad[(i + 2) % 4] - quad[(i + 1) % 4]
        crosses.append(float(v1[0] * v2[1] - v1[1] * v2[0]))
    return all(c > 0 for c in crosses)


def _warp_quad_norm(quad: list[tuple[float, float]], H_delta: np.ndarray) -> list[tuple[float, float]] | None:
    """Apply a normalized 3x3 homography/affine delta to a 4-point quad and verify numerical sanity."""
    try:
        import cv2

        pts = np.float32(quad).reshape(4, 1, 2)
        out = cv2.perspectiveTransform(pts, H_delta).reshape(4, 2)
        if not np.all(np.isfinite(out)):
            return None
        if np.min(out) < -1.5 or np.max(out) > 2.5:
            return None
        return [(round(float(px), 4), round(float(py), 4)) for px, py in out]
    except Exception:
        return None


def _quad_center(quad: list[tuple[float, float]]) -> tuple[float, float]:
    return (sum(p[0] for p in quad) * 0.25, sum(p[1] for p in quad) * 0.25)


def _quad_in_view(quad: list[tuple[float, float]], margin: float = 0.20) -> bool:
    cx, cy = _quad_center(quad)
    return (-margin <= cx <= 1.0 + margin) and (-margin <= cy <= 1.0 + margin)


def _blend_quads(
    old_q: list[tuple[float, float]],
    new_q: list[tuple[float, float]],
    alpha: float = 0.80,
) -> list[tuple[float, float]]:
    if len(old_q) != 4 or len(new_q) != 4:
        return new_q
    dist = sum(math.hypot(n[0] - o[0], n[1] - o[1]) for o, n in zip(old_q, new_q)) * 0.25
    if dist > 0.10:
        return new_q
    return [
        (round(o[0] * (1.0 - alpha) + n[0] * alpha, 4), round(o[1] * (1.0 - alpha) + n[1] * alpha, 4))
        for o, n in zip(old_q, new_q)
    ]


CONFUSABLE_SLOT_VLM_OPTIONS: dict[str, dict[str, Any]] = {
    "arduino_uno": {
        "target": "아두이노 우노",
        "options": [
            "아두이노 우노",
            "아두이노 나노",
            "아두이노 메가",
            "기타 아두이노",
            "아두이노 미니",
            "아두이노 쉴드",
            "unclear",
        ],
        # (drow_to_target, dcol_to_target) from detected sibling to real arduino_uno (row 0, col 0)
        "sibling_offsets": {
            "아두이노 나노": (-1, 0),
            "아두이노 메가": (-2, 0),
            "기타 아두이노": (0, -1),
            "아두이노 쉴드": (0, -2),
            "아두이노 미니": (-1, -2),
        },
    },
    "led_green": {
        "target": "LED 녹",
        "options": ["LED 녹", "LED 적", "LED 황", "LED RGB", "UV LED", "unclear"],
        # (drow_to_target, dcol_to_target) from detected sibling to real led_green (row 8, col 4)
        "sibling_offsets": {
            "LED 적": (0, 1),
            "LED 황": (0, -1),
            "LED RGB": (-1, 0),
            "UV LED": (-1, -1),
        },
    },
}


def _encode_label_strip_jpeg(
    image_rgb: np.ndarray,
    quad: list[tuple[float, float]],
    text_quad: list[tuple[float, float]] | None = None,
) -> bytes | None:
    """Crop tightly around a drawer's top label strip (~280px wide) for ~90ms VLM text cross-check."""
    try:
        import cv2

        h, w = image_rgb.shape[:2]
        if h < 16 or w < 16 or len(quad) != 4:
            return None
        if text_quad and len(text_quad) == 4:
            xs = [p[0] for p in text_quad]
            ys = [p[1] for p in text_quad]
            tw = max(0.04, max(xs) - min(xs))
            th = max(0.02, max(ys) - min(ys))
            px1 = max(0, int((min(xs) - tw * 0.25) * w))
            px2 = min(w, int((max(xs) + tw * 0.25) * w))
            py1 = max(0, int((min(ys) - th * 0.65) * h))
            py2 = min(h, int((max(ys) + th * 0.65) * h))
        else:
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            qh = max(0.06, max(ys) - min(ys))
            px1 = max(0, int(min(xs) * w))
            px2 = min(w, int(max(xs) * w))
            py1 = max(0, int(min(ys) * h))
            py2 = min(h, int((min(ys) + qh * 0.34) * h))
        if (px2 - px1) < 20 or (py2 - py1) < 12:
            return None
        crop = image_rgb[py1:py2, px1:px2]
        ch, cw = crop.shape[:2]
        target_w = 280
        if cw < target_w:
            crop = cv2.resize(
                crop, (target_w, max(40, int(round(ch * target_w / max(1, cw))))), interpolation=cv2.INTER_CUBIC
            )
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def _encode_slot_crop_jpeg(
    image_rgb: np.ndarray,
    quad: list[tuple[float, float]],
    max_dim: int = 384,
    quality: int = 76,
) -> bytes | None:
    """Crop generously around a drawer compartment + hand workspace below it for Tier 2 VLM inspection."""
    try:
        import cv2

        h, w = image_rgb.shape[:2]
        if h < 16 or w < 16 or len(quad) != 4:
            return None
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        qw = max(0.10, x2 - x1)
        qh = max(0.08, y2 - y1)
        # Generous padding so pulled-out drawer tray AND hand reaching below/holding a part are clearly visible
        px1 = max(0, int((x1 - qw * 0.65) * w))
        px2 = min(w, int((x2 + qw * 0.65) * w))
        py1 = max(0, int((y1 - qh * 0.50) * h))
        py2 = min(h, int((y2 + qh * 1.40) * h))
        if (px2 - px1) < 32 or (py2 - py1) < 32:
            crop = image_rgb
        else:
            crop = image_rgb[py1:py2, px1:px2]
        ch, cw = crop.shape[:2]
        sc = min(1.0, float(max_dim) / float(max(ch, cw)))
        if sc < 1.0:
            crop = cv2.resize(crop, (max(32, int(cw * sc)), max(32, int(ch * sc))), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None
    except Exception:
        return None


class MarkerlessDrawerTracker:
    """Fast text-first Korean OCR + 0.6ms KLT optical flow + multi-frame VLM action verification tracker."""

    CABINET_REF_BOUNDS = np.float32([[0.185, 0.055], [0.870, 0.055], [0.870, 0.995], [0.185, 0.995]])

    def __init__(
        self,
        ref_image_path: str | Path,
        drawer_slots: dict[str, dict[str, Any]],
        ref_size: tuple[int, int] = (800, 600),
        min_inliers: int = 15,
        hold_sec: float = 1.1,
        dwell_pick_sec: float = 0.55,
        enable_ocr: bool = True,
        sync_ocr: bool = False,
        ocr_interval_sec: float = 0.04,
        ocr_ttl_sec: float = 2.4,
        require_vlm_confirm: bool = False,
    ) -> None:
        self.ref_image_path = Path(ref_image_path)
        self.drawer_slots = drawer_slots
        self.ref_w, self.ref_h = ref_size
        self.min_inliers = min_inliers
        self.hold_sec = hold_sec
        self.dwell_pick_sec = dwell_pick_sec
        self.sync_ocr = sync_ocr
        self.ocr_interval_sec = ocr_interval_sec
        self.ocr_ttl_sec = ocr_ttl_sec
        self.require_vlm_confirm = require_vlm_confirm

        # Offline Korean OCR label reader + divider outline snapper
        self._ocr: DrawerLabelOCR | None = DrawerLabelOCR(drawer_slots) if enable_ocr else None
        self._ocr_lock = threading.Lock()
        self._ocr_running = False
        self._last_ocr_dispatch_ts: float = -1e9
        self._last_ocr_any_text_ts: float = -1e9
        self._ocr_pending_H: np.ndarray = np.eye(3, dtype=np.float64)
        self._ocr_completed_payload: tuple[dict[str, OCRSlotHit], list[str], float] | None = None
        self._ocr_tracked: dict[str, dict[str, Any]] = {}
        self._last_ocr_texts: list[str] = []
        self._verifying_labels: set[str] = set()
        self._last_vlm_label_ts: dict[str, float] = {}
        self._rejected_label_centers: dict[str, tuple[float, float, float]] = {}

        # SIFT whole-cabinet fallback state (only runs when OCR reads zero text from far away)
        self._available = False
        self._sift_ref = None
        self._sift_live = None
        self._bf = None
        self._clahe = None
        self._ref_kp = None
        self._ref_des = None
        self._ref_mask = None
        self._live_ref_kp = None
        self._live_ref_des = None

        self._last_H_norm: np.ndarray | None = None
        self._manual_H_norm: np.ndarray | None = None
        self._last_match_ts: float = -1e9
        self._last_sift_ts: float = -1e9
        self._last_sift_attempt_ts: float = -1e9
        self._last_inliers: int = 0
        self._track_mode: str = "searching"
        self._prev_klt_gray: np.ndarray | None = None
        self._klt_streak: int = 0
        self._frame_idx: int = 0

        # Per-slot dwell + 3-frame VLM action clip collector
        self._slot_dwell_sec: dict[str, float] = {}
        self.picked_slots: set[str] = set()
        self._verifying_slots: set[str] = set()
        self._before_crops: dict[str, tuple[float, bytes]] = {}
        self._during_crops: dict[str, bytes] = {}
        self._slot_vlm_cooldown_ts: dict[str, float] = {}
        self._prev_hand_inside: dict[str, bool] = {}
        self._prev_ts: float | None = None

        self._init_reference()

    def _init_reference(self) -> None:
        if not self.ref_image_path.exists():
            return
        try:
            import cv2
        except ImportError:
            return

        img = cv2.imread(str(self.ref_image_path))
        if img is None:
            return
        resized = cv2.resize(img, (self.ref_w, self.ref_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = self._clahe.apply(gray)

        mask = np.zeros_like(gray)
        mask[int(self.ref_h * 0.04) : int(self.ref_h * 0.99), int(self.ref_w * 0.17) : int(self.ref_w * 0.89)] = 255
        self._ref_mask = mask

        if hasattr(cv2, "SIFT_create"):
            self._sift_ref = cv2.SIFT_create(nfeatures=1500)
            self._sift_live = cv2.SIFT_create(nfeatures=750)
            self._bf = cv2.BFMatcher(cv2.NORM_L2)
        else:
            self._sift_ref = cv2.ORB_create(nfeatures=2000)
            self._sift_live = cv2.ORB_create(nfeatures=1500)
            self._bf = cv2.BFMatcher(cv2.NORM_HAMMING)

        self._ref_kp, self._ref_des = self._sift_ref.detectAndCompute(gray, self._ref_mask)
        if self._ref_des is not None and len(self._ref_kp) >= 40:
            self._available = True

    def set_manual_cabinet_corners(self, live_corners_norm: list[tuple[float, float]]) -> bool:
        if len(live_corners_norm) != 4:
            return False
        try:
            import cv2
        except ImportError:
            return False
        dst = np.float32(live_corners_norm)
        H = cv2.getPerspectiveTransform(self.CABINET_REF_BOUNDS, dst)
        if H is None:
            return False
        self._manual_H_norm = H.astype(np.float64)
        self._last_H_norm = self._manual_H_norm.copy()
        self._track_mode = "manual"
        return True

    def clear_manual_lock(self) -> None:
        self._manual_H_norm = None
        self._last_H_norm = None
        self._live_ref_kp = None
        self._live_ref_des = None
        self._prev_klt_gray = None
        self._klt_streak = 0
        self._last_match_ts = -1e9
        self._ocr_tracked.clear()
        self._last_ocr_texts = []
        self._track_mode = "searching"

    def reset_picked(self) -> None:
        self._slot_dwell_sec.clear()
        self.picked_slots.clear()
        self._verifying_slots.clear()
        self._before_crops.clear()
        self._during_crops.clear()
        self._slot_vlm_cooldown_ts.clear()
        self._prev_hand_inside.clear()

    def confirm_picked(self, slot_id: str) -> None:
        """Mark a drawer slot picked after Tier 2 VLM confirms the user actually opened it and took the part."""
        self.picked_slots.add(slot_id)
        self._verifying_slots.discard(slot_id)
        self._slot_dwell_sec[slot_id] = self.dwell_pick_sec
        self._during_crops.pop(slot_id, None)

    def reject_pick(self, slot_id: str, ts: float) -> None:
        """Clear verifying badge when Tier 2 VLM sees hover/touch only without actually taking the part out."""
        self._verifying_slots.discard(slot_id)
        self._slot_dwell_sec[slot_id] = 0.0
        self._during_crops.pop(slot_id, None)
        self._slot_vlm_cooldown_ts[slot_id] = ts

    def apply_vlm_label_result(self, slot_id: str, vlm_label: str, confidence: float, ts: float) -> str:
        """Apply ~90ms VLM blind label verification to reject/shift confusable siblings (e.g. 나노/메가 vs 우노)."""
        self._verifying_labels.discard(slot_id)
        self._last_vlm_label_ts[slot_id] = ts
        spec = CONFUSABLE_SLOT_VLM_OPTIONS.get(slot_id)
        st = self._ocr_tracked.get(slot_id)
        if spec is None or st is None:
            return "ignored"
        lbl = (vlm_label or "").strip()
        if not lbl or lbl.lower() == "unclear":
            return "unclear"
        if lbl == spec["target"] and confidence >= 0.70:
            st["vlm_verified"] = True
            return "confirmed"
        offsets = spec.get("sibling_offsets", {})
        if lbl in offsets and confidence >= 0.85:
            # OCR locked onto a wrong sibling drawer! Record rejection center
            old_quad = st["quad"]
            ocx, ocy = _quad_center(old_quad)
            self._rejected_label_centers[slot_id] = (ocx, ocy, ts)
            drow, dcol = offsets[lbl]
            # Only auto-shift for immediately adjacent vertical/horizontal neighbors (|drow|+|dcol| == 1);
            # for distant/ambiguous misreads (e.g. "아두이노 미니" 2 cols away), simply reject without teleporting!
            if abs(drow) + abs(dcol) == 1:
                xs = [p[0] for p in old_quad]
                ys = [p[1] for p in old_quad]
                dw = max(0.08, max(xs) - min(xs))
                dh = max(0.06, max(ys) - min(ys))
                dx = dcol * dw * 1.03
                dy = drow * dh * 1.03
                shifted_quad = [(round(p[0] + dx, 4), round(p[1] + dy, 4)) for p in old_quad]
                if _quad_in_view(shifted_quad, margin=0.18):
                    self._ocr_tracked[slot_id] = {
                        "quad": shifted_quad,
                        "text_quad": None,
                        "read_text": f"VLM 보정 ('{lbl}' 기준)",
                        "source": "ocr_grid",
                        "score": 0.88,
                        "vlm_verified": True,
                        "last_seen_ts": ts,
                    }
                    return f"shifted_from:{lbl}"
            self._ocr_tracked.pop(slot_id, None)
            return f"rejected:{lbl}"
        return "ignored"

    def _build_hand_exclusion_mask(self, lh: int, lw: int, hands: list[Any]) -> np.ndarray:
        mask = np.full((lh, lw), 255, dtype=np.uint8)
        for h in hands:
            b = getattr(h, "bbox", None)
            if b is None:
                continue
            x1 = max(0, int((b.x1 - 0.03) * lw))
            y1 = max(0, int((b.y1 - 0.03) * lh))
            x2 = min(lw, int((b.x2 + 0.03) * lw))
            y2 = min(lh, int((b.y2 + 0.03) * lh))
            mask[y1:y2, x1:x2] = 0
        return mask

    def _compute_klt_delta(
        self,
        prev_gray: np.ndarray,
        cur_gray: np.ndarray,
        excl_mask: np.ndarray,
    ) -> tuple[np.ndarray | None, int]:
        """Ultra-fast (~0.6ms on 320px) 4-DOF similarity delta for rock-steady handheld pan tracking."""
        try:
            import cv2

            lh, lw = cur_gray.shape[:2]
            pts0 = cv2.goodFeaturesToTrack(
                prev_gray, maxCorners=90, qualityLevel=0.02, minDistance=10, mask=excl_mask
            )
            if pts0 is None or len(pts0) < 10:
                return None, 0
            pts1, st, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, cur_gray, pts0, None, winSize=(15, 15), maxLevel=2
            )
            if pts1 is None or st is None:
                return None, 0
            valid = st.reshape(-1) == 1
            p0 = pts0[valid].reshape(-1, 2)
            p1 = pts1[valid].reshape(-1, 2)
            if len(p0) < 8:
                return None, 0

            # Normalize pixel coords to [0, 1] and fit stable 4-DOF rigid+uniform-scale delta
            p0_n = np.stack([p0[:, 0] / lw, p0[:, 1] / lh], axis=1).reshape(-1, 1, 2).astype(np.float32)
            p1_n = np.stack([p1[:, 0] / lw, p1[:, 1] / lh], axis=1).reshape(-1, 1, 2).astype(np.float32)
            M_aff, mask = cv2.estimateAffinePartial2D(
                p0_n, p1_n, method=cv2.RANSAC, ransacReprojThreshold=0.018
            )
            if M_aff is None or mask is None:
                return None, 0
            inliers = int(mask.sum())
            if inliers < 6:
                return None, inliers
            # Reject unrealistic single-frame scale explosions
            sc = float(math.hypot(M_aff[0, 0], M_aff[1, 0]))
            if not (0.82 <= sc <= 1.22):
                return None, 0
            H_delta = np.eye(3, dtype=np.float64)
            H_delta[:2, :] = M_aff
            return H_delta, inliers
        except Exception:
            return None, 0

    def _capture_live_reference(self, live_gray: np.ndarray, H_norm: np.ndarray) -> None:
        if self._sift_ref is None or self._ref_mask is None:
            return
        try:
            import cv2

            lh, lw = live_gray.shape[:2]
            S_ref = np.diag([float(self.ref_w), float(self.ref_h), 1.0])
            S_live = np.diag([float(lw), float(lh), 1.0])
            H_ref_to_live_px = S_live @ H_norm @ np.linalg.inv(S_ref)
            H_live_to_ref_px = np.linalg.inv(H_ref_to_live_px)
            warped = cv2.warpPerspective(live_gray, H_live_to_ref_px, (self.ref_w, self.ref_h))
            valid_mask = cv2.bitwise_and(self._ref_mask, (warped > 5).astype(np.uint8) * 255)
            if int(np.count_nonzero(valid_mask)) < (self.ref_w * self.ref_h * 0.18):
                return
            kp, des = self._sift_ref.detectAndCompute(warped, valid_mask)
            if des is not None and len(kp) >= 80:
                self._live_ref_kp = kp
                self._live_ref_des = des
        except Exception:
            pass

    def _match_sift_bank(
        self,
        ref_kp: Any,
        ref_des: Any,
        kp2: Any,
        des2: Any,
        lw: int,
        lh: int,
    ) -> tuple[np.ndarray | None, int]:
        import cv2

        if ref_des is None or des2 is None or len(ref_des) < 2 or len(des2) < 2:
            return None, 0
        matches = self._bf.knnMatch(ref_des, des2, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]
        if len(good) < self.min_inliers:
            return None, len(good)

        p1 = np.float32([ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        p2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        H_px, mask = cv2.findHomography(p1, p2, method, 5.0)
        if H_px is None or mask is None:
            return None, 0

        inliers = int(mask.sum())
        if inliers < self.min_inliers:
            return None, inliers

        S_ref = np.diag([float(self.ref_w), float(self.ref_h), 1.0])
        S_live_inv = np.diag([1.0 / float(lw), 1.0 / float(lh), 1.0])
        H_norm = S_live_inv @ H_px @ S_ref
        if abs(H_norm[2, 2]) > 1e-8:
            H_norm = H_norm / H_norm[2, 2]

        ref_cab = self.CABINET_REF_BOUNDS.reshape(4, 1, 2)
        proj_cab = cv2.perspectiveTransform(ref_cab, H_norm).reshape(4, 2)
        if not _quad_is_valid(proj_cab, H_norm, self.CABINET_REF_BOUNDS):
            return None, 0
        return H_norm, inliers

    def _merge_ocr_hits(self, hits: dict[str, OCRSlotHit], raw_texts: list[str], H_comp: np.ndarray, ts: float) -> None:
        self._last_ocr_texts = raw_texts[:6]
        if raw_texts:
            self._last_ocr_any_text_ts = ts
        for sid, hit in hits.items():
            warped_q = _warp_quad_norm(hit.quad, H_comp) or hit.quad
            warped_tq = (_warp_quad_norm(hit.text_quad, H_comp) or hit.text_quad) if hit.text_quad else None
            if not _quad_in_view(warped_q, margin=0.22):
                continue
            # Ignore raw OCR re-locking onto a sibling location recently rejected by VLM
            rej = self._rejected_label_centers.get(sid)
            if rej is not None and (ts - rej[2]) < 2.2 and hit.source == "ocr":
                ncx, ncy = _quad_center(warped_q)
                if math.hypot(ncx - rej[0], ncy - rej[1]) < 0.09:
                    continue
            prev = self._ocr_tracked.get(sid)
            vlm_ok = False
            if prev is not None:
                if prev["source"] == "ocr" and hit.source != "ocr" and (ts - prev["last_seen_ts"]) < 1.0:
                    continue
                if prev.get("vlm_verified") and (ts - prev["last_seen_ts"]) < 2.0:
                    # Keep VLM-verified status when box remains on the same physical drawer
                    pcx, pcy = _quad_center(prev["quad"])
                    ncx, ncy = _quad_center(warped_q)
                    if math.hypot(ncx - pcx, ncy - pcy) < 0.08:
                        vlm_ok = True
                warped_q = _blend_quads(prev["quad"], warped_q, alpha=0.80)
            self._ocr_tracked[sid] = {
                "quad": warped_q,
                "text_quad": warped_tq,
                "read_text": hit.read_text,
                "source": hit.source,
                "score": hit.score,
                "vlm_verified": vlm_ok,
                "last_seen_ts": ts,
            }

    def _step_ocr_worker(
        self,
        image_rgb: np.ndarray,
        hands: list[Any],
        target_drawer_ids: list[str],
        H_delta: np.ndarray | None,
        ts: float,
    ) -> None:
        if self._ocr is None or not self._ocr.available or not target_drawer_ids:
            return

        # 1) Propagate currently tracked OCR drawer outlines using 0.6ms KLT delta
        if H_delta is not None and self._ocr_tracked:
            expired: list[str] = []
            for sid, st in self._ocr_tracked.items():
                wq = _warp_quad_norm(st["quad"], H_delta)
                if wq is None or not _quad_in_view(wq, margin=0.25):
                    expired.append(sid)
                    continue
                st["quad"] = wq
                if st.get("text_quad"):
                    st["text_quad"] = _warp_quad_norm(st["text_quad"], H_delta)
            for sid in expired:
                self._ocr_tracked.pop(sid, None)

        # 2) Accumulate KLT delta while background OCR runs & consume finished result
        completed = None
        comp_H = np.eye(3, dtype=np.float64)
        with self._ocr_lock:
            if self._ocr_running and H_delta is not None:
                self._ocr_pending_H = H_delta @ self._ocr_pending_H
                if abs(self._ocr_pending_H[2, 2]) > 1e-8:
                    self._ocr_pending_H = self._ocr_pending_H / self._ocr_pending_H[2, 2]
            if self._ocr_completed_payload is not None:
                completed = self._ocr_completed_payload
                comp_H = self._ocr_pending_H.copy()
                self._ocr_completed_payload = None
                self._ocr_pending_H = np.eye(3, dtype=np.float64)

        if completed is not None:
            hits, raw_texts, _ = completed
            self._merge_ocr_hits(hits, raw_texts, comp_H, ts)

        # 3) Expire stale OCR slots
        stale = [
            sid
            for sid, st in self._ocr_tracked.items()
            if (ts - st["last_seen_ts"]) > self.ocr_ttl_sec or sid not in target_drawer_ids
        ]
        for sid in stale:
            self._ocr_tracked.pop(sid, None)

        # 4) Dispatch next OCR scan
        if self.sync_ocr:
            hits, raw_texts = self._ocr.scan(image_rgb, hands, target_drawer_ids)
            self._last_ocr_dispatch_ts = ts
            self._merge_ocr_hits(hits, raw_texts, np.eye(3, dtype=np.float64), ts)
            return

        if (ts - self._last_ocr_dispatch_ts) < self.ocr_interval_sec:
            return

        with self._ocr_lock:
            if self._ocr_running:
                return
            self._ocr_running = True
            self._ocr_pending_H = np.eye(3, dtype=np.float64)
            self._last_ocr_dispatch_ts = ts

        frame_copy = image_rgb.copy()
        hands_copy = list(hands)
        targets_copy = list(target_drawer_ids)

        def _worker() -> None:
            try:
                hits_w, raw_w = self._ocr.scan(frame_copy, hands_copy, targets_copy)  # type: ignore[union-attr]
            except Exception:
                hits_w, raw_w = {}, []
            with self._ocr_lock:
                self._ocr_completed_payload = (hits_w, raw_w, ts)
                self._ocr_running = False

        threading.Thread(target=_worker, name="handlog-drawer-ocr", daemon=True).start()

    def _estimate_sift_homography(
        self,
        image_rgb: np.ndarray,
        hands: list[Any],
        H_delta: np.ndarray | None,
        klt_inliers: int,
        ts: float,
    ) -> tuple[np.ndarray | None, int, str]:
        """Whole-cabinet SIFT fallback — ONLY called when standing far back where OCR reads zero text."""
        if not self._available or self._sift_live is None or self._bf is None:
            return None, 0, "searching"

        try:
            import cv2
        except ImportError:
            return None, 0, "searching"

        need_sift = (
            self._last_H_norm is None
            or (ts - self._last_sift_ts) >= 0.45
            or self._klt_streak >= 8
        )

        if not need_sift and H_delta is not None and self._last_H_norm is not None:
            H_klt = H_delta @ self._last_H_norm
            if abs(H_klt[2, 2]) > 1e-8:
                H_klt = H_klt / H_klt[2, 2]
            proj_cab = cv2.perspectiveTransform(self.CABINET_REF_BOUNDS.reshape(4, 1, 2), H_klt).reshape(4, 2)
            if _quad_is_valid(proj_cab, H_klt, self.CABINET_REF_BOUNDS):
                self._last_H_norm = H_klt
                self._last_match_ts = ts
                self._last_inliers = klt_inliers
                self._klt_streak += 1
                return H_klt, klt_inliers, "klt"

        if self._last_H_norm is None and (ts - self._last_sift_attempt_ts) < 0.20:
            return None, self._last_inliers, "searching"

        self._last_sift_attempt_ts = ts
        h, w = image_rgb.shape[:2]
        scale = min(1.0, 512.0 / float(max(w, h)))
        lw, lh = max(64, int(round(w * scale))), max(48, int(round(h * scale)))
        small = cv2.resize(image_rgb, (lw, lh), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_rgb
        raw_gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        excl_mask = self._build_hand_exclusion_mask(lh, lw, hands)
        gray = self._clahe.apply(raw_gray) if self._clahe is not None else raw_gray

        kp2, des2 = self._sift_live.detectAndCompute(gray, excl_mask)
        H_sift, inliers = self._match_sift_bank(self._ref_kp, self._ref_des, kp2, des2, lw, lh)

        if H_sift is None and self._live_ref_des is not None:
            H_live, live_in = self._match_sift_bank(self._live_ref_kp, self._live_ref_des, kp2, des2, lw, lh)
            if H_live is not None:
                H_sift, inliers = H_live, live_in

        if H_sift is not None:
            if self._last_H_norm is not None and (ts - self._last_match_ts) <= 0.6:
                ref_cab = self.CABINET_REF_BOUNDS.reshape(4, 1, 2)
                proj_new = cv2.perspectiveTransform(ref_cab, H_sift).reshape(4, 2)
                proj_old = cv2.perspectiveTransform(ref_cab, self._last_H_norm).reshape(4, 2)
                if float(np.mean(np.linalg.norm(proj_new - proj_old, axis=1))) < 0.08:
                    alpha = 0.68
                    H_sift = self._last_H_norm * (1.0 - alpha) + H_sift * alpha
                    if abs(H_sift[2, 2]) > 1e-8:
                        H_sift = H_sift / H_sift[2, 2]

            if self._live_ref_des is None and inliers >= 24:
                self._capture_live_reference(gray, H_sift)

            self._last_H_norm = H_sift
            self._last_match_ts = ts
            self._last_sift_ts = ts
            self._last_inliers = inliers
            self._klt_streak = 0
            return H_sift, inliers, "sift"

        if self._last_H_norm is not None and (ts - self._last_sift_ts) <= 3.5 and H_delta is not None:
            H_klt = H_delta @ self._last_H_norm
            if abs(H_klt[2, 2]) > 1e-8:
                H_klt = H_klt / H_klt[2, 2]
            proj_cab = cv2.perspectiveTransform(self.CABINET_REF_BOUNDS.reshape(4, 1, 2), H_klt).reshape(4, 2)
            if _quad_is_valid(proj_cab, H_klt, self.CABINET_REF_BOUNDS):
                self._last_H_norm = H_klt
                self._last_match_ts = ts
                self._last_inliers = klt_inliers
                self._klt_streak += 1
                return H_klt, klt_inliers, "klt"

        self._last_inliers = inliers
        if self._last_H_norm is not None and (ts - self._last_match_ts) <= self.hold_sec:
            return self._last_H_norm, inliers, "hold"
        return None, inliers, "searching"

    def process(
        self,
        image_rgb: np.ndarray,
        hands: list[Any],
        target_drawer_ids: list[str],
        ts: float,
    ) -> dict[str, Any]:
        """Track drawer slots via fast OCR + 0.6ms KLT + SIFT distant fallback, and emit VLM action clips."""
        dt = min(0.5, max(0.01, ts - self._prev_ts)) if self._prev_ts is not None else 0.1
        self._prev_ts = ts
        self._frame_idx += 1

        try:
            import cv2
        except ImportError:
            return {
                "visible": False,
                "inliers": 0,
                "mode": "unavailable",
                "manual_locked": False,
                "cabinet_quad": [],
                "slots": [],
                "newly_picked": [],
                "picked_ids": sorted(self.picked_slots),
                "ocr_texts": [],
                "pending_vlm_picks": [],
            }

        h, w = image_rgb.shape[:2]
        if h == 0 or w == 0:
            return {
                "visible": False,
                "inliers": 0,
                "mode": "searching",
                "manual_locked": False,
                "cabinet_quad": [],
                "slots": [],
                "newly_picked": [],
                "picked_ids": sorted(self.picked_slots),
                "ocr_texts": [],
                "pending_vlm_picks": [],
            }

        # Ultra-fast 320px grayscale copy solely for 0.6ms KLT pan tracking
        klt_scale = min(1.0, 320.0 / float(max(w, h)))
        kw, kh = max(64, int(round(w * klt_scale))), max(48, int(round(h * klt_scale)))
        klt_small = cv2.resize(image_rgb, (kw, kh), interpolation=cv2.INTER_AREA) if klt_scale < 1.0 else image_rgb
        klt_gray = cv2.cvtColor(klt_small, cv2.COLOR_RGB2GRAY)
        klt_excl = self._build_hand_exclusion_mask(kh, kw, hands)

        H_delta: np.ndarray | None = None
        klt_inliers = 0
        if self._prev_klt_gray is not None and self._prev_klt_gray.shape == klt_gray.shape:
            if self._ocr_tracked or self._ocr_running or self._last_H_norm is not None:
                H_delta, klt_inliers = self._compute_klt_delta(self._prev_klt_gray, klt_gray, klt_excl)
        self._prev_klt_gray = klt_gray

        slot_geom: dict[str, dict[str, Any]] = {}
        cabinet_quad: list[tuple[float, float]] = []
        inliers = 0
        mode = "searching"

        def _proj_box(b: list[float], H_mat: np.ndarray) -> list[tuple[float, float]]:
            x1, y1, x2, y2 = b
            pts = np.float32([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]])
            out = cv2.perspectiveTransform(pts, H_mat).reshape(4, 2)
            return [(round(float(px), 4), round(float(py), 4)) for px, py in out]

        if self._manual_H_norm is not None:
            mode = "manual"
            inliers = 999
            cabinet_quad = _proj_box([0.185, 0.055, 0.870, 0.995], self._manual_H_norm)
            for sid in target_drawer_ids:
                spec = self.drawer_slots.get(sid)
                if spec and spec.get("ref_bbox") and len(spec["ref_bbox"]) == 4:
                    slot_geom[sid] = {
                        "quad": _proj_box(spec["ref_bbox"], self._manual_H_norm),
                        "text_quad": None,
                        "source": "manual",
                        "read_text": "",
                    }
        else:
            # 1) Primary partial-view Korean OCR + white-divider outline snapping + 0.6ms KLT
            self._step_ocr_worker(image_rgb, hands, target_drawer_ids, H_delta, ts)
            for sid in target_drawer_ids:
                st = self._ocr_tracked.get(sid)
                if st is not None:
                    slot_geom[sid] = {
                        "quad": st["quad"],
                        "text_quad": st.get("text_quad"),
                        "source": st["source"],
                        "read_text": st.get("read_text", ""),
                        "vlm_verified": bool(st.get("vlm_verified", False)),
                    }

            if slot_geom:
                has_direct_ocr = any(g["source"] == "ocr" for g in slot_geom.values())
                mode = "ocr" if has_direct_ocr else "ocr_grid"
                inliers = len(slot_geom)
                # Clear distant SIFT cache so it never fights active close-up OCR tracking
                self._last_H_norm = None

            # 2) Distant whole-cabinet SIFT fallback ONLY when OCR has zero visible target slots
            if not slot_geom:
                H_sift, sift_in, sift_mode = self._estimate_sift_homography(
                    image_rgb, hands, H_delta, klt_inliers, ts
                )
                if H_sift is not None:
                    cabinet_quad = _proj_box([0.185, 0.055, 0.870, 0.995], H_sift)
                    for sid in target_drawer_ids:
                        spec = self.drawer_slots.get(sid)
                        if not spec or not spec.get("ref_bbox") or len(spec["ref_bbox"]) != 4:
                            continue
                        q = _proj_box(spec["ref_bbox"], H_sift)
                        if _quad_in_view(q, margin=0.25):
                            slot_geom[sid] = {
                                "quad": q,
                                "text_quad": None,
                                "source": sift_mode,
                                "read_text": "",
                            }
                    mode = sift_mode
                    inliers = sift_in
                else:
                    inliers = sift_in

        self._track_mode = mode
        if not slot_geom:
            return {
                "visible": False,
                "inliers": inliers,
                "mode": mode,
                "manual_locked": False,
                "cabinet_quad": [],
                "slots": [],
                "newly_picked": [],
                "picked_ids": sorted(self.picked_slots),
                "ocr_texts": list(self._last_ocr_texts),
                "pending_vlm_picks": [],
                "pending_vlm_labels": [],
            }

        # 3) Hand interaction tracking + 3-frame VLM action clip trigger (NO blind 2D auto-pick when VLM enabled!)
        probe_pts: list[tuple[float, float]] = []
        for h_obj in hands:
            lm = getattr(h_obj, "landmarks", []) or []
            if len(lm) == 21:
                for idx in (4, 8, 12, 16, 9):
                    probe_pts.append((float(lm[idx][0]), float(lm[idx][1])))
            elif getattr(h_obj, "bbox", None) is not None:
                probe_pts.append((float(h_obj.bbox.cx), float(h_obj.bbox.cy)))

        projected_slots: list[dict[str, Any]] = []
        newly_picked: list[str] = []
        pending_vlm_picks: list[dict[str, Any]] = []
        pending_vlm_labels: list[dict[str, Any]] = []

        for sid in target_drawer_ids:
            geom = slot_geom.get(sid)
            spec = self.drawer_slots.get(sid)
            if geom is None or spec is None:
                continue
            quad = geom["quad"]
            cx, cy = _quad_center(quad)
            cx, cy = round(cx, 4), round(cy, 4)

            # Fast async VLM blind label cross-check for confusable siblings (e.g. 아두이노 우노 vs 나노/메가, LED 녹 vs 적/황)
            if (
                self.require_vlm_confirm
                and sid not in self.picked_slots
                and sid in CONFUSABLE_SLOT_VLM_OPTIONS
                and geom.get("source") == "ocr"
                and not geom.get("vlm_verified")
                and sid not in self._verifying_labels
                and (ts - self._last_vlm_label_ts.get(sid, -1e9)) >= 2.0
            ):
                lbl_jpg = _encode_label_strip_jpeg(image_rgb, quad, geom.get("text_quad"))
                if lbl_jpg:
                    self._verifying_labels.add(sid)
                    conf_spec = CONFUSABLE_SLOT_VLM_OPTIONS[sid]
                    pending_vlm_labels.append(
                        {
                            "slot_id": sid,
                            "target_label": conf_spec["target"],
                            "options": conf_spec["options"],
                            "label_jpeg": lbl_jpg,
                        }
                    )

            hand_inside = any(_point_in_quad(px, py, quad, margin=0.02) for px, py in probe_pts)
            was_inside = self._prev_hand_inside.get(sid, False)
            self._prev_hand_inside[sid] = hand_inside

            if sid not in self.picked_slots:
                if self.require_vlm_confirm:
                    # Buffer clean "before" crop when no hand is touching this drawer
                    if not hand_inside:
                        prev_b = self._before_crops.get(sid)
                        if prev_b is None or (ts - prev_b[0]) >= 0.45:
                            crop_b = _encode_slot_crop_jpeg(image_rgb, quad)
                            if crop_b:
                                self._before_crops[sid] = (ts, crop_b)

                    dwell = self._slot_dwell_sec.get(sid, 0.0)
                    if hand_inside:
                        dwell += dt
                        self._slot_dwell_sec[sid] = dwell
                        if dwell >= 0.30 and sid not in self._during_crops:
                            crop_d = _encode_slot_crop_jpeg(image_rgb, quad)
                            if crop_d:
                                self._during_crops[sid] = crop_d

                    # Trigger Tier 2 VLM when hand withdraws after interacting OR after sustained work (>= 1.5s)
                    cooldown_ok = (ts - self._slot_vlm_cooldown_ts.get(sid, -1e9)) >= 2.2
                    should_verify = (
                        sid not in self._verifying_slots
                        and cooldown_ok
                        and (
                            (was_inside and not hand_inside and dwell >= 0.35)
                            or (hand_inside and dwell >= 1.55)
                        )
                    )
                    if should_verify:
                        after_crop = _encode_slot_crop_jpeg(image_rgb, quad)
                        frames: list[bytes] = []
                        if sid in self._before_crops:
                            frames.append(self._before_crops[sid][1])
                        if sid in self._during_crops:
                            frames.append(self._during_crops[sid])
                        if after_crop:
                            frames.append(after_crop)
                        if frames:
                            self._verifying_slots.add(sid)
                            pending_vlm_picks.append(
                                {
                                    "slot_id": sid,
                                    "label": spec.get("label", sid),
                                    "frames": frames,
                                }
                            )
                        self._slot_dwell_sec[sid] = 0.0
                        self._during_crops.pop(sid, None)
                    elif not hand_inside:
                        self._slot_dwell_sec[sid] = max(0.0, dwell - dt * 0.5)
                        if self._slot_dwell_sec[sid] <= 0.05:
                            self._during_crops.pop(sid, None)
                else:
                    # Direct heuristic fallback (only used when Tier 2 VLM is explicitly disabled)
                    if hand_inside:
                        dwell = self._slot_dwell_sec.get(sid, 0.0) + dt
                        self._slot_dwell_sec[sid] = dwell
                        if dwell >= self.dwell_pick_sec:
                            self.picked_slots.add(sid)
                            newly_picked.append(sid)
                    else:
                        self._slot_dwell_sec[sid] = max(0.0, self._slot_dwell_sec.get(sid, 0.0) - dt * 0.25)

            if sid in self.picked_slots:
                progress = 1.0
            elif sid in self._verifying_slots:
                progress = 0.85
            elif self.require_vlm_confirm:
                progress = min(0.75, self._slot_dwell_sec.get(sid, 0.0) / 1.55)
            else:
                progress = min(0.99, self._slot_dwell_sec.get(sid, 0.0) / max(0.1, self.dwell_pick_sec))

            projected_slots.append(
                {
                    "id": sid,
                    "label": spec.get("label", sid),
                    "position_hint": spec.get("position_hint", ""),
                    "quad": quad,
                    "text_quad": geom.get("text_quad"),
                    "source": geom.get("source", mode),
                    "read_text": geom.get("read_text", ""),
                    "cx": cx,
                    "cy": cy,
                    "picked": sid in self.picked_slots,
                    "verifying": sid in self._verifying_slots,
                    "vlm_label_verified": bool(geom.get("vlm_verified", False)),
                    "progress": round(progress, 3),
                    "hand_inside": hand_inside,
                }
            )

        return {
            "visible": True,
            "inliers": inliers,
            "mode": mode,
            "manual_locked": self._manual_H_norm is not None,
            "cabinet_quad": cabinet_quad,
            "slots": projected_slots,
            "newly_picked": newly_picked,
            "picked_ids": sorted(self.picked_slots),
            "ocr_texts": list(self._last_ocr_texts),
            "pending_vlm_picks": pending_vlm_picks,
            "pending_vlm_labels": pending_vlm_labels,
        }
