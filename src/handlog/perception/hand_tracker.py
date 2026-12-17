"""MediaPipe hand landmark, velocity/pause state, and debounced thumb gesture tracker."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from handlog.core.schemas import BBox, GestureType, HandMotionState, HandObservation


def build_hand_contour_from_landmarks(
    lm: list[tuple[float, float]],
    aspect_ratio: float = 4.0 / 3.0,
    max_points: int = 64,
) -> list[tuple[float, float]]:
    """Build a smooth normalized [0, 1] outer hand silhouette polygon from 21 MediaPipe landmarks.

    Works identically for bare hands and gloved hands (any color/material) in <1 ms with zero
    background leakage, using aspect-ratio-corrected anatomical palm + tapered finger capsules.
    """
    if len(lm) < 21:
        return []
    try:
        import cv2
    except ImportError:
        return []

    ar = max(0.25, float(aspect_ratio))
    # Aspect-corrected metric coordinates so finger radii are circular in image pixels
    pts = np.array([(x * ar, y) for x, y in lm], dtype=np.float32)

    palm_len = float(np.linalg.norm(pts[0] - pts[9]))
    knuckle_span = float(np.linalg.norm(pts[5] - pts[17]))
    scale = max(0.03, palm_len, knuckle_span * 1.15)

    pad = scale * 0.42
    x0 = float(pts[:, 0].min()) - pad
    y0 = float(pts[:, 1].min()) - pad
    x1 = float(pts[:, 0].max()) + pad
    y1 = float(pts[:, 1].max()) + pad
    span_x = max(1e-4, x1 - x0)
    span_y = max(1e-4, y1 - y0)

    roi_px = 112.0 / max(span_x, span_y)
    mw = max(20, int(round(span_x * roi_px)))
    mh = max(20, int(round(span_y * roi_px)))
    lpts = np.stack([(pts[:, 0] - x0) * roi_px, (pts[:, 1] - y0) * roi_px], axis=1)
    s = scale * roi_px

    mask = np.zeros((mh, mw), dtype=np.uint8)
    # Palm polygon: wrist(0) -> thumb base(1,2) -> knuckles(5,9,13,17)
    palm_poly = np.round(lpts[[0, 1, 2, 5, 9, 13, 17]]).astype(np.int32)
    cv2.fillConvexPoly(mask, palm_poly, 255)
    palm_edge_r = max(2, int(round(s * 0.125)))
    for a, b in ((0, 1), (1, 2), (2, 5), (5, 9), (9, 13), (13, 17), (17, 0)):
        pa = tuple(np.round(lpts[a]).astype(int))
        pb = tuple(np.round(lpts[b]).astype(int))
        cv2.line(mask, pa, pb, 255, palm_edge_r * 2)
        cv2.circle(mask, pa, palm_edge_r, 255, -1)

    # Anatomically tapered finger capsules
    finger_specs = (
        (((1, 2), (2, 3), (3, 4)), (0.15, 0.128, 0.108)),       # thumb
        (((5, 6), (6, 7), (7, 8)), (0.112, 0.096, 0.084)),      # index
        (((9, 10), (10, 11), (11, 12)), (0.112, 0.096, 0.084)), # middle
        (((13, 14), (14, 15), (15, 16)), (0.105, 0.091, 0.079)), # ring
        (((17, 18), (18, 19), (19, 20)), (0.092, 0.080, 0.070)), # pinky
    )
    for segs, radii in finger_specs:
        for (a, b), r_frac in zip(segs, radii):
            rad = max(2, int(round(s * r_frac)))
            pa = tuple(np.round(lpts[a]).astype(int))
            pb = tuple(np.round(lpts[b]).astype(int))
            cv2.line(mask, pa, pb, 255, rad * 2)
            cv2.circle(mask, pa, rad, 255, -1)
            cv2.circle(mask, pb, rad, 255, -1)

    # Smooth outer boundary into a crisp, organic silhouette
    k_blur = max(3, int(round(s * 0.075)) | 1)
    smooth = cv2.GaussianBlur(mask, (k_blur, k_blur), 0)
    _, bin_mask = cv2.threshold(smooth, 127, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return []

    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < 20:
        return []

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.0022 * peri, True).reshape(-1, 2)
    if len(approx) > max_points:
        idx = np.linspace(0, len(approx) - 1, max_points, dtype=int)
        approx = approx[idx]

    out: list[tuple[float, float]] = []
    for px, py in approx:
        nx = max(0.0, min(1.0, (x0 + float(px) / roi_px) / ar))
        ny = max(0.0, min(1.0, y0 + float(py) / roi_px))
        out.append((round(nx, 4), round(ny, 4)))
    return out


def _classify_thumb_from_landmarks(lm: list[tuple[float, float]]) -> GestureType:
    """Geometric fallback Thumb_Up / Thumb_Down classifier from 21 normalized MediaPipe landmarks.

    Checks that index, middle, ring, and pinky fingers are curled while thumb is extended vertically.
    """
    if len(lm) < 21:
        return GestureType.NONE

    wrist = lm[0]
    thumb_mcp, thumb_ip, thumb_tip = lm[2], lm[3], lm[4]
    index_mcp, index_pip, index_tip = lm[5], lm[6], lm[8]
    middle_mcp, middle_pip, middle_tip = lm[9], lm[10], lm[12]
    ring_mcp, ring_pip, ring_tip = lm[13], lm[14], lm[16]
    pinky_mcp, pinky_pip, pinky_tip = lm[17], lm[18], lm[20]

    def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    # Palm scale for resolution invariance
    palm_scale = max(1e-4, dist(wrist, middle_mcp))

    # Other 4 fingers should be curled (tip closer to wrist/mcp than extended)
    curled_count = 0
    for mcp, pip, tip in (
        (index_mcp, index_pip, index_tip),
        (middle_mcp, middle_pip, middle_tip),
        (ring_mcp, ring_pip, ring_tip),
        (pinky_mcp, pinky_pip, pinky_tip),
    ):
        if dist(tip, wrist) < dist(pip, wrist) * 1.15 or dist(tip, mcp) < palm_scale * 0.75:
            curled_count += 1

    if curled_count < 3:
        return GestureType.NONE

    # Thumb extension & strong vertical direction (y increases downward in image coords)
    thumb_dy = thumb_tip[1] - thumb_mcp[1]
    thumb_dx = abs(thumb_tip[0] - thumb_mcp[0])
    thumb_len = dist(thumb_tip, thumb_mcp)
    if thumb_len < palm_scale * 0.45 or abs(thumb_dy) < thumb_dx * 1.1:
        return GestureType.NONE

    if thumb_tip[1] < thumb_ip[1] < thumb_mcp[1]:
        return GestureType.THUMB_UP
    if thumb_tip[1] > thumb_ip[1] > thumb_mcp[1]:
        return GestureType.THUMB_DOWN
    return GestureType.NONE


class MediaPipeHandTracker:
    """Tracks up to 2 hands, pause duration, and debounced thumb gestures (nitrile-glove tuned)."""

    def __init__(
        self,
        min_hand_detection_confidence: float = 0.35,
        min_tracking_confidence: float = 0.35,
        num_hands: int = 2,
        pause_velocity_threshold: float = 0.035,
        pause_duration_sec: float = 1.2,
        thumb_debounce_sec: float = 0.6,
        clahe_preprocess: bool = False,
        gesture_model_path: str | Path | None = None,
    ) -> None:
        self.min_hand_detection_confidence = min_hand_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.num_hands = num_hands
        self.pause_velocity_threshold = pause_velocity_threshold
        self.pause_duration_sec = pause_duration_sec
        self.thumb_debounce_sec = thumb_debounce_sec
        self.clahe_preprocess = clahe_preprocess
        self.gesture_model_path = Path(gesture_model_path) if gesture_model_path else None

        self._backend = "uninitialized"
        self._mp_hands = None
        self._mp_gesture_recognizer = None
        self._last_mp_ts_ms: int = -1

        # Temporal tracking state
        self._prev_wrists: dict[str, tuple[float, float]] = {}
        self._ema_vel: dict[str, float] = {}
        self._prev_ts: float | None = None
        self._pause_start_ts: float | None = None
        self._gesture_candidate: GestureType = GestureType.NONE
        self._gesture_start_ts: float | None = None
        self._gesture_miss_frames: int = 0
        self._gesture_active: bool = False
        self._last_gesture_fire_ts: float = -1e9

    def _init_backend(self) -> None:
        if self._backend != "uninitialized":
            return
        try:
            import mediapipe as mp
        except ImportError:
            self._backend = "unavailable"
            return

        # Prefer MediaPipe Tasks GestureRecognizer (required on mediapipe >= 0.10.30 / 1.x)
        if self.gesture_model_path and self.gesture_model_path.exists():
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                options = mp_vision.GestureRecognizerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(self.gesture_model_path)),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=self.num_hands,
                    min_hand_detection_confidence=self.min_hand_detection_confidence,
                    min_hand_presence_confidence=self.min_hand_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self._mp_gesture_recognizer = mp_vision.GestureRecognizer.create_from_options(options)
                self._backend = "tasks_gesture"
                return
            except Exception as exc:
                print(f"[MediaPipeHandTracker] Tasks GestureRecognizer init failed: {exc}")

        # Fallback: classic mediapipe.solutions.hands + geometric thumb classifier
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._mp_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.num_hands,
                model_complexity=1,
                min_detection_confidence=self.min_hand_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._backend = "solutions_hands"
        else:
            self._backend = "unavailable"

    def _maybe_clahe(self, image_rgb: np.ndarray) -> np.ndarray:
        if not self.clahe_preprocess:
            return image_rgb
        try:
            import cv2

            lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l_chan)
            merged = cv2.merge((cl, a_chan, b_chan))
            return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
        except Exception:
            return image_rgb

    def _update_motion_and_gesture(
        self,
        raw_hands: list[tuple[str, list[tuple[float, float]], GestureType, float, list[tuple[float, float]]]],
        ts: float,
    ) -> tuple[list[HandObservation], HandMotionState, float, GestureType]:
        dt = max(1e-3, ts - self._prev_ts) if self._prev_ts is not None else 0.1
        self._prev_ts = ts

        if not raw_hands:
            self._pause_start_ts = None
            self._gesture_candidate = GestureType.NONE
            self._gesture_start_ts = None
            return [], HandMotionState.ABSENT, 0.0, GestureType.NONE

        observations: list[HandObservation] = []
        max_velocity = 0.0
        frame_gesture = GestureType.NONE

        for handedness, lm, gesture, score, contour in raw_hands:
            xs = [p[0] for p in lm]
            ys = [p[1] for p in lm]
            bbox = BBox(
                x1=max(0.0, min(xs)),
                y1=max(0.0, min(ys)),
                x2=min(1.0, max(xs)),
                y2=min(1.0, max(ys)),
            )
            wrist = lm[0]
            prev = self._prev_wrists.get(handedness)
            raw_vel = (math.hypot(wrist[0] - prev[0], wrist[1] - prev[1]) / dt) if prev else 0.0
            # EMA smooth wrist velocity so 25-30 FPS micro-jitter does not break PAUSED detection
            prev_ema = self._ema_vel.get(handedness, raw_vel)
            alpha = min(1.0, dt / 0.12)
            vel = prev_ema * (1.0 - alpha) + raw_vel * alpha
            self._prev_wrists[handedness] = wrist
            self._ema_vel[handedness] = vel
            max_velocity = max(max_velocity, vel)
            if gesture != GestureType.NONE:
                frame_gesture = gesture

            observations.append(
                HandObservation(
                    handedness=handedness,
                    bbox=bbox,
                    wrist=wrist,
                    velocity=round(vel, 4),
                    state=HandMotionState.PAUSED if vel < self.pause_velocity_threshold else HandMotionState.MOVING,
                    gesture=gesture,
                    gesture_confirmed=False,
                    confidence=round(score, 4),
                    contour=contour,
                    landmarks=[(round(x, 4), round(y, 4)) for x, y in lm] if len(lm) == 21 else [],
                )
            )

        # Overall pause duration across hands
        if max_velocity < self.pause_velocity_threshold:
            if self._pause_start_ts is None:
                self._pause_start_ts = ts
            paused_sec = ts - self._pause_start_ts
            overall_state = HandMotionState.PAUSED if paused_sec >= self.pause_duration_sec else HandMotionState.MOVING
        else:
            self._pause_start_ts = None
            paused_sec = 0.0
            overall_state = HandMotionState.MOVING

        # Debounce thumb gestures with 3-frame dropout tolerance & refractory guard
        confirmed_gesture = GestureType.NONE
        if frame_gesture != GestureType.NONE:
            self._gesture_miss_frames = 0
            if frame_gesture == self._gesture_candidate:
                if (
                    self._gesture_start_ts is not None
                    and (ts - self._gesture_start_ts) >= self.thumb_debounce_sec
                ):
                    if not self._gesture_active and (ts - self._last_gesture_fire_ts) >= 1.5:
                        self._gesture_active = True
                        self._last_gesture_fire_ts = ts
                    if self._gesture_active:
                        confirmed_gesture = frame_gesture
            else:
                self._gesture_candidate = frame_gesture
                self._gesture_start_ts = ts
                self._gesture_active = False
        else:
            self._gesture_miss_frames += 1
            if self._gesture_miss_frames >= 3:
                self._gesture_candidate = GestureType.NONE
                self._gesture_start_ts = None
                self._gesture_active = False
            elif self._gesture_active:
                confirmed_gesture = self._gesture_candidate

        if confirmed_gesture != GestureType.NONE:
            for obs in observations:
                if obs.gesture == confirmed_gesture:
                    obs.gesture_confirmed = True

        return observations, overall_state, round(paused_sec, 3), confirmed_gesture

    def process(
        self,
        image_rgb: np.ndarray,
        ts: float,
    ) -> tuple[list[HandObservation], HandMotionState, float, GestureType]:
        """Run MediaPipe on an RGB uint8 frame and return hands, motion state, pause_sec, confirmed gesture."""
        self._init_backend()
        if self._backend == "unavailable":
            return [], HandMotionState.ABSENT, 0.0, GestureType.NONE

        img = self._maybe_clahe(image_rgb)
        # Downscale HD frames to max width 640 for fast MediaPipe inference
        h, w = img.shape[:2]
        if w > 640:
            try:
                import cv2

                scale = 640.0 / float(w)
                img = cv2.resize(img, (640, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            except Exception:
                pass

        aspect_ratio = float(w) / max(1.0, float(h))
        raw_hands: list[tuple[str, list[tuple[float, float]], GestureType, float, list[tuple[float, float]]]] = []

        if self._backend == "tasks_gesture" and self._mp_gesture_recognizer is not None:
            import mediapipe as mp

            ts_ms = max(self._last_mp_ts_ms + 1, int(ts * 1000))
            self._last_mp_ts_ms = ts_ms
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))
            res = self._mp_gesture_recognizer.recognize_for_video(mp_img, ts_ms)
            for idx, hand_lms in enumerate(res.hand_landmarks or []):
                lm = [(p.x, p.y) for p in hand_lms]
                handedness = "Right"
                score = 0.8
                if res.handedness and idx < len(res.handedness) and res.handedness[idx]:
                    handedness = res.handedness[idx][0].category_name or "Right"
                    score = float(res.handedness[idx][0].score)
                gesture = GestureType.NONE
                if res.gestures and idx < len(res.gestures) and res.gestures[idx]:
                    gname = res.gestures[idx][0].category_name
                    if gname == "Thumb_Up":
                        gesture = GestureType.THUMB_UP
                    elif gname == "Thumb_Down":
                        gesture = GestureType.THUMB_DOWN
                if gesture == GestureType.NONE:
                    gesture = _classify_thumb_from_landmarks(lm)
                contour = build_hand_contour_from_landmarks(lm, aspect_ratio=aspect_ratio)
                raw_hands.append((handedness, lm, gesture, score, contour))

        elif self._backend == "solutions_hands" and self._mp_hands is not None:
            res = self._mp_hands.process(img)
            if res.multi_hand_landmarks:
                for idx, hand_lms in enumerate(res.multi_hand_landmarks):
                    lm = [(p.x, p.y) for p in hand_lms.landmark]
                    handedness = "Right"
                    score = 0.8
                    if res.multi_handedness and idx < len(res.multi_handedness):
                        cls = res.multi_handedness[idx].classification[0]
                        handedness = cls.label
                        score = float(cls.score)
                    gesture = _classify_thumb_from_landmarks(lm)
                    contour = build_hand_contour_from_landmarks(lm, aspect_ratio=aspect_ratio)
                    raw_hands.append((handedness, lm, gesture, score, contour))

        return self._update_motion_and_gesture(raw_hands, ts)

    def synthesize_from_boxes(
        self,
        glove_boxes: list[tuple[Any, ...]],
        ts: float,
    ) -> tuple[list[HandObservation], HandMotionState, float, GestureType]:
        """Fallback hand & thumb tracking from YOLOE-seg gloved-hand detections (with outer contour)."""
        if not glove_boxes:
            return [], HandMotionState.ABSENT, 0.0, GestureType.NONE

        normalized: list[tuple[BBox, float, GestureType, list[tuple[float, float]]]] = []
        for item in glove_boxes:
            box = item[0]
            score = item[1]
            gesture = item[2] if len(item) >= 3 else GestureType.NONE
            contour = item[3] if len(item) >= 4 else []
            normalized.append((box, score, gesture, contour))

        sorted_boxes = sorted(normalized, key=lambda x: x[1], reverse=True)[: self.num_hands]
        raw_hands: list[tuple[str, list[tuple[float, float]], GestureType, float, list[tuple[float, float]]]] = []
        for idx, (box, score, gesture, contour) in enumerate(sorted_boxes):
            handedness = "Right" if box.cx >= 0.45 else "Left"
            if idx == 1 and raw_hands and raw_hands[0][0] == handedness:
                handedness = "Left" if handedness == "Right" else "Right"
            pseudo_lm = [(box.cx, box.cy), (box.x1, box.y1), (box.x2, box.y2)]
            raw_hands.append((handedness, pseudo_lm, gesture, score, contour))

        return self._update_motion_and_gesture(raw_hands, ts)

    def close(self) -> None:
        if self._mp_hands is not None:
            self._mp_hands.close()
        if self._mp_gesture_recognizer is not None:
            self._mp_gesture_recognizer.close()
