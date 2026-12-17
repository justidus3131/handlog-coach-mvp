"""Zero-training open-vocabulary lab tool detector powered by Ultralytics YOLOE."""

from __future__ import annotations

import threading

import numpy as np

from handlog.core.schemas import BBox, GestureType, SOPGraph, ToolDetection, ToolSpec


GLOVE_HAND_PROMPTS: tuple[str, ...] = ("white glove", "gloved hand", "latex glove", "nitrile glove")


def classify_glove_mask_thumb(mask_bin: np.ndarray) -> GestureType:
    """Zero-training geometric Thumb_Up / Thumb_Down classifier from a YOLOE-seg glove mask.

    Detects a tall narrow single protrusion (thumb) above/below a wider compact curled fist/palm,
    distinguishing gloved thumbs-up/down from open palm (wide upper span) and holding poses.
    """
    try:
        import cv2
    except ImportError:
        return GestureType.NONE

    if mask_bin.ndim != 2 or mask_bin.size == 0:
        return GestureType.NONE

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin.astype(np.uint8))
    if num_l <= 1:
        return GestureType.NONE

    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[largest, cv2.CC_STAT_AREA]) < 200:
        return GestureType.NONE

    m = (labels == largest).astype(np.uint8)
    ys, xs = np.where(m > 0)
    if len(ys) == 0:
        return GestureType.NONE
    sub = m[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    sh, sw = sub.shape
    if sh < 12 or sw < 8:
        return GestureType.NONE

    aspect = sh / max(1.0, float(sw))
    if aspect < 1.12:
        return GestureType.NONE

    def band_span(r0: int, r1: int) -> float:
        spans = []
        for r in range(max(0, r0), min(sh, r1)):
            idx = np.where(sub[r] > 0)[0]
            if len(idx) > 0:
                spans.append((idx[-1] - idx[0] + 1) / float(sw))
        return float(np.mean(spans)) if spans else 0.0

    top_sp = band_span(int(sh * 0.08), int(sh * 0.33))
    mid_sp = band_span(int(sh * 0.42), int(sh * 0.75))
    bot_sp = band_span(int(sh * 0.67), int(sh * 0.92))

    if top_sp <= 0.44 and (top_sp / max(0.05, mid_sp)) <= 0.68 and mid_sp >= 0.58 and bot_sp >= 0.52:
        return GestureType.THUMB_UP
    if bot_sp <= 0.44 and (bot_sp / max(0.05, mid_sp)) <= 0.68 and mid_sp >= 0.58 and top_sp >= 0.52:
        return GestureType.THUMB_DOWN
    return GestureType.NONE


def _simplify_normalized_polygon(pts_xy: np.ndarray, max_points: int = 64) -> list[tuple[float, float]]:
    """Simplify an un-letterboxed Ultralytics `masks.xyn` polygon into <= max_points normalized coords."""
    if pts_xy is None or len(pts_xy) < 3:
        return []
    arr = np.asarray(pts_xy, dtype=np.float32)
    try:
        import cv2

        scaled = (arr * 1000.0).reshape(-1, 1, 2)
        peri = cv2.arcLength(scaled, True)
        approx = cv2.approxPolyDP(scaled, 0.003 * peri, True).reshape(-1, 2) / 1000.0
        if len(approx) >= 3:
            arr = approx
    except Exception:
        pass
    if len(arr) > max_points:
        idx = np.linspace(0, len(arr) - 1, max_points, dtype=int)
        arr = arr[idx]
    return [
        (round(max(0.0, min(1.0, float(x))), 4), round(max(0.0, min(1.0, float(y))), 4))
        for x, y in arr
    ]


def _bbox_iou(a: BBox, b: BBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / max(1e-6, union)


def extract_mask_contour(mask_bin: np.ndarray, max_points: int = 64) -> list[tuple[float, float]]:
    """Extract a smooth normalized [0,1] outer polygon contour from a binary segmentation mask."""
    try:
        import cv2
    except ImportError:
        return []

    if mask_bin.ndim != 2 or mask_bin.size == 0:
        return []
    mh, mw = mask_bin.shape
    cnts, _ = cv2.findContours(mask_bin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []

    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < 100:
        return []

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.0045 * peri, True)
    pts = approx.reshape(-1, 2)
    if len(pts) > max_points:
        step = max(1, len(pts) // max_points)
        pts = pts[::step]
    return [(round(float(x) / mw, 4), round(float(y) / mh, 4)) for x, y in pts]


class YOLOEToolDetector:
    """Detects SOP target tools (and optional gloved-hand fallback) using cached text prompts."""

    def __init__(
        self,
        model_name: str = "yoloe-11s-seg.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "auto",
        include_glove_hand_prompts: bool = True,
        vp_only_mode: bool = False,
    ) -> None:
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.include_glove_hand_prompts = include_glove_hand_prompts
        self.vp_only_mode = vp_only_mode
        self._model = None
        self._available: bool | None = None
        self._prompts: list[str] = []
        self._prompt_map: dict[str, ToolSpec] = {}
        self._glove_prompt_set: set[str] = set()
        self._hazard_class_map: dict[str, dict[str, object]] = {}
        self._hazard_hold_cache: dict[str, tuple[float, dict[str, object]]] = {}
        self.last_hazards: list[dict[str, object]] = []
        self._lock = threading.Lock()
        self._base_text_prompts: list[str] = []
        self._base_text_pe: object | None = None
        self._base_hazard_names: list[str] = []
        self._base_hazard_vpes: list[object] = []
        self._vp_locks: dict[str, tuple[object, str]] = {}

    def _ensure_model(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            from ultralytics import YOLOE

            self._model = YOLOE(self.model_name)
            self._available = True
        except Exception as exc1:
            print(f"[YOLOEToolDetector] YOLOE('{self.model_name}') load failed: {exc1}")
            try:
                from ultralytics import YOLOWorld

                self._model = YOLOWorld(self.model_name)
                self._available = True
            except Exception as exc2:
                print(f"[YOLOEToolDetector] YOLOWorld fallback load failed: {exc2}")
                self._model = None
                self._available = False
        return self._available

    def configure_for_sop(self, sop: SOPGraph) -> list[str]:
        """Pre-encode and cache text + optional visual-prompt hazard embeddings in one unified YOLOE pass."""
        from pathlib import Path as _Path

        self._prompts, self._prompt_map = sop.all_visual_prompts()
        self._glove_prompt_set = set()
        self._hazard_class_map = {}
        self._hazard_hold_cache = {}
        self.last_hazards = []

        # VP-only mode (Gemma-4 First -> YOLOE-VP Track): skip all text prompts!
        # YOLOE stays idle (0ms) until Gemma-4 locates a real object and registers its Visual Prompt.
        if self.vp_only_mode:
            self._prompts = []
            self._base_text_prompts = []
            self._base_text_pe = None
            self._base_hazard_names = []
            self._base_hazard_vpes = []
            self._vp_locks = {}
            self._ensure_model()
            return []

        if self.include_glove_hand_prompts:
            for gp in GLOVE_HAND_PROMPTS:
                if gp not in self._prompt_map:
                    self._prompts.append(gp)
                    self._glove_prompt_set.add(gp)
        if not self._prompts and not sop.visual_hazards:
            return []
        if not self._ensure_model() or self._model is None:
            return self._prompts

        # Extract zero-shot visual prompt embeddings for physical hazards (e.g. real HAKKO 633 soldering iron)
        hazard_names: list[str] = []
        hazard_vpes: list[object] = []
        if sop.visual_hazards and hasattr(self._model, "get_text_pe"):
            try:
                import cv2
                import torch
                from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

                project_root = _Path(__file__).resolve().parents[3]
                for vh in sop.visual_hazards:
                    ref_rel = vh.get("ref_image")
                    ref_boxes = vh.get("ref_bboxes") or []
                    if not ref_rel or not ref_boxes:
                        continue
                    ref_p = _Path(str(ref_rel))
                    if not ref_p.is_absolute():
                        ref_p = project_root / ref_p
                    if not ref_p.exists():
                        continue
                    im = cv2.imread(str(ref_p))
                    if im is None:
                        continue
                    ih, iw = im.shape[:2]
                    px_boxes = [
                        [float(b[0]) * iw, float(b[1]) * ih, float(b[2]) * iw, float(b[3]) * ih]
                        for b in ref_boxes
                        if len(b) == 4
                    ]
                    if not px_boxes:
                        continue
                    vp = {
                        "bboxes": np.array(px_boxes, dtype=np.float32),
                        "cls": np.arange(len(px_boxes), dtype=np.int32),
                    }
                    self._model.predictor = None
                    self._model.predict(str(ref_p), visual_prompts=vp, predictor=YOLOEVPSegPredictor, verbose=False)
                    vpe = self._model.predictor.get_vpe(str(ref_p)).clone()
                    self._model.predictor = None
                    zid = str(vh.get("id", "hazard"))
                    for idx in range(len(px_boxes)):
                        cname = f"__hazard__:{zid}:{idx}"
                        hazard_names.append(cname)
                        self._hazard_class_map[cname] = dict(vh)
                    hazard_vpes.append(vpe)
            except Exception as exc:
                print(f"[YOLOEToolDetector] Visual hazard prompt setup skipped: {exc}")
                self._model.predictor = None
                hazard_names = []
                hazard_vpes = []

        # YOLOE supports set_classes(names, pe); fuse visual hazard PE + text PE in a single GPU forward pass
        self._base_text_prompts = list(self._prompts)
        self._base_hazard_names = list(hazard_names)
        self._base_hazard_vpes = list(hazard_vpes)
        self._vp_locks = {}
        if hasattr(self._model, "get_text_pe"):
            with self._lock:
                self._base_text_pe = self._model.get_text_pe(self._base_text_prompts) if self._base_text_prompts else None
                self._rebuild_fused_classes_locked()
        elif hasattr(self._model, "set_classes"):
            with self._lock:
                self._model.set_classes(self._prompts)
        return self._prompts

    def _rebuild_fused_classes_locked(self) -> None:
        """Fuse hazard VPE + dynamic Visual-Prompt self-locks + text PE in one YOLOE class table."""
        if self._model is None:
            return
        import torch

        all_names: list[str] = []
        pe_parts: list[object] = []

        ref_dev = None
        ref_dt = None
        if self._base_text_pe is not None:
            ref_dev = self._base_text_pe.device  # type: ignore[attr-defined]
            ref_dt = self._base_text_pe.dtype  # type: ignore[attr-defined]
        elif self._base_hazard_vpes:
            ref_dev = self._base_hazard_vpes[0].device  # type: ignore[attr-defined]
            ref_dt = self._base_hazard_vpes[0].dtype  # type: ignore[attr-defined]
        elif self._vp_locks:
            first_vpe = next(iter(self._vp_locks.values()))[0]
            ref_dev = first_vpe.device  # type: ignore[attr-defined]
            ref_dt = first_vpe.dtype  # type: ignore[attr-defined]

        if self._base_hazard_vpes:
            all_names.extend(self._base_hazard_names)
            for vp_t in self._base_hazard_vpes:
                pe_parts.append(vp_t.to(ref_dev, ref_dt))  # type: ignore[attr-defined]

        for ko_name, (vp_t, _) in self._vp_locks.items():
            all_names.append(f"__vp__:{ko_name}")
            pe_parts.append(vp_t.to(ref_dev, ref_dt))  # type: ignore[attr-defined]

        if self._base_text_pe is not None and self._base_text_prompts:
            all_names.extend(self._base_text_prompts)
            pe_parts.append(self._base_text_pe)

        if pe_parts:
            combined_pe = torch.cat(pe_parts, dim=1) if len(pe_parts) > 1 else pe_parts[0]  # type: ignore[arg-type]
            self._prompts = all_names
            self._model.set_classes(all_names, combined_pe)
        else:
            self._prompts = []

    def is_visual_locked(self, ko_name: str) -> bool:
        return ko_name in self._vp_locks

    def unregister_visual_prompt(self, ko_name: str) -> bool:
        """Auto-unlock a Visual Prompt when Gemma-4 determines it locked onto a wrong/lookalike object."""
        with self._lock:
            if ko_name not in self._vp_locks:
                return False
            self._vp_locks.pop(ko_name, None)
            self._rebuild_fused_classes_locked()
            return True

    def clear_visual_prompts(self) -> None:
        with self._lock:
            if not self._vp_locks:
                return
            self._vp_locks.clear()
            self._rebuild_fused_classes_locked()

    def register_visual_prompt(
        self,
        ko_name: str,
        image_rgb: np.ndarray,
        norm_box: tuple[float, float, float, float],
        distinct_group: str = "general",
    ) -> bool:
        """Self-lock a Gemma-4-verified live object appearance into YOLOE's Visual Prompt table."""
        if not ko_name or not self._ensure_model() or self._model is None:
            return False
        if not hasattr(self._model, "get_text_pe"):
            return False
        ih, iw = image_rgb.shape[:2]
        if ih < 20 or iw < 20:
            return False
        x1, y1, x2, y2 = norm_box
        px1 = max(0.0, min(float(iw - 2), min(x1, x2) * iw))
        py1 = max(0.0, min(float(ih - 2), min(y1, y2) * ih))
        px2 = max(px1 + 8.0, min(float(iw), max(x1, x2) * iw))
        py2 = max(py1 + 8.0, min(float(ih), max(y1, y2) * ih))
        if (px2 - px1) < 10.0 or (py2 - py1) < 10.0:
            return False

        try:
            from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

            image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
            vp = {
                "bboxes": np.array([[px1, py1, px2, py2]], dtype=np.float32),
                "cls": np.array([0], dtype=np.int32),
            }
            with self._lock:
                self._model.predictor = None
                self._model.predict(image_bgr, visual_prompts=vp, predictor=YOLOEVPSegPredictor, verbose=False)
                vpe = self._model.predictor.get_vpe(image_bgr).clone()
                self._model.predictor = None
                self._vp_locks[ko_name] = (vpe, distinct_group)
                self._rebuild_fused_classes_locked()
            return True
        except Exception as exc:
            print(f"[YOLOEToolDetector] register_visual_prompt('{ko_name}') failed: {exc}")
            with self._lock:
                if self._model is not None:
                    self._model.predictor = None
            return False

    def detect_with_hands(
        self, image_rgb: np.ndarray
    ) -> tuple[list[ToolDetection], list[tuple[BBox, float, GestureType, list[tuple[float, float]]]]]:
        """Run single YOLOE-seg pass and split into (tool_detections, gloved_hands_with_gesture_and_contour)."""
        if not self._prompts or not self._ensure_model() or self._model is None:
            return [], []

        h, w = image_rgb.shape[:2]
        if h == 0 or w == 0:
            return [], []

        # Use a lower base conf for Gemma-4 VP-locked objects so motion blur / hand occlusion doesn't drop tracking!
        eff_conf = 0.13 if self.vp_only_mode else min(self.conf_threshold, 0.18)
        predict_kwargs = {
            "conf": eff_conf,
            "iou": self.iou_threshold,
            "verbose": False,
        }
        if self.device != "auto":
            predict_kwargs["device"] = self.device

        # Ultralytics accepts BGR or PIL; convert RGB -> BGR slice without cv2 dependency
        import time as _time

        now_t = _time.time()
        image_bgr = image_rgb[:, :, ::-1]
        with self._lock:
            results = self._model.predict(image_bgr, **predict_kwargs)
        detections: list[ToolDetection] = []
        glove_indices: list[int] = []
        glove_raw: list[tuple[BBox, float]] = []
        raw_hazards_by_id: dict[str, list[tuple[BBox, float, dict[str, object]]]] = {}

        if results:
            res = results[0]
            boxes = res.boxes
        else:
            res = None
            boxes = None

        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            names = res.names or {}

            for det_idx, ((x1, y1, x2, y2), conf, cls_id) in enumerate(zip(xyxy_arr, conf_arr, cls_arr)):
                label = str(names.get(int(cls_id), self._prompts[cls_id] if cls_id < len(self._prompts) else cls_id))
                bbox = BBox(
                    x1=max(0.0, min(1.0, float(x1) / w)),
                    y1=max(0.0, min(1.0, float(y1) / h)),
                    x2=max(0.0, min(1.0, float(x2) / w)),
                    y2=max(0.0, min(1.0, float(y2) / h)),
                )
                fconf = float(conf)

                # Separate visual-prompt physical hazards (e.g. soldering iron) from SOP tools!
                hz_spec = self._hazard_class_map.get(label)
                if hz_spec is not None:
                    min_hconf = float(hz_spec.get("min_conf", 0.28))  # type: ignore[arg-type]
                    if fconf >= min_hconf and bbox.area < 0.55:
                        zid = str(hz_spec.get("id", "hazard"))
                        raw_hazards_by_id.setdefault(zid, []).append((bbox, fconf, hz_spec))
                    continue

                lbl_lower = label.strip().lower()
                if lbl_lower in self._glove_prompt_set:
                    if fconf >= self.conf_threshold:
                        glove_indices.append(det_idx)
                        glove_raw.append((bbox, round(fconf, 4)))
                    continue

                if label.startswith("__vp__:"):
                    ko_vp = label.split("__vp__:", 1)[1]
                    vp_entry = self._vp_locks.get(ko_vp)
                    vp_group = vp_entry[1] if vp_entry else "general"
                    min_vp_conf = 0.13 if self.vp_only_mode else 0.18
                    if fconf < min_vp_conf or bbox.area > 0.65:
                        continue
                    detections.append(
                        ToolDetection(
                            prompt_label="__vp__",
                            ko_name=ko_vp,
                            distinct_group=vp_group,
                            bbox=bbox,
                            confidence=round(min(0.99, fconf + 0.12), 4),
                        )
                    )
                    continue

                spec = self._prompt_map.get(lbl_lower)
                ko_name = spec.ko_name if spec else label
                distinct_group = spec.distinct_group if spec else "general"
                # Allow 0.18 conf for compact electronics PCBs/breadboards while rejecting giant mat false boxes!
                is_small_elec = distinct_group in ("board_obj", "breadboard_obj", "sensor_obj")
                min_tconf = 0.18 if is_small_elec else self.conf_threshold
                if fconf < min_tconf:
                    continue
                if is_small_elec and bbox.area > 0.36:
                    continue

                detections.append(
                    ToolDetection(
                        prompt_label=label,
                        ko_name=ko_name,
                        distinct_group=distinct_group,
                        bbox=bbox,
                        confidence=round(fconf, 4),
                    )
                )

        # Merge overlapping visual-hazard detections (e.g. iron handle + stand) with 0.45s anti-flicker hold
        merged_hazards: list[dict[str, object]] = []
        seen_zids: set[str] = set()
        for zid, items in raw_hazards_by_id.items():
            seen_zids.add(zid)
            items.sort(key=lambda x: x[1], reverse=True)
            best_b, best_c, spec = items[0]
            ux1, uy1, ux2, uy2 = best_b.x1, best_b.y1, best_b.x2, best_b.y2
            for ob, _, _ in items[1:]:
                # Union nearby parts of the same soldering iron (handle + stand)
                pad_b = BBox(
                    x1=max(0.0, ux1 - 0.08), y1=max(0.0, uy1 - 0.08),
                    x2=min(1.0, ux2 + 0.08), y2=min(1.0, uy2 + 0.08),
                )
                if _bbox_iou(pad_b, ob) > 0.01:
                    ux1, uy1 = min(ux1, ob.x1), min(uy1, ob.y1)
                    ux2, uy2 = max(ux2, ob.x2), max(uy2, ob.y2)
            # Smooth gently against previous frame to eliminate jitter
            prev_h = self._hazard_hold_cache.get(zid)
            if prev_h is not None and (now_t - prev_h[0]) < 0.6:
                pb = prev_h[1]["bbox"]
                if isinstance(pb, list) and len(pb) == 4:
                    alpha = 0.65
                    ux1 = pb[0] * (1 - alpha) + ux1 * alpha
                    uy1 = pb[1] * (1 - alpha) + uy1 * alpha
                    ux2 = pb[2] * (1 - alpha) + ux2 * alpha
                    uy2 = pb[3] * (1 - alpha) + uy2 * alpha
            hz_obj: dict[str, object] = {
                "id": zid,
                "label": str(spec.get("label", "고온 인두기")),
                "bbox": [round(ux1, 4), round(uy1, 4), round(ux2, 4), round(uy2, 4)],
                "confidence": round(best_c, 3),
                "warn_margin": float(spec.get("warn_margin", 0.11)),  # type: ignore[arg-type]
                "warning_text": str(spec.get("warning_text", "주의! 인두기가 가까이 있어요. 화상에 조심해 주세요.")),
                "detected": True,
            }
            self._hazard_hold_cache[zid] = (now_t, hz_obj)
            merged_hazards.append(hz_obj)

        # Keep recently detected soldering iron for 0.45s if briefly occluded by an approaching hand
        for zid, (last_t, hz_obj) in list(self._hazard_hold_cache.items()):
            if zid not in seen_zids:
                if (now_t - last_t) <= 0.45:
                    merged_hazards.append(hz_obj)
                else:
                    self._hazard_hold_cache.pop(zid, None)
        self.last_hazards = merged_hazards

        if boxes is None or len(boxes) == 0:
            return detections, []

        # Group overlapping glove detections into distinct hands (supports 1 or 2 gloved hands)
        clusters: list[list[tuple[int, BBox, float]]] = []
        for det_idx, (bbox, conf) in sorted(
            zip(glove_indices, glove_raw), key=lambda item: item[1][1], reverse=True
        ):
            placed = False
            for cl in clusters:
                if any(_bbox_iou(bbox, other_b) > 0.20 for _, other_b, _ in cl):
                    cl.append((det_idx, bbox, conf))
                    placed = True
                    break
            if not placed:
                clusters.append([(det_idx, bbox, conf)])

        masks_obj = getattr(res, "masks", None)
        masks_np = None
        masks_xyn = None
        if clusters and masks_obj is not None:
            try:
                masks_np = masks_obj.data.cpu().numpy()
            except Exception:
                masks_np = None
            try:
                masks_xyn = masks_obj.xyn
            except Exception:
                masks_xyn = None

        glove_hands: list[tuple[BBox, float, GestureType, list[tuple[float, float]]]] = []
        for cl in clusters[:2]:
            best_conf = max(c for _, _, c in cl)
            ux1 = min(b.x1 for _, b, _ in cl)
            uy1 = min(b.y1 for _, b, _ in cl)
            ux2 = max(b.x2 for _, b, _ in cl)
            uy2 = max(b.y2 for _, b, _ in cl)
            ubox = BBox(x1=ux1, y1=uy1, x2=ux2, y2=uy2)

            cl_gesture = GestureType.NONE
            cl_contour: list[tuple[float, float]] = []
            if masks_np is not None:
                try:
                    sel = [masks_np[i] for i, _, _ in cl if i < len(masks_np)]
                    if sel:
                        union_mask = (np.max(np.stack(sel, axis=0), axis=0) > 0.35).astype(np.uint8)
                        cl_gesture = classify_glove_mask_thumb(union_mask)
                        # Prefer un-letterboxed normalized polygon from masks.xyn (pick largest polygon in cluster)
                        if masks_xyn is not None:
                            best_poly = None
                            best_len = 0
                            for i, _, _ in cl:
                                if i < len(masks_xyn) and masks_xyn[i] is not None and len(masks_xyn[i]) > best_len:
                                    best_poly = masks_xyn[i]
                                    best_len = len(masks_xyn[i])
                            if best_poly is not None and best_len >= 3:
                                cl_contour = _simplify_normalized_polygon(best_poly)
                        if not cl_contour:
                            cl_contour = extract_mask_contour(union_mask)
                except Exception:
                    cl_gesture = GestureType.NONE
                    cl_contour = []

            glove_hands.append((ubox, best_conf, cl_gesture, cl_contour))
        return detections, glove_hands

    def detect(self, image_rgb: np.ndarray) -> list[ToolDetection]:
        tools, _ = self.detect_with_hands(image_rgb)
        return tools
