"""Real-time zero-training AR object & mask tracker powered by SAM 2.1 Tiny.

Architecture:
  - Tier 2 VLM (Qwen3.6-35B-A3B-NVFP4) finds the semantic target box once on a clean frame.
  - Tier 1 SAM2ToolTracker registers that box into an independent per-object memory slot
    and tracks pixel-accurate masks + bounding boxes + simplified AR polygon contours at
    50-65 FPS (~500 MiB VRAM) across camera motion, tilt, blur, and tiny parts (e.g. 5mm LED,
    jumper wires, boards, drawers).

Key design choices over stock SAM2DynamicInteractivePredictor:
  1. Independent per-slot prompt memory: registering a new object on frame t never overwrites
     other active objects with absent (-32) memory entries.
  2. Bounded O(1) temporal memory ring (1 immutable VLM prompt anchor + up to 2 selective
     recent frames updated only when presence >= 0.85 and area ratio is sane), preventing
     occlusion memory poisoning and keeping latency & VRAM constant forever.
  3. Dynamic active-slot batching (batch = active objects, not max_obj_num) + direct
     un-letterboxed 256x256 mask-to-bbox/contour extraction (~0.2ms CPU postprocessing).
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any

import cv2
import numpy as np

from handlog.core.schemas import BBox, GestureType, SOPGraph, ToolDetection


def _extract_bbox_and_contour(
    mask_bin: np.ndarray,
    max_points: int = 32,
    min_area_ratio: float = 0.00018,
) -> tuple[BBox, list[tuple[float, float]], float] | None:
    """Convert an un-letterboxed binary mask (H, W) into normalized BBox, simplified polygon, and area ratio."""
    if mask_bin.ndim != 2 or mask_bin.size == 0:
        return None
    mh, mw = mask_bin.shape
    total_px = float(mh * mw)
    if total_px <= 0.0:
        return None

    m_u8 = mask_bin.astype(np.uint8)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    if num_l <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_comp_area = int(areas.max())
    if max_comp_area < 3:
        return None

    # Keep the primary component and any substantial secondary piece (e.g. split jumper wire / LED legs)
    keep_thresh = max(3, int(round(max_comp_area * 0.08)))
    keep_mask = np.zeros_like(m_u8)
    kept_area = 0
    for cid in range(1, num_l):
        a = int(stats[cid, cv2.CC_STAT_AREA])
        if a >= keep_thresh:
            keep_mask[labels == cid] = 1
            kept_area += a

    area_ratio = kept_area / total_px
    if area_ratio < min_area_ratio:
        return None

    ys, xs = np.where(keep_mask > 0)
    if len(ys) == 0:
        return None

    x1 = max(0.0, min(1.0, float(xs.min()) / mw))
    y1 = max(0.0, min(1.0, float(ys.min()) / mh))
    x2 = max(0.0, min(1.0, float(xs.max() + 1) / mw))
    y2 = max(0.0, min(1.0, float(ys.max() + 1) / mh))
    if (x2 - x1) < 0.006 or (y2 - y1) < 0.006:
        return None
    bbox = BBox(x1=round(x1, 4), y1=round(y1, 4), x2=round(x2, 4), y2=round(y2, 4))

    contour_pts: list[tuple[float, float]] = []
    cnts, _ = cv2.findContours(keep_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        largest = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(largest, True)
        if peri > 0:
            approx = cv2.approxPolyDP(largest, 0.008 * peri, True).reshape(-1, 2)
            if len(approx) < 3:
                approx = largest.reshape(-1, 2)
            if len(approx) > max_points:
                idx = np.linspace(0, len(approx) - 1, max_points, dtype=int)
                approx = approx[idx]
            contour_pts = [
                (round(max(0.0, min(1.0, float(px) / mw)), 4), round(max(0.0, min(1.0, float(py) / mh)), 4))
                for px, py in approx
            ]

    return bbox, contour_pts, area_ratio


@dataclass
class _SlotMeta:
    slot_id: int
    ko_name: str
    distinct_group: str
    prompt_area_ratio: float
    last_used_ts: float
    last_hit_ts: float


def _build_per_slot_predictor(
    model_name: str,
    imgsz: int,
    max_obj_num: int,
    max_recent_mem: int,
    device: str,
) -> Any:
    """Lazily build the CUDA/CPU PerSlotSAM2Predictor subclass only when needed at runtime."""
    import torch
    import torch.nn.functional as F
    from ultralytics.models.sam.predict import SAM2DynamicInteractivePredictor, SAM2VideoPredictor

    use_cuda = (device == "cuda") or (device == "auto" and torch.cuda.is_available())
    resolved_dev = "cuda" if use_cuda else (device if device != "auto" else "cpu")

    class _PerSlotSAM2Predictor(SAM2DynamicInteractivePredictor):
        def __init__(self) -> None:
            overrides: dict[str, Any] = {
                "model": model_name,
                "imgsz": imgsz,
                "verbose": False,
                "device": resolved_dev,
            }
            if use_cuda:
                overrides["quantize"] = 16
            super().__init__(overrides=overrides, max_obj_num=max_obj_num)
            self.max_recent_mem = max_recent_mem
            self._slot_prompt_mem: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            self._slot_recent_mem: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
            self._slot_prompt_area: dict[int, float] = {}
            sz = self.args.imgsz
            self.imgsz = (int(sz), int(sz)) if isinstance(sz, int) else (int(sz[0]), int(sz[1]))
            self.setup_model()

        def _crop_valid_mask(self, low_res_mask_2d: np.ndarray, src_shape: tuple[int, int]) -> np.ndarray:
            """Un-letterbox a top-left-aligned (center=False) low-res mask (Hm, Wm) to valid image region."""
            oh, ow = src_shape
            ih, iw = self.imgsz
            mh, mw = low_res_mask_2d.shape
            gain = min(ih / max(1, oh), iw / max(1, ow))
            vh = max(1, min(mh, int(round(round(oh * gain) * mh / ih))))
            vw = max(1, min(mw, int(round(round(ow * gain) * mw / iw))))
            return low_res_mask_2d[:vh, :vw]

        def register_slot_box(
            self,
            image_bgr: np.ndarray,
            obj_id: int,
            xyxy: list[float],
        ) -> tuple[np.ndarray, float]:
            assert 0 <= obj_id < self._max_obj_num
            im = self.preprocess([image_bgr])
            self.imgsz = tuple(im.shape[-2:])
            src_shape = (int(image_bgr.shape[0]), int(image_bgr.shape[1]))
            with torch.inference_mode():
                # Extract backbone features with batch=1 for fast single-slot registration
                vis_feats, vis_pos_embed, feat_sizes = SAM2VideoPredictor.get_im_features(self, im, batch=1)
                self.high_res_features = [
                    feat.permute(1, 2, 0).view(*feat.shape[1:], *feat_size)
                    for feat, feat_size in zip(vis_feats[:-1], feat_sizes[:-1])
                ]
                self.vision_feats = vis_feats
                self.vision_pos_embeds = vis_pos_embed
                self.feat_sizes = feat_sizes

                points, labels, _ = self._prepare_prompts(
                    dst_shape=self.imgsz,
                    src_shape=src_shape,
                    bboxes=[xyxy],
                )
                obj_idx = self._obj_id_to_idx(int(obj_id))
                # Conditioning pass without prior memory
                pix_feat = (self.vision_feats[-1] + self.model.no_mem_embed).permute(1, 2, 0).view(
                    1,
                    self.model.memory_attention.d_model,
                    *self.feat_sizes[-1],
                )
                _, _, _, low_res_mask, _, _, score_logit = self.model._forward_sam_heads(
                    backbone_features=pix_feat,
                    point_inputs={"point_coords": points[[0]], "point_labels": labels[[0]]},
                    mask_inputs=None,
                    multimask_output=False,
                    high_res_features=self.high_res_features,
                )
                high_res = F.interpolate(
                    low_res_mask.to(self.device),
                    size=self.imgsz,
                    mode="bilinear",
                    align_corners=False,
                )
                maskmem_features, maskmem_pos_enc = self.model._encode_new_memory(
                    current_vision_feats=self.vision_feats,
                    feat_sizes=self.feat_sizes,
                    pred_masks_high_res=high_res,
                    object_score_logits=score_logit,
                    is_mask_from_pts=True,
                )
                self._slot_prompt_mem[obj_idx] = (maskmem_features, maskmem_pos_enc[-1])
                self._slot_recent_mem[obj_idx] = []
                self.obj_idx_set.add(obj_idx)

                raw_bin = (low_res_mask[0, 0].float() > self.model.mask_threshold).cpu().numpy()
                valid_bin = self._crop_valid_mask(raw_bin, src_shape)
                area_ratio = float(valid_bin.mean()) if valid_bin.size else 0.0
                self._slot_prompt_area[obj_idx] = max(1e-5, area_ratio)
                score = float(torch.sigmoid(score_logit[0, 0]).item())
                return valid_bin, score

        def remove_slot(self, obj_id: int) -> None:
            obj_idx = self._obj_id_to_idx(int(obj_id))
            self.obj_idx_set.discard(obj_idx)
            self._slot_prompt_mem.pop(obj_idx, None)
            self._slot_recent_mem.pop(obj_idx, None)
            self._slot_prompt_area.pop(obj_idx, None)

        def clear_all_slots(self) -> None:
            self.obj_idx_set.clear()
            self._slot_prompt_mem.clear()
            self._slot_recent_mem.clear()
            self._slot_prompt_area.clear()

        def _assemble_memory(self, active: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
            n_recent = max((len(self._slot_recent_mem.get(idx, [])) for idx in active), default=0)
            to_cat_mem, to_cat_pos = [], []

            p_mems = [self._slot_prompt_mem[idx][0] for idx in active]
            p_poss = [self._slot_prompt_mem[idx][1] for idx in active]
            pm = torch.cat(p_mems, dim=0).flatten(2).permute(2, 0, 1)
            pp = torch.cat(p_poss, dim=0).flatten(2).permute(2, 0, 1)
            pp = pp + self.model.maskmem_tpos_enc[self.model.num_maskmem - 1]
            to_cat_mem.append(pm)
            to_cat_pos.append(pp)

            for r_i in range(n_recent):
                r_mems, r_poss = [], []
                for idx in active:
                    rec = self._slot_recent_mem.get(idx, [])
                    if r_i < len(rec):
                        r_mems.append(rec[r_i][0])
                        r_poss.append(rec[r_i][1])
                    else:
                        r_mems.append(self._slot_prompt_mem[idx][0])
                        r_poss.append(self._slot_prompt_mem[idx][1])
                rm = torch.cat(r_mems, dim=0).flatten(2).permute(2, 0, 1)
                rp = torch.cat(r_poss, dim=0).flatten(2).permute(2, 0, 1)
                tpos_idx = max(0, self.model.num_maskmem - 2 - r_i)
                rp = rp + self.model.maskmem_tpos_enc[tpos_idx]
                to_cat_mem.append(rm)
                to_cat_pos.append(rp)

            return torch.cat(to_cat_mem, dim=0), torch.cat(to_cat_pos, dim=0)

        def track_frame(
            self,
            image_bgr: np.ndarray,
            update_recent: bool = False,
            recent_min_score: float = 0.85,
        ) -> dict[int, tuple[np.ndarray, float]]:
            active = sorted(self.obj_idx_set)
            if not active:
                return {}
            im = self.preprocess([image_bgr])
            self.imgsz = tuple(im.shape[-2:])
            src_shape = (int(image_bgr.shape[0]), int(image_bgr.shape[1]))
            n_act = len(active)
            with torch.inference_mode():
                vis_feats, vis_pos_embed, feat_sizes = SAM2VideoPredictor.get_im_features(self, im, batch=n_act)
                self.high_res_features = [
                    feat.permute(1, 2, 0).view(*feat.shape[1:], *feat_size)
                    for feat, feat_size in zip(vis_feats[:-1], feat_sizes[:-1])
                ]
                self.vision_feats = vis_feats
                self.vision_pos_embeds = vis_pos_embed
                self.feat_sizes = feat_sizes

                memory, memory_pos_embed = self._assemble_memory(active)
                pix_feat_with_mem = self.model.memory_attention(
                    curr=self.vision_feats[-1:],
                    curr_pos=self.vision_pos_embeds[-1:],
                    memory=memory,
                    memory_pos=memory_pos_embed,
                    num_obj_ptr_tokens=0,
                )
                pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).view(
                    n_act,
                    self.model.memory_attention.d_model,
                    *self.feat_sizes[-1],
                )
                _, _, _, low_res_masks, high_res_masks, _, object_score_logits = self.model._forward_sam_heads(
                    backbone_features=pix_feat_with_mem,
                    point_inputs=None,
                    mask_inputs=None,
                    multimask_output=False,
                    high_res_features=self.high_res_features,
                )
                scores_t = torch.sigmoid(object_score_logits.squeeze(-1))

                # Apply non-overlapping constraint so adjacent touching parts stay cleanly separated
                lr_masks = low_res_masks.float()
                if self.non_overlap_masks and n_act > 1:
                    lr_masks = self.model._apply_non_overlapping_constraints(lr_masks)
                masks_bin_np = (lr_masks.squeeze(1) > self.model.mask_threshold).cpu().numpy()
                scores_np = scores_t.cpu().numpy()

                out: dict[int, tuple[np.ndarray, float]] = {}
                valid_areas: dict[int, float] = {}
                for local_i, slot_idx in enumerate(active):
                    valid_bin = self._crop_valid_mask(masks_bin_np[local_i], src_shape)
                    sc = float(scores_np[local_i])
                    out[slot_idx] = (valid_bin, sc)
                    valid_areas[slot_idx] = float(valid_bin.mean()) if valid_bin.size else 0.0

                # Selective anti-poisoning temporal memory refresh
                if update_recent and self.max_recent_mem > 0:
                    eligible: list[int] = []
                    for local_i, slot_idx in enumerate(active):
                        sc = float(scores_np[local_i])
                        p_area = self._slot_prompt_area.get(slot_idx, 1e-5)
                        cur_area = valid_areas[slot_idx]
                        if sc >= recent_min_score and (0.35 * p_area) <= cur_area <= (2.6 * p_area):
                            eligible.append(local_i)
                    if eligible:
                        hr_mem = (
                            self.model._apply_non_overlapping_constraints(high_res_masks)
                            if self.model.non_overlap_masks_for_mem_enc and n_act > 1
                            else high_res_masks
                        )
                        mem_f, mem_p = self.model._encode_new_memory(
                            current_vision_feats=self.vision_feats,
                            feat_sizes=self.feat_sizes,
                            pred_masks_high_res=hr_mem,
                            object_score_logits=object_score_logits,
                            is_mask_from_pts=False,
                        )
                        for local_i in eligible:
                            slot_idx = active[local_i]
                            rec = self._slot_recent_mem.setdefault(slot_idx, [])
                            rec.append((mem_f[local_i : local_i + 1], mem_p[-1][local_i : local_i + 1]))
                            if len(rec) > self.max_recent_mem:
                                rec.pop(0)

                return out

    return _PerSlotSAM2Predictor()


class SAM2ToolTracker:
    """Drop-in replacement for YOLOEToolDetector in Unified mode using SAM 2.1 Tiny.

    Tracks Qwen3.6-verified target objects with pixel-accurate masks & smooth AR polygon contours.
    """

    def __init__(
        self,
        model_name: str = "sam2.1_t.pt",
        imgsz: int = 1024,
        max_obj_num: int = 6,
        max_recent_mem: int = 2,
        recent_update_interval: int = 10,
        conf_threshold: float = 0.30,
        stale_unlock_sec: float = 4.5,
        device: str = "auto",
        predictor: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.imgsz = int(imgsz)
        self.max_obj_num = max(1, int(max_obj_num))
        self.max_recent_mem = max(0, int(max_recent_mem))
        self.recent_update_interval = max(1, int(recent_update_interval))
        self.conf_threshold = float(conf_threshold)
        self.stale_unlock_sec = float(stale_unlock_sec)
        self.device = device
        self.vp_only_mode = True
        self.last_hazards: list[dict[str, object]] = []

        self._predictor: Any | None = predictor
        self._available: bool | None = True if predictor is not None else None
        self._lock = threading.Lock()
        self._frame_counter: int = 0

        # Active slot tables
        self._ko_to_slot: dict[str, _SlotMeta] = {}
        self._slot_to_ko: dict[int, str] = {}

    def _ensure_predictor(self) -> bool:
        if self._available is False:
            return False
        if self._predictor is not None:
            return True
        try:
            self._predictor = _build_per_slot_predictor(
                model_name=self.model_name,
                imgsz=self.imgsz,
                max_obj_num=self.max_obj_num,
                max_recent_mem=self.max_recent_mem,
                device=self.device,
            )
            self._available = True
            return True
        except Exception as exc:
            print(f"[SAM2ToolTracker] Failed to load '{self.model_name}': {exc}")
            self._available = False
            return False

    def warmup(self) -> bool:
        """Pre-load SAM 2.1 weights in background so the first object lock has zero stall."""
        with self._lock:
            return self._ensure_predictor()

    def configure_for_sop(self, sop: SOPGraph) -> None:
        """Reset tracked slots when switching SOPs."""
        self.clear_visual_prompts()

    def is_visual_locked(self, ko_name: str) -> bool:
        with self._lock:
            meta = self._ko_to_slot.get(ko_name)
            if meta is None:
                return False
            # Auto-report unlocked if SAM2 lost the object for > stale_unlock_sec so VLM can re-seed its new pose
            if self.stale_unlock_sec > 0 and (time.monotonic() - meta.last_hit_ts) > self.stale_unlock_sec:
                return False
            return True

    def unregister_visual_prompt(self, ko_name: str) -> bool:
        with self._lock:
            meta = self._ko_to_slot.pop(ko_name, None)
            if meta is None:
                return False
            self._slot_to_ko.pop(meta.slot_id, None)
            if self._predictor is not None:
                self._predictor.remove_slot(meta.slot_id)
            return True

    def clear_visual_prompts(self) -> None:
        with self._lock:
            self._ko_to_slot.clear()
            self._slot_to_ko.clear()
            self._frame_counter = 0
            if self._predictor is not None:
                self._predictor.clear_all_slots()

    def _alloc_slot_locked(self, ko_name: str) -> int:
        existing = self._ko_to_slot.get(ko_name)
        if existing is not None:
            return existing.slot_id
        for sid in range(self.max_obj_num):
            if sid not in self._slot_to_ko:
                return sid
        # All slots occupied: evict least-recently-used slot cleanly
        lru_meta = min(self._ko_to_slot.values(), key=lambda m: m.last_used_ts)
        self._ko_to_slot.pop(lru_meta.ko_name, None)
        self._slot_to_ko.pop(lru_meta.slot_id, None)
        if self._predictor is not None:
            self._predictor.remove_slot(lru_meta.slot_id)
        return lru_meta.slot_id

    def register_visual_prompt(
        self,
        ko_name: str,
        image_rgb: np.ndarray,
        norm_box: tuple[float, float, float, float],
        distinct_group: str = "general",
    ) -> bool:
        """Lock a VLM-verified object box into a dedicated SAM 2.1 memory slot."""
        if not ko_name or image_rgb is None or image_rgb.ndim != 3:
            return False
        ih, iw = image_rgb.shape[:2]
        if ih < 20 or iw < 20:
            return False

        x1, y1, x2, y2 = norm_box
        px1 = max(0.0, min(float(iw - 2), min(x1, x2) * iw))
        py1 = max(0.0, min(float(ih - 2), min(y1, y2) * ih))
        px2 = max(px1 + 6.0, min(float(iw), max(x1, x2) * iw))
        py2 = max(py1 + 6.0, min(float(ih), max(y1, y2) * ih))
        if (px2 - px1) < 6.0 or (py2 - py1) < 6.0:
            return False

        image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
        with self._lock:
            if not self._ensure_predictor() or self._predictor is None:
                return False
            slot_id = self._alloc_slot_locked(ko_name)
            try:
                valid_mask, score = self._predictor.register_slot_box(image_bgr, slot_id, [px1, py1, px2, py2])
            except Exception as exc:
                print(f"[SAM2ToolTracker] register_visual_prompt('{ko_name}') failed: {exc}")
                return False

            area_ratio = float(valid_mask.mean()) if valid_mask.size else 0.0
            if area_ratio < 0.00012:
                self._predictor.remove_slot(slot_id)
                return False

            now_t = time.monotonic()
            self._ko_to_slot[ko_name] = _SlotMeta(
                slot_id=slot_id,
                ko_name=ko_name,
                distinct_group=distinct_group,
                prompt_area_ratio=area_ratio,
                last_used_ts=now_t,
                last_hit_ts=now_t,
            )
            self._slot_to_ko[slot_id] = ko_name
            return True

    def detect(self, image_rgb: np.ndarray) -> list[ToolDetection]:
        """Track all currently registered objects in one batched GPU forward pass."""
        if image_rgb is None or image_rgb.ndim != 3:
            return []
        with self._lock:
            if not self._ko_to_slot or self._predictor is None:
                return []
            self._frame_counter += 1
            do_recent = (self._frame_counter % self.recent_update_interval) == 0
            image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
            try:
                raw_out = self._predictor.track_frame(image_bgr, update_recent=do_recent)
            except Exception as exc:
                print(f"[SAM2ToolTracker] track_frame failed: {exc}")
                return []

            now_t = time.monotonic()
            detections: list[ToolDetection] = []
            for slot_id, (mask_bin, score) in raw_out.items():
                ko_name = self._slot_to_ko.get(slot_id)
                if not ko_name:
                    continue
                meta = self._ko_to_slot.get(ko_name)
                if meta is None:
                    continue
                if score < self.conf_threshold:
                    continue
                parsed = _extract_bbox_and_contour(mask_bin, max_points=32)
                if parsed is None:
                    continue
                bbox, contour, area_ratio = parsed
                # Reject catastrophic full-screen mask bleed (e.g. > 68% of frame)
                if area_ratio > 0.68 or bbox.area > 0.72:
                    continue
                meta.last_hit_ts = now_t
                meta.last_used_ts = now_t
                detections.append(
                    ToolDetection(
                        prompt_label="__sam2__",
                        ko_name=ko_name,
                        distinct_group=meta.distinct_group,
                        bbox=bbox,
                        confidence=round(min(0.99, float(score)), 4),
                        contour=contour,
                    )
                )
            return detections

    def detect_with_hands(
        self, image_rgb: np.ndarray
    ) -> tuple[list[ToolDetection], list[tuple[BBox, float, GestureType, list[tuple[float, float]]]]]:
        return self.detect(image_rgb), []
