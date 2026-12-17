"""PrISM-Tracker-inspired SOP DAG Viterbi/HMM step belief tracker with omission detection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from handlog.core.schemas import (
    FramePerception,
    GestureType,
    RecordedMetric,
    SOPGraph,
    SOPStep,
    StepTiming,
    StepTrackerState,
    VLMVerificationResult,
    VoiceEvent,
    VoiceIntent,
)


@dataclass
class PendingQuestion:
    question_type: str  # "step_confirm" | "value_diff" | "omission"
    step_id: str
    created_ts: float
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrackerTickResult:
    state: StepTrackerState
    transitioned_from: str | None = None
    transitioned_to: str | None = None
    newly_suspected_omissions: list[str] = field(default_factory=list)
    missing_metrics_on_exit: list[tuple[str, str]] = field(default_factory=list)  # (step_id, metric_label)
    recorded_metric: RecordedMetric | None = None
    value_diff_alert: RecordedMetric | None = None
    wrong_tool_detected: tuple[str, str] | None = None  # (held_tool, expected_tool)
    user_confirmed_action: str | None = None


class SOPViterbiTracker:
    """Maintains normalized belief P(s_t) and per-step completion confidence over an SOP DAG."""

    def __init__(
        self,
        sop: SOPGraph,
        tool_weight: float = 2.2,
        zone_weight: float = 1.2,
        voice_weight: float = 3.0,
        vlm_weight: float = 4.0,
        stay_prob: float = 0.78,
        advance_prob: float = 0.16,
        skip_prob: float = 0.04,
        back_prob: float = 0.02,
        high_conf_threshold: float = 0.78,
        low_conf_threshold: float = 0.48,
        completion_threshold: float = 0.65,
        stale_response_sec: float = 12.0,
        min_dwell_sec: float = 2.0,
    ) -> None:
        self.sop = sop
        self.tool_weight = tool_weight
        self.zone_weight = zone_weight
        self.voice_weight = voice_weight
        self.vlm_weight = vlm_weight
        self.high_conf_threshold = high_conf_threshold
        self.low_conf_threshold = low_conf_threshold
        self.completion_threshold = completion_threshold
        self.stale_response_sec = stale_response_sec
        self.min_dwell_sec = min_dwell_sec

        self.step_ids = [s.id for s in sop.steps]
        self.n_steps = len(self.step_ids)
        self._id_to_idx = {sid: idx for idx, sid in enumerate(self.step_ids)}
        self._transition = self._build_transition_matrix(stay_prob, advance_prob, skip_prob, back_prob)

        # Initial belief strongly centered on step 0
        self._belief = np.zeros(max(1, self.n_steps), dtype=np.float64)
        if self.n_steps > 0:
            self._belief[0] = 0.85
            if self.n_steps > 1:
                self._belief[1:] = 0.15 / (self.n_steps - 1)
            else:
                self._belief[0] = 1.0

        self.pending_question: PendingQuestion | None = None
        self._reported_omissions: set[str] = set()
        self._last_frame_ts: float | None = None
        self._last_thumb_advance_ts: float = -1e9
        self._active_work_sec_in_step: dict[str, float] = {sid: 0.0 for sid in self.step_ids}

        first_id = self.step_ids[0] if self.step_ids else None
        self.state = StepTrackerState(
            ts=0.0,
            current_step_id=first_id,
            current_step_confidence=float(self._belief[0]) if self.n_steps else 0.0,
            step_probabilities={sid: round(float(self._belief[i]), 4) for i, sid in enumerate(self.step_ids)},
            completion_confidences={sid: 0.0 for sid in self.step_ids},
            completed_steps=[],
            active_omission_suspects=[],
            step_timings={first_id: StepTiming(step_id=first_id, started_ts=0.0)} if first_id else {},
            epoch=0,
        )

    def _build_transition_matrix(
        self,
        stay_prob: float,
        advance_prob: float,
        skip_prob: float,
        back_prob: float,
    ) -> np.ndarray:
        n = max(1, self.n_steps)
        T = np.full((n, n), 1e-4, dtype=np.float64)
        for i in range(n):
            T[i, i] = stay_prob
            if i + 1 < n:
                T[i, i + 1] = advance_prob
            if i + 2 < n:
                T[i, i + 2] = skip_prob
            if i - 1 >= 0:
                T[i, i - 1] = back_prob
            # Also add DAG prerequisite edges
            if i < self.n_steps:
                src_id = self.step_ids[i]
                for j, step in enumerate(self.sop.steps):
                    if src_id in step.prerequisites and j > i:
                        T[i, j] = max(T[i, j], advance_prob)
            T[i] /= T[i].sum()
        return T

    @property
    def current_step(self) -> SOPStep | None:
        if self.state.current_step_id is None:
            return None
        return self.sop.get_step(self.state.current_step_id)

    def active_work_sec(self, step_id: str | None = None) -> float:
        sid = step_id or self.state.current_step_id
        if sid is None:
            return 0.0
        return self._active_work_sec_in_step.get(sid, 0.0)

    def _sync_state_probs(
        self, ts: float, force_allow_transition: bool = False
    ) -> tuple[str | None, str | None, list[str], list[tuple[str, str]]]:
        self.state.ts = ts
        if self.n_steps == 0:
            return None, None, [], []

        self.state.step_probabilities = {
            sid: round(float(self._belief[i]), 4) for i, sid in enumerate(self.step_ids)
        }
        best_idx = int(np.argmax(self._belief))
        best_id = self.step_ids[best_idx]
        best_conf = float(self._belief[best_idx])

        prev_id = self.state.current_step_id
        # Require minimal hysteresis before switching step automatically
        if prev_id is None:
            self.state.current_step_id = best_id
            self.state.current_step_confidence = round(best_conf, 4)
            self.state.step_timings[best_id] = StepTiming(step_id=best_id, started_ts=ts)
            return None, best_id, [], []

        prev_idx = self._id_to_idx[prev_id]
        prev_prob = float(self._belief[prev_idx])

        transitioned_from: str | None = None
        transitioned_to: str | None = None
        newly_suspected_omissions: list[str] = []
        missing_metrics_on_exit: list[tuple[str, str]] = []

        # Anti-oscillation guard: enforce min dwell time & stricter hysteresis on backward jumps
        cur_timing = self.state.step_timings.get(prev_id)
        if cur_timing is not None and cur_timing.started_ts == 0.0 and ts > 0:
            cur_timing.started_ts = ts
        dwell_sec = (ts - cur_timing.started_ts) if (cur_timing and cur_timing.started_ts > 0) else self.min_dwell_sec

        is_backward = best_idx < prev_idx
        margin_needed = 0.35 if is_backward else 0.16
        conf_needed = 0.72 if is_backward else self.low_conf_threshold
        dwell_ok = force_allow_transition or dwell_sec >= self.min_dwell_sec
        backward_allowed = force_allow_transition or (
            not is_backward or (best_id not in self.state.completed_steps)
        )

        if (
            best_id != prev_id
            and dwell_ok
            and backward_allowed
            and (best_conf - prev_prob) >= margin_needed
            and best_conf >= conf_needed
        ):
            transitioned_from = prev_id
            transitioned_to = best_id
            self.state.current_step_id = best_id
            self.state.current_step_confidence = round(best_conf, 4)
            self.state.epoch += 1

            # Close timing on exited step & open timing on entered step
            if prev_id in self.state.step_timings and self.state.step_timings[prev_id].ended_ts is None:
                self.state.step_timings[prev_id].ended_ts = ts
            elif prev_id not in self.state.step_timings:
                self.state.step_timings[prev_id] = StepTiming(step_id=prev_id, started_ts=ts, ended_ts=ts)
            if best_id not in self.state.step_timings:
                self.state.step_timings[best_id] = StepTiming(step_id=best_id, started_ts=ts)

            # Check missing required metrics on exited step
            exited_step = self.sop.get_step(prev_id)
            if exited_step:
                recorded_keys = {m.key for m in self.state.recorded_metrics if m.step_id == prev_id}
                for req in exited_step.required_metrics:
                    if req.key not in recorded_keys:
                        missing_metrics_on_exit.append((prev_id, req.label))

            # Check completion / omission for steps preceding best_idx
            for k_idx in range(best_idx):
                k_id = self.step_ids[k_idx]
                comp_conf = self.state.completion_confidences.get(k_id, 0.0)
                if comp_conf >= self.completion_threshold:
                    if k_id not in self.state.completed_steps:
                        self.state.completed_steps.append(k_id)
                elif k_id not in self.state.completed_steps and k_id not in self._reported_omissions:
                    self._reported_omissions.add(k_id)
                    newly_suspected_omissions.append(k_id)
                    if k_id not in self.state.active_omission_suspects:
                        self.state.active_omission_suspects.append(k_id)
        else:
            self.state.current_step_confidence = round(prev_prob, 4)
            if prev_id in self.state.step_timings and self.state.step_timings[prev_id].started_ts == 0.0 and ts > 0:
                self.state.step_timings[prev_id].started_ts = ts

        return transitioned_from, transitioned_to, newly_suspected_omissions, missing_metrics_on_exit

    def _check_strict_step_condition(self, cur: SOPStep, cur_idx: int, perception: FramePerception) -> bool:
        """Evaluate exact physical condition of the current step in strict sequential mode."""
        # Case A: Flanking placement check (e.g., place phone & cup on opposite sides of mouse and release)
        if cur.placement_anchor:
            anchor_name = cur.placement_anchor
            prior_names: list[str] = []
            for prev_step in self.sop.steps[:cur_idx]:
                for t in prev_step.target_tools:
                    if t.ko_name != anchor_name and t.ko_name not in prior_names:
                        prior_names.append(t.ko_name)

            # Highest-confidence visible box per tool
            best_det: dict[str, Any] = {}
            for t in perception.tools:
                if t.bbox.area < 0.0015:
                    continue
                if t.ko_name not in best_det or t.confidence > best_det[t.ko_name].confidence:
                    best_det[t.ko_name] = t

            anchor_det = best_det.get(anchor_name)
            if anchor_det is None or len(prior_names) < 2:
                return False
            # Prior objects must be visible on desk AND placed down (not lifted anymore)
            lifted_set = set(perception.lifted_tools)
            if any(pn not in best_det or pn in lifted_set for pn in prior_names[:2]):
                return False
            d1 = best_det[prior_names[0]].bbox.cx - anchor_det.bbox.cx
            d2 = best_det[prior_names[1]].bbox.cx - anchor_det.bbox.cx
            # Opposite sides of anchor with clear horizontal separation
            return (d1 * d2) < 0 and abs(d1) >= 0.05 and abs(d2) >= 0.05

        # Case B: Target tool hold / lift / bench placement (with optional Left/Right hand constraint)
        cur_tool_names = {t.ko_name for t in cur.target_tools}
        if not cur_tool_names:
            return bool(perception.hands)

        if cur.require_lift:
            candidates = set(perception.lifted_tools) & cur_tool_names
        elif cur.phase == "bench" and not cur.manual_confirm_complete:
            # Bench board-placement step (e.g., Step 3): target modules placed visible on mat (away from drawer)
            if perception.drawer_visible:
                return False
            vis_names = {t.ko_name for t in perception.tools}
            candidates = (vis_names | set(perception.held_tools)) & cur_tool_names
        elif cur.manual_confirm_complete:
            # Delicate assembly/wiring step: show active work whenever hands or tools are active on bench
            if perception.drawer_visible:
                return False
            vis_names = {t.ko_name for t in perception.tools}
            return bool(perception.hands) or bool((vis_names | set(perception.held_tools)) & cur_tool_names)
        else:
            candidates = set(perception.held_tools) & cur_tool_names

        if not candidates:
            return False

        if cur.required_hand:
            req_side = cur.required_hand.strip().lower()
            cur_comp = self.state.completion_confidences.get(cur.id, 0.0)
            for name in candidates:
                side = perception.held_by_hand.get(name)
                if side is not None:
                    if side.strip().lower() == req_side:
                        return True
                elif cur_comp >= 0.15:
                    # Allow brief hand occlusion behind lifted cup/phone once correct hand started lifting
                    return True
            return False
        return True

    def _update_frame_strict_sequential(
        self,
        perception: FramePerception,
        dt: float,
        confirmed_action: str | None,
    ) -> TrackerTickResult:
        """Strictly sequential 1 -> 2 -> 3 checker: only checks current step until it hits 100%."""
        cur = self.current_step
        if cur is None:
            return TrackerTickResult(state=self.state, user_confirmed_action=confirmed_action)

        cur_idx = self._id_to_idx[cur.id]
        self.state.ts = perception.ts
        if cur.id in self.state.step_timings and self.state.step_timings[cur.id].started_ts == 0.0 and perception.ts > 0:
            self.state.step_timings[cur.id].started_ts = perception.ts

        # Keep belief strictly pinned to current step so future steps never jump ahead
        self._belief = np.zeros(self.n_steps, dtype=np.float64)
        self._belief[cur_idx] = 1.0
        self.state.step_probabilities = {sid: round(float(self._belief[i]), 4) for i, sid in enumerate(self.step_ids)}
        self.state.current_step_confidence = 1.0

        # If final step is already completed, keep everything cleanly at 100%
        if cur.id in self.state.completed_steps:
            return TrackerTickResult(state=self.state, user_confirmed_action=confirmed_action)

        # Allow Thumbs-Up gesture to cleanly confirm & advance drawer or manual-confirm assembly steps
        # Never allow THUMB_UP to skip drawer steps (pinching a drawer lip triggers false THUMB_UP!)
        thumb_advance = (
            confirmed_action is None
            and perception.confirmed_gesture == GestureType.THUMB_UP
            and cur.manual_confirm_complete
            and cur.phase != "drawer"
            and (perception.ts - self._last_thumb_advance_ts) >= 2.5
        )
        if thumb_advance:
            self._last_thumb_advance_ts = perception.ts
            self.state.completion_confidences[cur.id] = 1.0
            confirmed_action = f"thumb_step_done:{cur.id}"
        elif cur.phase == "drawer" and cur.target_drawer_ids:
            # Multi-slot drawer pickup: progress = fraction of target drawers picked (auto-advances at 100%)
            picked_set = set(perception.picked_drawers)
            picked_cnt = sum(1 for sid in cur.target_drawer_ids if sid in picked_set)
            frac = picked_cnt / max(1, len(cur.target_drawer_ids))
            cur_comp = self.state.completion_confidences.get(cur.id, 0.0)
            self.state.completion_confidences[cur.id] = round(max(cur_comp, frac), 4)
        else:
            satisfied = self._check_strict_step_condition(cur, cur_idx, perception)
            cur_comp = self.state.completion_confidences.get(cur.id, 0.0)
            if cur.manual_confirm_complete:
                # Never auto-skip delicate wiring steps; climb smoothly to 85% while working, finish on voice/👍/VLM
                if satisfied:
                    self._active_work_sec_in_step[cur.id] += dt
                    new_comp = min(0.85, cur_comp + dt * 0.08)
                    self.state.completion_confidences[cur.id] = round(new_comp, 4)
            elif cur.vlm_verify_complete:
                # Tier 1 object detection tracks progress up to 82%, then Tier 2 VLM verifies actual placement!
                target_names = [t.ko_name for t in cur.target_tools]
                visible_names = {t.ko_name for t in perception.tools}
                lifted_set = set(perception.lifted_tools)
                resting_cnt = sum(1 for n in target_names if n in visible_names and n not in lifted_set)
                if not perception.drawer_visible and resting_cnt > 0:
                    self._active_work_sec_in_step[cur.id] += dt
                    cap = 0.82 if resting_cnt >= len(target_names) else 0.48
                    new_comp = min(cap, cur_comp + dt * 0.35)
                    self.state.completion_confidences[cur.id] = round(new_comp, 4)
                else:
                    self.state.completion_confidences[cur.id] = round(max(0.0, cur_comp - dt * 0.20), 4)
            elif satisfied:
                self._active_work_sec_in_step[cur.id] += dt
                # ~1.5s of clearly holding/placing smoothly reaches 100% (1.0)
                new_comp = min(1.0, cur_comp + dt * 0.65)
                self.state.completion_confidences[cur.id] = round(new_comp, 4)
            else:
                # Gently decay uncompleted partial progress so transient glitches never add up
                self.state.completion_confidences[cur.id] = round(max(0.0, cur_comp - dt * 0.15), 4)

        transitioned_from: str | None = None
        transitioned_to: str | None = None
        if self.state.completion_confidences[cur.id] >= 1.0:
            self.state.completion_confidences[cur.id] = 1.0
            if cur.id not in self.state.completed_steps:
                self.state.completed_steps.append(cur.id)
            if cur.id in self.state.step_timings and self.state.step_timings[cur.id].ended_ts is None:
                self.state.step_timings[cur.id].ended_ts = perception.ts
            if cur_idx + 1 < self.n_steps:
                next_id = self.step_ids[cur_idx + 1]
                transitioned_from = cur.id
                transitioned_to = next_id
                self.state.current_step_id = next_id
                self.state.epoch += 1
                self._belief = np.zeros(self.n_steps, dtype=np.float64)
                self._belief[cur_idx + 1] = 1.0
                self.state.step_probabilities = {
                    sid: round(float(self._belief[i]), 4) for i, sid in enumerate(self.step_ids)
                }
                self.state.step_timings[next_id] = StepTiming(step_id=next_id, started_ts=perception.ts)

        return TrackerTickResult(
            state=self.state,
            transitioned_from=transitioned_from,
            transitioned_to=transitioned_to,
            user_confirmed_action=confirmed_action,
        )

    def complete_current_step_by_vlm(self, step_id: str, ts: float) -> TrackerTickResult:
        """Confirm and advance the current strict-sequential step after Tier 2 VLM verifies completion."""
        cur = self.current_step
        if cur is None or cur.id != step_id or cur.id in self.state.completed_steps:
            return TrackerTickResult(state=self.state)
        cur_idx = self._id_to_idx[cur.id]
        self.state.ts = ts
        self.state.completion_confidences[cur.id] = 1.0
        self.state.completed_steps.append(cur.id)
        if cur.id in self.state.step_timings and self.state.step_timings[cur.id].ended_ts is None:
            self.state.step_timings[cur.id].ended_ts = ts
        transitioned_to: str | None = None
        if cur_idx + 1 < self.n_steps:
            next_id = self.step_ids[cur_idx + 1]
            transitioned_to = next_id
            self.state.current_step_id = next_id
            self.state.epoch += 1
            self._belief = np.zeros(self.n_steps, dtype=np.float64)
            self._belief[cur_idx + 1] = 1.0
            self.state.step_probabilities = {
                sid: round(float(self._belief[i]), 4) for i, sid in enumerate(self.step_ids)
            }
            self.state.step_timings[next_id] = StepTiming(step_id=next_id, started_ts=ts)
        return TrackerTickResult(
            state=self.state,
            transitioned_from=cur.id,
            transitioned_to=transitioned_to,
            user_confirmed_action=f"vlm_step_done:{cur.id}",
        )

    def update_frame(self, perception: FramePerception) -> TrackerTickResult:
        """Fuse per-frame Tier 1 perception (held tools, visible tools, work zone, thumb gesture)."""
        if self.n_steps == 0:
            return TrackerTickResult(state=self.state)

        dt = (
            min(1.0, max(0.01, perception.ts - self._last_frame_ts))
            if self._last_frame_ts is not None
            else 0.1
        )
        self._last_frame_ts = perception.ts

        # Handle confirmed thumb gesture if waiting for user confirmation
        confirmed_action: str | None = None
        if perception.confirmed_gesture == GestureType.THUMB_UP and self.pending_question is not None:
            confirmed_action = self._resolve_pending_question(yes=True, ts=perception.ts)
        elif perception.confirmed_gesture == GestureType.THUMB_DOWN and self.pending_question is not None:
            confirmed_action = self._resolve_pending_question(yes=False, ts=perception.ts)

        if self.sop.strict_sequential:
            return self._update_frame_strict_sequential(perception, dt, confirmed_action)

        # Compute emission log-likelihood per step
        # Only active hand-tool grip (held_tools) or hand-in-zone should strongly pull transitions;
        # passive tools merely sitting on the bench receive tiny weight (0.06) to prevent instant jumps.
        log_like = np.zeros(self.n_steps, dtype=np.float64)
        held_set = set(perception.held_tools)
        visible_set = {t.ko_name for t in perception.tools}
        has_active_signal = bool(held_set or perception.active_zone)

        cur_idx = self._id_to_idx.get(self.state.current_step_id or "", 0)
        cur_step_tools = {t.ko_name for t in self.sop.steps[cur_idx].target_tools} if 0 <= cur_idx < self.n_steps else set()

        for idx, step in enumerate(self.sop.steps):
            step_tools = {t.ko_name for t in step.target_tools}
            held_matches = len(held_set & step_tools)
            vis_matches = len((visible_set - held_set) & step_tools)
            if held_matches > 0:
                log_like[idx] += self.tool_weight * held_matches
                # Two-handed workflows: holding a previous step's tool in one hand while engaging a
                # new downstream step's tool with the other hand is strong forward-transition evidence.
                if idx > cur_idx and (held_set & (step_tools - cur_step_tools)):
                    log_like[idx] += 0.75 * self.tool_weight
            if vis_matches > 0:
                log_like[idx] += 0.06 * self.tool_weight * vis_matches
            if perception.active_zone and perception.active_zone == step.work_zone:
                log_like[idx] += self.zone_weight

        if has_active_signal:
            # Viterbi-style max-product transition + emission update
            pred = np.max(self._belief[:, None] * self._transition, axis=0)
            log_like -= np.max(log_like)
            obs_prob = np.exp(log_like)
            post = pred * obs_prob
            total = float(post.sum())
            if total > 0:
                self._belief = post / total

        # Accumulate active work time & completion confidence for current step
        cur = self.current_step
        wrong_tool: tuple[str, str] | None = None
        if cur is not None:
            cur_tool_names = {t.ko_name for t in cur.target_tools}
            cur_tool_groups = {t.distinct_group for t in cur.target_tools if t.distinct_group != "equipment"}
            if held_set & cur_tool_names:
                self._active_work_sec_in_step[cur.id] += dt
                # Smoothly raise completion confidence up to 0.85 from sustained tool usage
                cur_comp = self.state.completion_confidences.get(cur.id, 0.0)
                self.state.completion_confidences[cur.id] = round(min(0.88, cur_comp + dt * 0.14), 4)
            elif perception.active_zone and perception.active_zone == cur.work_zone and perception.hands:
                self._active_work_sec_in_step[cur.id] += dt * 0.5
                cur_comp = self.state.completion_confidences.get(cur.id, 0.0)
                self.state.completion_confidences[cur.id] = round(min(0.60, cur_comp + dt * 0.05), 4)

            # Check distinct wrong tool (conditional feature, e.g., holding pipette when spatula expected)
            if held_set and cur_tool_groups:
                for tdet in perception.tools:
                    if (
                        tdet.ko_name in held_set
                        and tdet.ko_name not in cur_tool_names
                        and tdet.distinct_group not in cur_tool_groups
                        and tdet.distinct_group not in {"general", "equipment", "vessel"}
                    ):
                        expected = next((t.ko_name for t in cur.target_tools if t.distinct_group != "equipment"), "")
                        if expected:
                            wrong_tool = (tdet.ko_name, expected)
                            break

        t_from, t_to, omissions, missing = self._sync_state_probs(perception.ts)
        return TrackerTickResult(
            state=self.state,
            transitioned_from=t_from,
            transitioned_to=t_to,
            newly_suspected_omissions=omissions,
            missing_metrics_on_exit=missing,
            wrong_tool_detected=wrong_tool,
            user_confirmed_action=confirmed_action,
        )

    def update_voice(self, voice: VoiceEvent) -> TrackerTickResult:
        """Fuse voice intents (numerical metric, explicit transition, confirmation, memo)."""
        if self.n_steps == 0:
            return TrackerTickResult(state=self.state)

        recorded_metric: RecordedMetric | None = None
        value_diff_alert: RecordedMetric | None = None
        confirmed_action: str | None = None

        cur_id = self.state.current_step_id or self.step_ids[0]
        cur_idx = self._id_to_idx[cur_id]
        cur_step = self.sop.get_step(cur_id)

        if voice.intent == VoiceIntent.METRIC and voice.metric_value is not None and voice.metric_unit:
            prev_val: float | None = None
            tol_pct = 5.0
            if cur_step:
                for spec in cur_step.required_metrics:
                    if spec.key == voice.metric_key or spec.unit.lower() == voice.metric_unit.lower():
                        prev_val = spec.prev_value
                        tol_pct = spec.tolerance_pct
                        break
            rec = RecordedMetric(
                ts=voice.ts,
                step_id=cur_id,
                key=voice.metric_key or f"metric_{voice.metric_unit}",
                label=voice.metric_label or f"수치({voice.metric_unit})",
                value=voice.metric_value,
                unit=voice.metric_unit,
                raw_text=voice.raw_text,
                prev_value=prev_val,
            )
            self.state.recorded_metrics.append(rec)
            recorded_metric = rec
            # Speaking a required metric strongly confirms active progress in this step
            cur_comp = self.state.completion_confidences.get(cur_id, 0.0)
            self.state.completion_confidences[cur_id] = round(min(1.0, cur_comp + 0.45), 4)

            if prev_val is not None and prev_val != 0:
                pct_diff = abs(rec.value - prev_val) / abs(prev_val) * 100.0
                if pct_diff > tol_pct:
                    value_diff_alert = rec
                    self.pending_question = PendingQuestion(
                        question_type="value_diff",
                        step_id=cur_id,
                        created_ts=voice.ts,
                        payload={"metric_idx": len(self.state.recorded_metrics) - 1},
                    )

        elif voice.intent == VoiceIntent.MEMO and voice.memo_text:
            self.state.memos.append({"ts": voice.ts, "step_id": cur_id, "text": voice.memo_text})

        elif voice.intent == VoiceIntent.CONFIRM_YES and self.pending_question is not None:
            confirmed_action = self._resolve_pending_question(yes=True, ts=voice.ts)

        elif voice.intent == VoiceIntent.CONFIRM_NO and self.pending_question is not None:
            confirmed_action = self._resolve_pending_question(yes=False, ts=voice.ts)

        elif voice.intent == VoiceIntent.STEP_DONE:
            target_id = voice.step_hint or cur_id
            # Ignore stale delayed STT referring to an already-completed step
            if voice.step_hint and target_id in self.state.completed_steps and target_id != cur_id:
                return TrackerTickResult(state=self.state)
            if self.sop.strict_sequential:
                target_id = cur_id
            prev_step_id = self.state.current_step_id
            self.mark_step_completed(target_id, ts=voice.ts, advance=True)
            new_step_id = self.state.current_step_id
            return TrackerTickResult(
                state=self.state,
                transitioned_from=prev_step_id if new_step_id != prev_step_id else None,
                transitioned_to=new_step_id if new_step_id != prev_step_id else None,
                recorded_metric=recorded_metric,
                value_diff_alert=value_diff_alert,
                user_confirmed_action=f"voice_step_done:{target_id}",
            )

        elif voice.intent == VoiceIntent.NEXT_STEP:
            if self.sop.strict_sequential:
                # Ignore stale delayed STT referring to current or already-completed steps
                if voice.step_hint and voice.step_hint in self._id_to_idx:
                    hint_idx = self._id_to_idx[voice.step_hint]
                    if hint_idx <= cur_idx or voice.step_hint in self.state.completed_steps:
                        return TrackerTickResult(state=self.state)
                # Always advance strictly 1 step at a time and mark the current step complete
                # so the current step is never left behind as "대기" (0%)
                target_idx = min(self.n_steps - 1, cur_idx + 1)
                self.state.completion_confidences[cur_id] = 1.0
                if cur_id not in self.state.completed_steps:
                    self.state.completed_steps.append(cur_id)
                if cur_id in self.state.active_omission_suspects:
                    self.state.active_omission_suspects.remove(cur_id)
            elif voice.step_hint and voice.step_hint in self._id_to_idx:
                target_idx = self._id_to_idx[voice.step_hint]
            else:
                target_idx = min(self.n_steps - 1, cur_idx + 1)
                # Mark current step done when user explicitly says "다음 단계"
                self.state.completion_confidences[cur_id] = max(
                    self.state.completion_confidences.get(cur_id, 0.0), 0.85
                )
                if cur_id not in self.state.completed_steps:
                    self.state.completed_steps.append(cur_id)
            self._boost_step(target_idx, weight=self.voice_weight)

        t_from, t_to, omissions, missing = self._sync_state_probs(
            voice.ts,
            force_allow_transition=voice.intent in {VoiceIntent.NEXT_STEP, VoiceIntent.STEP_DONE},
        )
        return TrackerTickResult(
            state=self.state,
            transitioned_from=t_from,
            transitioned_to=t_to,
            newly_suspected_omissions=omissions,
            missing_metrics_on_exit=missing,
            recorded_metric=recorded_metric,
            value_diff_alert=value_diff_alert,
            user_confirmed_action=confirmed_action,
        )

    def apply_vlm_result(self, result: VLMVerificationResult, now_ts: float) -> TrackerTickResult:
        """Apply asynchronous Tier 2 / Tier 3 VLM boundary verification with stale-response guard."""
        if (now_ts - result.trigger_ts) > self.stale_response_sec or result.epoch < (self.state.epoch - 1):
            result.stale = True
            return TrackerTickResult(state=self.state)

        if self.sop.strict_sequential:
            # In strict sequential mode, never allow async VLM to jump past or pre-complete future steps
            return TrackerTickResult(state=self.state)

        # Guard against VLM over-marking future untouched steps as completed
        active_idx = self._id_to_idx.get(result.active_step_id or "", -1)
        for done_id in result.completed_step_ids:
            if done_id in self._id_to_idx:
                d_idx = self._id_to_idx[done_id]
                if active_idx >= 0 and d_idx > active_idx:
                    continue
                self.state.completion_confidences[done_id] = max(
                    self.state.completion_confidences.get(done_id, 0.0),
                    round(min(0.98, 0.5 + 0.5 * result.confidence), 4),
                )
                if result.confidence >= self.completion_threshold and done_id not in self.state.completed_steps:
                    self.state.completed_steps.append(done_id)
                if done_id in self.state.active_omission_suspects:
                    self.state.active_omission_suspects.remove(done_id)

        if result.active_step_id and result.active_step_id in self._id_to_idx:
            idx = self._id_to_idx[result.active_step_id]
            self._boost_step(idx, weight=self.vlm_weight * max(0.2, result.confidence))

        t_from, t_to, omissions, missing = self._sync_state_probs(now_ts, force_allow_transition=False)
        return TrackerTickResult(
            state=self.state,
            transitioned_from=t_from,
            transitioned_to=t_to,
            newly_suspected_omissions=omissions,
            missing_metrics_on_exit=missing,
        )

    def mark_step_completed(self, step_id: str, ts: float, advance: bool = True) -> None:
        if step_id not in self._id_to_idx:
            return
        self.state.completion_confidences[step_id] = 1.0
        if step_id not in self.state.completed_steps:
            self.state.completed_steps.append(step_id)
        if step_id in self.state.active_omission_suspects:
            self.state.active_omission_suspects.remove(step_id)
        idx = self._id_to_idx[step_id]
        if advance and idx + 1 < self.n_steps:
            self._boost_step(idx + 1, weight=self.voice_weight + 1.0)
        self._sync_state_probs(ts, force_allow_transition=True)

    def register_pending_question(
        self,
        question_type: str,
        step_id: str,
        ts: float,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.pending_question = PendingQuestion(
            question_type=question_type,
            step_id=step_id,
            created_ts=ts,
            payload=payload or {},
        )

    def _resolve_pending_question(self, yes: bool, ts: float) -> str:
        pq = self.pending_question
        self.pending_question = None
        if pq is None:
            return "none"

        if pq.question_type == "value_diff":
            idx = pq.payload.get("metric_idx")
            if isinstance(idx, int) and 0 <= idx < len(self.state.recorded_metrics):
                m = self.state.recorded_metrics[idx]
                m.intentional_change = yes
                m.change_confirmed = yes
            return "intentional_change_confirmed" if yes else "value_change_rejected"

        if pq.question_type == "step_confirm":
            if yes:
                self.mark_step_completed(pq.step_id, ts=ts, advance=True)
                return f"step_completed:{pq.step_id}"
            return f"step_still_active:{pq.step_id}"

        if pq.question_type == "omission":
            if pq.step_id in self.state.active_omission_suspects:
                self.state.active_omission_suspects.remove(pq.step_id)
            if yes:
                self.state.memos.append(
                    {"ts": ts, "step_id": pq.step_id, "text": f"[의도적 생략 확인] {pq.step_id} 건너뜀"}
                )
                return f"omission_confirmed_intentional:{pq.step_id}"
            # User says they did NOT skip it -> mark completed
            self.mark_step_completed(pq.step_id, ts=ts, advance=False)
            return f"omission_cleared_done:{pq.step_id}"

        return "resolved"

    def _boost_step(self, target_idx: int, weight: float) -> None:
        log_boost = np.zeros(self.n_steps, dtype=np.float64)
        log_boost[target_idx] = weight
        post = self._belief * np.exp(log_boost - np.max(log_boost))
        # Ensure sharp override when voice/VLM evidence is strong
        post[target_idx] = max(post[target_idx], math.tanh(weight / 2.5))
        self._belief = post / max(1e-9, float(post.sum()))
