"""4-tier escalation ladder controller (Tier 1 -> Tier 2 2B VLM -> Tier 3 30B MoE -> Tier 4 User)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from handlog.core.schemas import (
    EscalationRecord,
    FramePerception,
    HandMotionState,
    SOPGraph,
    StepTrackerState,
    VLMVerificationResult,
)
from handlog.tracker.viterbi_tracker import SOPViterbiTracker
from handlog.vlm.boundary_verifier import BoundaryVerifier


@dataclass
class EscalationOutcome:
    vlm_result: VLMVerificationResult | None = None
    records: list[EscalationRecord] = None  # type: ignore[assignment]
    needs_user_confirmation: bool = False
    confirm_step_id: str | None = None

    def __post_init__(self) -> None:
        if self.records is None:
            self.records = []


class EscalationController:
    """Manages keyframe ring buffer, escalation triggers, async VLM verification, and tier telemetry."""

    def __init__(
        self,
        enable_tier2: bool = True,
        enable_tier3: bool = True,
        enable_tier4_confirm: bool = True,
        tier2_verifier: BoundaryVerifier | None = None,
        tier3_verifier: BoundaryVerifier | None = None,
        tier2_min_interval_sec: float = 12.0,
        tier2_vlm_conf_threshold: float = 0.65,
        tier4_step_cooldown_sec: float = 30.0,
        max_keyframes_per_check: int = 4,
    ) -> None:
        self.enable_tier2 = enable_tier2
        self.enable_tier3 = enable_tier3
        self.enable_tier4_confirm = enable_tier4_confirm
        self.tier2_verifier = tier2_verifier
        self.tier3_verifier = tier3_verifier
        self.tier2_min_interval_sec = tier2_min_interval_sec
        self.tier2_vlm_conf_threshold = tier2_vlm_conf_threshold
        self.tier4_step_cooldown_sec = tier4_step_cooldown_sec
        self.max_keyframes_per_check = max(2, min(4, max_keyframes_per_check))

        self._keyframe_ring: deque[tuple[float, bytes]] = deque(maxlen=12)
        self._last_tier2_ts: float = -1e9
        self._last_checked_step_epoch: tuple[str | None, int] | None = None
        self._last_checked_work_sec: float = -1.0
        self._last_tier4_by_step: dict[str, float] = {}
        self._in_flight: bool = False
        self.records: list[EscalationRecord] = []

    def push_keyframe(self, ts: float, jpeg_bytes: bytes) -> None:
        """Keep a lightweight rolling buffer of recent frames for boundary VLM verification."""
        if not self._keyframe_ring or (ts - self._keyframe_ring[-1][0]) >= 0.8:
            self._keyframe_ring.append((ts, jpeg_bytes))

    def select_keyframes(self) -> list[bytes]:
        frames = [img for _, img in self._keyframe_ring]
        if len(frames) <= self.max_keyframes_per_check:
            return frames
        # Evenly sample across the recent buffer (start, middle, end)
        indices = [
            int(round(i * (len(frames) - 1) / (self.max_keyframes_per_check - 1)))
            for i in range(self.max_keyframes_per_check)
        ]
        return [frames[i] for i in indices]

    def should_escalate(
        self,
        perception: FramePerception,
        tracker: SOPViterbiTracker,
        transition_occurred: bool,
    ) -> tuple[bool, str]:
        """Decide whether to climb from Tier 1 to Tier 2/4 based on pause or low-confidence boundary."""
        if tracker.sop.strict_sequential:
            return False, ""
        if self._in_flight:
            return False, ""
        if (perception.ts - self._last_tier2_ts) < self.tier2_min_interval_sec:
            return False, ""

        state = tracker.state
        conf = state.current_step_confidence
        cur_key = (state.current_step_id, state.epoch)
        work_sec = tracker.active_work_sec()

        # Trigger 1: Step boundary transition with medium/low confidence
        if transition_occurred and conf < tracker.high_conf_threshold:
            self._last_checked_step_epoch = cur_key
            self._last_checked_work_sec = work_sec
            return True, "uncertain_step_transition"

        # Trigger 2: Hands paused after meaningful NEW work in current step
        new_work_done = (cur_key != self._last_checked_step_epoch) or ((work_sec - self._last_checked_work_sec) >= 2.0)
        if (
            perception.hand_motion_state == HandMotionState.PAUSED
            and work_sec >= 2.0
            and new_work_done
            and conf < tracker.high_conf_threshold
        ):
            self._last_checked_step_epoch = cur_key
            self._last_checked_work_sec = work_sec
            return True, "hand_pause_boundary_check"

        # Trigger 3: Very low confidence while actively interacting with tools (only once per step/epoch)
        if (
            perception.held_tools
            and conf < tracker.low_conf_threshold
            and cur_key != self._last_checked_step_epoch
        ):
            self._last_checked_step_epoch = cur_key
            self._last_checked_work_sec = work_sec
            return True, "low_tracker_confidence"

        return False, ""

    async def escalate(
        self,
        sop: SOPGraph,
        state: StepTrackerState,
        reason: str,
        trigger_ts: float,
        check_completion: bool = False,
    ) -> EscalationOutcome:
        """Run the escalation ladder: Tier 2 (2B) -> Tier 3 (30B MoE) -> Tier 4 (User confirm)."""
        self._in_flight = True
        self._last_tier2_ts = trigger_ts
        outcome = EscalationOutcome()

        try:
            keyframes = self.select_keyframes()
            best_result: VLMVerificationResult | None = None

            # Tier 2: 2B VLM
            if self.enable_tier2 and self.tier2_verifier is not None and keyframes:
                try:
                    t2_res = await self.tier2_verifier.verify(
                        sop=sop,
                        state=state,
                        keyframes_jpeg=keyframes,
                        trigger_ts=trigger_ts,
                        check_completion=check_completion,
                    )
                    best_result = t2_res
                    rec2 = EscalationRecord(
                        ts=trigger_ts,
                        tier=2,
                        reason=reason,
                        step_id=t2_res.active_step_id,
                        latency_ms=t2_res.latency_ms,
                        input_tokens=t2_res.input_tokens,
                        output_tokens=t2_res.output_tokens,
                        confidence=t2_res.confidence,
                        result_summary=t2_res.reason,
                    )
                    self.records.append(rec2)
                    outcome.records.append(rec2)
                except Exception as exc:
                    rec2_err = EscalationRecord(
                        ts=trigger_ts,
                        tier=2,
                        reason=reason,
                        step_id=state.current_step_id,
                        confidence=0.0,
                        result_summary=f"tier2_error: {exc}",
                    )
                    self.records.append(rec2_err)
                    outcome.records.append(rec2_err)

            # Tier 3: 30B MoE VLM (only if Tier 2 was absent or uncertain)
            need_t3 = best_result is None or best_result.confidence < self.tier2_vlm_conf_threshold
            if need_t3 and self.enable_tier3 and self.tier3_verifier is not None and keyframes:
                try:
                    t3_res = await self.tier3_verifier.verify(
                        sop=sop,
                        state=state,
                        keyframes_jpeg=keyframes,
                        trigger_ts=trigger_ts,
                        check_completion=check_completion,
                    )
                    best_result = t3_res
                    rec3 = EscalationRecord(
                        ts=trigger_ts,
                        tier=3,
                        reason=f"{reason}->tier2_uncertain",
                        step_id=t3_res.active_step_id,
                        latency_ms=t3_res.latency_ms,
                        input_tokens=t3_res.input_tokens,
                        output_tokens=t3_res.output_tokens,
                        confidence=t3_res.confidence,
                        result_summary=t3_res.reason,
                    )
                    self.records.append(rec3)
                    outcome.records.append(rec3)
                except Exception as exc:
                    rec3_err = EscalationRecord(
                        ts=trigger_ts,
                        tier=3,
                        reason=f"{reason}->tier2_uncertain",
                        step_id=state.current_step_id,
                        confidence=0.0,
                        result_summary=f"tier3_error: {exc}",
                    )
                    self.records.append(rec3_err)
                    outcome.records.append(rec3_err)

            outcome.vlm_result = best_result

            # Tier 4: Ask user via voice/thumb if still uncertain (respect per-step cooldown)
            still_uncertain = best_result is None or best_result.confidence < self.tier2_vlm_conf_threshold
            cur_sid = state.current_step_id
            last_t4 = self._last_tier4_by_step.get(cur_sid, -1e9) if cur_sid else 0.0
            if (
                still_uncertain
                and self.enable_tier4_confirm
                and cur_sid
                and (trigger_ts - last_t4) >= self.tier4_step_cooldown_sec
            ):
                self._last_tier4_by_step[cur_sid] = trigger_ts
                outcome.needs_user_confirmation = True
                outcome.confirm_step_id = cur_sid
                rec4 = EscalationRecord(
                    ts=trigger_ts,
                    tier=4,
                    reason=f"{reason}->ask_user",
                    step_id=cur_sid,
                    confidence=best_result.confidence if best_result else state.current_step_confidence,
                    result_summary="Triggered Tier 4 user confirmation",
                )
                self.records.append(rec4)
                outcome.records.append(rec4)

            return outcome
        finally:
            self._in_flight = False

    def stats(self, session_duration_sec: float) -> dict[str, object]:
        hours = max(1e-3, session_duration_sec / 3600.0)
        counts = {2: 0, 3: 0, 4: 0}
        for r in self.records:
            if r.tier in counts:
                counts[r.tier] += 1
        return {
            "tier2_calls": counts[2],
            "tier3_calls": counts[3],
            "tier4_calls": counts[4],
            "tier2_calls_per_hour": round(counts[2] / hours, 2),
            "tier3_calls_per_hour": round(counts[3] / hours, 2),
            "tier4_calls_per_hour": round(counts[4] / hours, 2),
            "total_vlm_calls_per_hour": round((counts[2] + counts[3]) / hours, 2),
        }
