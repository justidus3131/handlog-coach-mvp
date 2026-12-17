"""Feedback policy (Design Doc 4.2): 10s cooldown, motion deferral, screen-only low-conf gating."""

from __future__ import annotations

from dataclasses import dataclass

from handlog.core.schemas import (
    GuidanceChannel,
    GuidanceMessage,
    GuidancePriority,
    GuidanceType,
    HandMotionState,
    RunMode,
    UserMode,
)


@dataclass
class PolicyDecision:
    emitted: list[GuidanceMessage]
    suppressed: list[GuidanceMessage]
    deferred_count: int


class GuidancePolicy:
    """Central gatekeeper preventing alert fatigue (target: unnecessary guidance <= 20%)."""

    def __init__(
        self,
        user_mode: UserMode = UserMode.RESEARCH,
        run_mode: RunMode = RunMode.FULL_GUIDANCE,
        cooldown_sec: float = 10.0,
        defer_while_moving: bool = True,
        max_defer_sec: float = 8.0,
        screen_only_conf_threshold: float = 0.60,
        allow_omission_in_research: bool = False,
    ) -> None:
        self.user_mode = user_mode
        self.run_mode = run_mode
        self.cooldown_sec = cooldown_sec
        self.defer_while_moving = defer_while_moving
        self.max_defer_sec = max_defer_sec
        self.screen_only_conf_threshold = screen_only_conf_threshold
        self.allow_omission_in_research = allow_omission_in_research

        self._last_emitted: dict[tuple[GuidanceType, str | None], float] = {}
        self._deferred_queue: list[GuidanceMessage] = []

    def evaluate(
        self,
        candidates: list[GuidanceMessage],
        now_ts: float,
        hand_motion_state: HandMotionState,
        current_step_id: str | None,
    ) -> PolicyDecision:
        emitted: list[GuidanceMessage] = []
        suppressed: list[GuidanceMessage] = []

        # Run 1 (SILENT_RECORD): mute all user-facing guidance while preserving tracking/logging
        if self.run_mode == RunMode.SILENT_RECORD:
            for msg in candidates:
                msg.suppressed_reason = "silent_record_mode"
                suppressed.append(msg)
            self._deferred_queue.clear()
            return PolicyDecision(emitted=[], suppressed=suppressed, deferred_count=0)

        # First flush deferred queue if hands paused/absent or max defer reached
        remaining_deferred: list[GuidanceMessage] = []
        for dmsg in self._deferred_queue:
            age = now_ts - dmsg.created_ts
            # Drop stale step-specific informational cues if step already moved on
            if dmsg.step_id and current_step_id and dmsg.step_id != current_step_id and dmsg.type == GuidanceType.STEP_BRIEFING:
                dmsg.suppressed_reason = "stale_step_changed"
                suppressed.append(dmsg)
                continue
            if age > self.max_defer_sec:
                dmsg.suppressed_reason = "defer_expired"
                suppressed.append(dmsg)
                continue
            if hand_motion_state != HandMotionState.MOVING:
                dmsg.ts = now_ts
                emitted.append(dmsg)
                self._last_emitted[(dmsg.type, dmsg.step_id)] = now_ts
            else:
                remaining_deferred.append(dmsg)
        self._deferred_queue = remaining_deferred

        # Evaluate new candidates
        for msg in candidates:
            # Mode gate: omission suspicion is OFF by default in research mode, ON in onboarding mode
            if (
                msg.type == GuidanceType.OMISSION_ORDER_QUESTION
                and self.user_mode == UserMode.RESEARCH
                and not self.allow_omission_in_research
            ):
                msg.suppressed_reason = "research_mode_omission_off"
                suppressed.append(msg)
                continue

            # 10s cooldown gate for identical (type, step_id)
            key = (msg.type, msg.step_id)
            last_ts = self._last_emitted.get(key)
            if last_ts is not None and (now_ts - last_ts) < self.cooldown_sec and msg.type != GuidanceType.VOICE_QA:
                msg.suppressed_reason = f"cooldown_{self.cooldown_sec}s"
                suppressed.append(msg)
                continue

            # Confidence gate: low confidence -> screen only (no audio interruption)
            if (
                msg.confidence < self.screen_only_conf_threshold
                and msg.priority != GuidancePriority.URGENT
                and msg.channel == GuidanceChannel.AUDIO_AND_SCREEN
            ):
                msg.channel = GuidanceChannel.SCREEN_ONLY

            # Motion deferral gate: defer non-urgent INFO audio prompts while hands are actively moving
            if (
                self.defer_while_moving
                and hand_motion_state == HandMotionState.MOVING
                and msg.priority == GuidancePriority.INFO
                and msg.channel == GuidanceChannel.AUDIO_AND_SCREEN
                and msg.type not in {GuidanceType.VOICE_QA, GuidanceType.METRIC_ECHO}
            ):
                msg.deferred = True
                self._deferred_queue.append(msg)
                continue

            msg.ts = now_ts
            emitted.append(msg)
            self._last_emitted[key] = now_ts

        return PolicyDecision(
            emitted=emitted,
            suppressed=suppressed,
            deferred_count=len(self._deferred_queue),
        )
