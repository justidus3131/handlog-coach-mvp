"""Guidance Engine implementing all 8 MVP guidances + 2 conditional guidances."""

from __future__ import annotations

import uuid

from handlog.core.schemas import (
    FramePerception,
    GuidanceChannel,
    GuidanceMessage,
    GuidancePriority,
    GuidanceType,
    HighlightBox,
    RecordedMetric,
    SOPGraph,
    SOPStep,
    StepTrackerState,
)
from handlog.perception.hoi_analyzer import describe_direction


def _new_gid() -> str:
    return f"g_{uuid.uuid4().hex[:8]}"


def _eul_reul(word: str) -> str:
    """Return natural Korean object particle '을' or '를' based on final consonant (받침)."""
    clean = word.strip()
    if not clean:
        return "를"
    last = clean[-1]
    code = ord(last)
    if 0xAC00 <= code <= 0xD7A3:
        return "을" if (code - 0xAC00) % 28 != 0 else "를"
    if last.isdigit():
        return "을" if last in {"0", "1", "3", "6", "7", "8"} else "를"
    return "를"


class GuidanceEngine:
    """Produces non-judgmental, question-style real-time coaching prompts & visual highlights."""

    def __init__(
        self,
        conditional_wrong_tool: bool = False,
        conditional_completion_vlm: bool = False,
    ) -> None:
        self.conditional_wrong_tool = conditional_wrong_tool
        self.conditional_completion_vlm = conditional_completion_vlm
        self._fired_timer_milestones: set[tuple[str, int]] = set()
        self._last_safety_fired: dict[tuple[str, int], float] = {}
        self._briefed_steps: set[str] = set()
        self._reminded_missing_metrics: set[tuple[str, str]] = set()
        self._direction_announced_steps: set[str] = set()

    def make_step_briefing(self, step: SOPStep, sop: SOPGraph, ts: float, confidence: float = 0.9) -> GuidanceMessage | None:
        """1) Step entry briefing: previous metric + SOP caution + next-run tip."""
        if step.id in self._briefed_steps:
            return None
        self._briefed_steps.add(step.id)

        parts = [f"{step.name} 단계예요."]
        prev_metrics = [
            f"지난번 {m.prev_value:g}{m.unit}"
            for m in step.required_metrics
            if m.prev_value is not None
        ]
        if prev_metrics:
            parts.append(f"{', '.join(prev_metrics)}.")
        if step.cautions:
            parts.append(step.cautions[0])
        tips = sop.next_run_tips.get(step.id) or []
        if tips:
            parts.append(f"참고: {tips[0]}")

        return GuidanceMessage(
            guidance_id=_new_gid(),
            ts=ts,
            created_ts=ts,
            type=GuidanceType.STEP_BRIEFING,
            step_id=step.id,
            text=" ".join(parts),
            channel=GuidanceChannel.AUDIO_AND_SCREEN,
            priority=GuidancePriority.INFO,
            confidence=confidence,
        )

    def compute_highlight_boxes(
        self,
        sop: SOPGraph,
        state: StepTrackerState,
        perception: FramePerception,
    ) -> list[HighlightBox]:
        """2) Target object highlight: current step solid box + next step dimmed box + direction hint."""
        cur_step = sop.get_step(state.current_step_id) if state.current_step_id else None
        if cur_step is None:
            return []

        cur_idx = sop.step_index(cur_step.id)
        next_step = sop.steps[cur_idx + 1] if 0 <= cur_idx + 1 < len(sop.steps) else None

        cur_tools = {t.ko_name for t in cur_step.target_tools}
        next_tools = {t.ko_name for t in next_step.target_tools} if next_step else set()

        boxes: list[HighlightBox] = []
        for det in perception.tools:
            if det.ko_name in cur_tools:
                direction = describe_direction(det.bbox, perception.hands)
                boxes.append(
                    HighlightBox(
                        ko_name=det.ko_name,
                        bbox=det.bbox,
                        role="current",
                        direction_hint=direction,
                    )
                )
            elif det.ko_name in next_tools:
                boxes.append(
                    HighlightBox(
                        ko_name=det.ko_name,
                        bbox=det.bbox,
                        role="next",
                        direction_hint=None,
                    )
                )
        return boxes

    def make_target_direction_cue(
        self,
        highlights: list[HighlightBox],
        step: SOPStep,
        held_tools: list[str],
        ts: float,
        force: bool = False,
    ) -> GuidanceMessage | None:
        """2b) Spoken directional cue for current step target object (e.g., '오른손 앞쪽')."""
        if not force and step.id in self._direction_announced_steps:
            return None
        held_set = set(held_tools)
        for box in highlights:
            if box.role == "current" and box.direction_hint and box.ko_name not in held_set:
                self._direction_announced_steps.add(step.id)
                particle = "은" if _eul_reul(box.ko_name) == "을" else "는"
                return GuidanceMessage(
                    guidance_id=_new_gid(),
                    ts=ts,
                    created_ts=ts,
                    type=GuidanceType.TARGET_OBJECT_HIGHLIGHT,
                    step_id=step.id,
                    text=f"{box.ko_name}{particle} {box.direction_hint}에 있어요.",
                    channel=GuidanceChannel.AUDIO_AND_SCREEN,
                    priority=GuidancePriority.INFO,
                    confidence=0.85,
                    highlight_boxes=[box],
                )
        return None

    def make_omission_question(self, step: SOPStep, ts: float, confidence: float = 0.85) -> GuidanceMessage:
        """3) Omission/order suspicion question (never judges; asks neutrally)."""
        return GuidanceMessage(
            guidance_id=_new_gid(),
            ts=ts,
            created_ts=ts,
            type=GuidanceType.OMISSION_ORDER_QUESTION,
            step_id=step.id,
            text=f"{step.name} 단계 기록이 없어요. 건너뛰셨나요?",
            channel=GuidanceChannel.AUDIO_AND_SCREEN,
            priority=GuidancePriority.CONFIRM,
            confidence=confidence,
            requires_response=True,
            response_context={"question_type": "omission", "step_id": step.id},
        )

    def make_value_diff_question(self, metric: RecordedMetric, ts: float) -> GuidanceMessage:
        """4) Value difference check against previous experiment."""
        prev_str = f"{metric.prev_value:g}{metric.unit}" if metric.prev_value is not None else "이전 값"
        curr_str = f"{metric.value:g}{metric.unit}"
        return GuidanceMessage(
            guidance_id=_new_gid(),
            ts=ts,
            created_ts=ts,
            type=GuidanceType.VALUE_DIFF_CHECK,
            step_id=metric.step_id,
            text=f"지난번은 {prev_str}이었어요. 이번엔 {curr_str}로 바꾸신 건가요?",
            channel=GuidanceChannel.AUDIO_AND_SCREEN,
            priority=GuidancePriority.CONFIRM,
            confidence=0.95,
            requires_response=True,
            response_context={"question_type": "value_diff", "metric_key": metric.key},
        )

    def make_metric_echo(self, metric: RecordedMetric, ts: float) -> GuidanceMessage:
        """Short voice echo confirming numerical value logged."""
        return GuidanceMessage(
            guidance_id=_new_gid(),
            ts=ts,
            created_ts=ts,
            type=GuidanceType.METRIC_ECHO,
            step_id=metric.step_id,
            text=f"{metric.value:g}{metric.unit} 기록했어요.",
            channel=GuidanceChannel.AUDIO_AND_SCREEN,
            priority=GuidancePriority.INFO,
            confidence=1.0,
        )

    def make_missing_record_remind(self, step_id: str, metric_label: str, ts: float) -> GuidanceMessage | None:
        """5) Missing required metric reminder upon exiting a step (at most once per metric per run)."""
        key = (step_id, metric_label)
        if key in self._reminded_missing_metrics:
            return None
        self._reminded_missing_metrics.add(key)
        particle = _eul_reul(metric_label)
        return GuidanceMessage(
            guidance_id=_new_gid(),
            ts=ts,
            created_ts=ts,
            type=GuidanceType.MISSING_RECORD_REMIND,
            step_id=step_id,
            text=f"이번 단계 {metric_label}{particle} 아직 안 말씀하셨어요.",
            channel=GuidanceChannel.AUDIO_AND_SCREEN,
            priority=GuidancePriority.INFO,
            confidence=0.9,
        )

    def check_timers_and_safety(
        self,
        sop: SOPGraph,
        state: StepTrackerState,
        now_ts: float,
    ) -> list[GuidanceMessage]:
        """6) Step countdown timer milestones and periodic safety reminders."""
        cur = sop.get_step(state.current_step_id) if state.current_step_id else None
        if cur is None:
            return []

        timing = state.step_timings.get(cur.id)
        if timing is None or timing.started_ts <= 0:
            return []

        elapsed = max(0.0, now_ts - timing.started_ts)
        msgs: list[GuidanceMessage] = []

        # Countdown timer milestones (e.g., 10 min left, 1 min left, 0 sec done)
        if cur.timer_sec and cur.timer_sec > 0:
            remaining = cur.timer_sec - elapsed
            for milestone_sec, label in ((600, "10분 남았어요"), (60, "1분 남았어요"), (0, "타이머 시간이 끝났어요")):
                if cur.timer_sec <= milestone_sec and milestone_sec > 0:
                    continue
                key = (cur.id, milestone_sec)
                if remaining <= milestone_sec and key not in self._fired_timer_milestones:
                    self._fired_timer_milestones.add(key)
                    msgs.append(
                        GuidanceMessage(
                            guidance_id=_new_gid(),
                            ts=now_ts,
                            created_ts=now_ts,
                            type=GuidanceType.TIMER_SAFETY_REMIND,
                            step_id=cur.id,
                            text=f"{cur.name} {label}.",
                            channel=GuidanceChannel.AUDIO_AND_SCREEN,
                            priority=GuidancePriority.URGENT if milestone_sec == 0 else GuidancePriority.INFO,
                            confidence=1.0,
                        )
                    )

        # Periodic safety reminders
        for idx, rem in enumerate(cur.safety_reminders):
            if rem.interval_sec <= 0:
                continue
            rkey = (cur.id, idx)
            last = self._last_safety_fired.get(rkey, timing.started_ts)
            if (now_ts - last) >= rem.interval_sec:
                self._last_safety_fired[rkey] = now_ts
                msgs.append(
                    GuidanceMessage(
                        guidance_id=_new_gid(),
                        ts=now_ts,
                        created_ts=now_ts,
                        type=GuidanceType.TIMER_SAFETY_REMIND,
                        step_id=cur.id,
                        text=rem.message,
                        channel=GuidanceChannel.AUDIO_AND_SCREEN,
                        priority=GuidancePriority.URGENT,
                        confidence=1.0,
                    )
                )

        return msgs

    def make_qa_guidance(
        self,
        answer: str,
        citation: str,
        step_id: str | None,
        ts: float,
    ) -> GuidanceMessage:
        """7) Tier 3 Voice Q&A response with screen citation."""
        return GuidanceMessage(
            guidance_id=_new_gid(),
            ts=ts,
            created_ts=ts,
            type=GuidanceType.VOICE_QA,
            step_id=step_id,
            text=answer,
            citation=citation,
            channel=GuidanceChannel.AUDIO_AND_SCREEN,
            priority=GuidancePriority.CONFIRM,
            confidence=0.95,
        )

    def make_user_confirm_question(self, step: SOPStep, ts: float, confidence: float = 0.5) -> GuidanceMessage:
        """Tier 4 user confirmation question when VLM & tracker remain uncertain."""
        return GuidanceMessage(
            guidance_id=_new_gid(),
            ts=ts,
            created_ts=ts,
            type=GuidanceType.USER_CONFIRM,
            step_id=step.id,
            text=f"{step.name} 끝나셨어요? 엄지나 음성으로 알려 주세요.",
            channel=GuidanceChannel.AUDIO_AND_SCREEN,
            priority=GuidancePriority.CONFIRM,
            confidence=max(0.7, confidence),
            requires_response=True,
            response_context={"question_type": "step_confirm", "step_id": step.id},
        )

    def make_wrong_tool_notice(
        self,
        held_tool: str,
        expected_tool: str,
        step_id: str,
        ts: float,
        confidence: float = 0.75,
    ) -> GuidanceMessage | None:
        """Conditional 1: Distinct wrong tool check (only when enabled)."""
        if not self.conditional_wrong_tool:
            return None
        particle = _eul_reul(held_tool)
        return GuidanceMessage(
            guidance_id=_new_gid(),
            ts=ts,
            created_ts=ts,
            type=GuidanceType.WRONG_TOOL_NOTICE,
            step_id=step_id,
            text=f"지금 {held_tool}{particle} 쥐신 것 같아요. 이번 단계는 {expected_tool} 쓰시는 건가요?",
            channel=GuidanceChannel.AUDIO_AND_SCREEN,
            priority=GuidancePriority.INFO,
            confidence=confidence,
        )

    def make_completion_condition_check(
        self,
        step: SOPStep,
        ts: float,
        confidence: float = 0.75,
    ) -> GuidanceMessage | None:
        """Conditional 2: VLM-based completion condition check (only when enabled)."""
        if not self.conditional_completion_vlm or not step.completion_cue:
            return None
        return GuidanceMessage(
            guidance_id=_new_gid(),
            ts=ts,
            created_ts=ts,
            type=GuidanceType.COMPLETION_CONDITION_CHECK,
            step_id=step.id,
            text=f"{step.name} 완료 조건({step.completion_cue}) 확인하셨나요?",
            channel=GuidanceChannel.AUDIO_AND_SCREEN,
            priority=GuidancePriority.INFO,
            confidence=confidence,
        )
