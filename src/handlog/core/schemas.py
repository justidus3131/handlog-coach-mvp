"""Pydantic data models shared across perception, tracking, VLM, guidance, and add-ons."""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class UserMode(str, Enum):
    RESEARCH = "research"      # Contact 3 wet-lab: omission suspicion OFF by default
    ONBOARDING = "onboarding"  # Contact 2 / training: omission suspicion ON by default


class RunMode(str, Enum):
    FULL_GUIDANCE = "full_guidance"  # Run 2: full real-time guiding
    SILENT_RECORD = "silent_record"  # Run 1: track & record only, no guidance emitted


class HandMotionState(str, Enum):
    MOVING = "MOVING"
    PAUSED = "PAUSED"
    ABSENT = "ABSENT"


class GestureType(str, Enum):
    NONE = "NONE"
    THUMB_UP = "THUMB_UP"
    THUMB_DOWN = "THUMB_DOWN"


class VoiceIntent(str, Enum):
    METRIC = "METRIC"
    STEP_DONE = "STEP_DONE"
    NEXT_STEP = "NEXT_STEP"
    CONFIRM_YES = "CONFIRM_YES"
    CONFIRM_NO = "CONFIRM_NO"
    MEMO = "MEMO"
    QUESTION = "QUESTION"
    OTHER = "OTHER"


class GuidanceChannel(str, Enum):
    AUDIO_AND_SCREEN = "AUDIO_AND_SCREEN"
    SCREEN_ONLY = "SCREEN_ONLY"
    NOTE = "NOTE"


class GuidancePriority(str, Enum):
    URGENT = "URGENT"
    CONFIRM = "CONFIRM"
    INFO = "INFO"


class GuidanceType(str, Enum):
    STEP_BRIEFING = "step_briefing"
    TARGET_OBJECT_HIGHLIGHT = "target_object_highlight"
    OMISSION_ORDER_QUESTION = "omission_order_question"
    VALUE_DIFF_CHECK = "value_diff_check"
    MISSING_RECORD_REMIND = "missing_record_remind"
    TIMER_SAFETY_REMIND = "timer_safety_remind"
    VOICE_QA = "voice_qa"
    NEXT_RUN_TIPS = "next_run_tips"
    USER_CONFIRM = "user_confirm"
    METRIC_ECHO = "metric_echo"
    WRONG_TOOL_NOTICE = "wrong_tool_notice"          # conditional
    COMPLETION_CONDITION_CHECK = "completion_check"  # conditional


class BBox(BaseModel):
    """Normalized bounding box in [0, 1] image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


class ToolSpec(BaseModel):
    ko_name: str
    visual_prompts: list[str] = Field(default_factory=list)
    distinct_group: str = "general"


class MetricSpec(BaseModel):
    key: str
    label: str
    unit: str
    prev_value: float | None = None
    tolerance_pct: float = 5.0


class SafetyReminderSpec(BaseModel):
    interval_sec: float
    message: str


class SubCheckSpec(BaseModel):
    id: str
    label: str
    rule: str
    done_tts: str = ""


class SOPStep(BaseModel):
    id: str
    order: int
    name: str
    description: str = ""
    prerequisites: list[str] = Field(default_factory=list)
    target_tools: list[ToolSpec] = Field(default_factory=list)
    work_zone: str = "general_bench"
    cautions: list[str] = Field(default_factory=list)
    required_metrics: list[MetricSpec] = Field(default_factory=list)
    timer_sec: float | None = None
    safety_reminders: list[SafetyReminderSpec] = Field(default_factory=list)
    completion_cue: str = ""
    sub_checks: list[SubCheckSpec] = Field(default_factory=list)
    min_connected_wires: int = 0               # Optional hard gate: require >= N wires plugged at BOTH ends
    # Optional declarative action constraints for strict sequential coaching
    phase: str = "bench"                       # "drawer" | "bench"
    target_drawer_ids: list[str] = Field(default_factory=list)
    wiring_guide: list[str] = Field(default_factory=list)
    schematic_id: str | None = None
    manual_confirm_complete: bool = False      # Prevents premature auto-skip during delicate pin wiring
    vlm_verify_complete: bool = False          # Require Tier 2 VLM confirmation after Tier 1 detects objects
    required_hand: str | None = None           # "Left" | "Right" | None
    require_lift: bool = False                 # Require actual upward lift off desk
    placement_anchor: str | None = None        # Anchor tool ko_name (e.g. "마우스") for flanking placement check


class SOPGraph(BaseModel):
    sop_id: str
    title: str
    version: int = 1
    raw_text: str = ""
    steps: list[SOPStep] = Field(default_factory=list)
    zone_rois: dict[str, BBox] = Field(default_factory=dict)
    next_run_tips: dict[str, list[str]] = Field(default_factory=dict)
    strict_sequential: bool = False
    drawer_ref_image: str | None = None
    drawer_slots: dict[str, dict[str, Any]] = Field(default_factory=dict)
    hazard_zones: list[dict[str, Any]] = Field(default_factory=list)
    visual_hazards: list[dict[str, Any]] = Field(default_factory=list)

    def get_step(self, step_id: str) -> SOPStep | None:
        for step in self.steps:
            if step.id == step_id:
                return step
        return None

    def step_index(self, step_id: str) -> int:
        for idx, step in enumerate(self.steps):
            if step.id == step_id:
                return idx
        return -1

    def all_visual_prompts(self) -> tuple[list[str], dict[str, ToolSpec]]:
        """Return deduplicated English prompts for YOLOE and prompt->ToolSpec mapping."""
        prompts: list[str] = []
        mapping: dict[str, ToolSpec] = {}
        for step in self.steps:
            for tool in step.target_tools:
                candidates = tool.visual_prompts or [tool.ko_name]
                for p in candidates:
                    key = p.strip().lower()
                    if key and key not in mapping:
                        prompts.append(p.strip())
                        mapping[key] = tool
        return prompts, mapping


class HandObservation(BaseModel):
    handedness: str = "Right"  # "Left" | "Right"
    bbox: BBox
    wrist: tuple[float, float] = (0.5, 0.5)
    velocity: float = 0.0
    state: HandMotionState = HandMotionState.MOVING
    gesture: GestureType = GestureType.NONE
    gesture_confirmed: bool = False
    confidence: float = 0.0
    # Normalized [0,1] hand contour polygon (from YOLOE-seg mask) or 21 MediaPipe landmarks
    contour: list[tuple[float, float]] = Field(default_factory=list)
    landmarks: list[tuple[float, float]] = Field(default_factory=list)


class ToolDetection(BaseModel):
    prompt_label: str
    ko_name: str
    distinct_group: str = "general"
    bbox: BBox
    confidence: float
    contour: list[tuple[float, float]] = Field(default_factory=list)


class FramePerception(BaseModel):
    ts: float
    frame_idx: int
    hands: list[HandObservation] = Field(default_factory=list)
    tools: list[ToolDetection] = Field(default_factory=list)
    held_tools: list[str] = Field(default_factory=list)  # ko_name list
    held_by_hand: dict[str, str] = Field(default_factory=dict)  # ko_name -> "Left" | "Right"
    lifted_tools: list[str] = Field(default_factory=list)       # tools visibly lifted off desk resting surface
    drawer_visible: bool = False
    picked_drawers: list[str] = Field(default_factory=list)
    active_zone: str | None = None
    hand_motion_state: HandMotionState = HandMotionState.ABSENT
    hand_paused_sec: float = 0.0
    confirmed_gesture: GestureType = GestureType.NONE
    inference_ms: float = 0.0


class VoiceEvent(BaseModel):
    ts: float
    raw_text: str
    intent: VoiceIntent = VoiceIntent.OTHER
    metric_key: str | None = None
    metric_label: str | None = None
    metric_value: float | None = None
    metric_unit: str | None = None
    step_hint: str | None = None
    memo_text: str | None = None
    stt_latency_ms: float = 0.0


class RecordedMetric(BaseModel):
    ts: float
    step_id: str
    key: str
    label: str
    value: float
    unit: str
    raw_text: str
    prev_value: float | None = None
    intentional_change: bool = False
    change_confirmed: bool | None = None


class StepTiming(BaseModel):
    step_id: str
    started_ts: float
    ended_ts: float | None = None

    @property
    def duration_sec(self) -> float | None:
        if self.ended_ts is None:
            return None
        return max(0.0, self.ended_ts - self.started_ts)


class StepTrackerState(BaseModel):
    ts: float
    current_step_id: str | None = None
    current_step_confidence: float = 0.0
    step_probabilities: dict[str, float] = Field(default_factory=dict)
    completion_confidences: dict[str, float] = Field(default_factory=dict)
    completed_steps: list[str] = Field(default_factory=list)
    active_omission_suspects: list[str] = Field(default_factory=list)
    step_timings: dict[str, StepTiming] = Field(default_factory=dict)
    recorded_metrics: list[RecordedMetric] = Field(default_factory=list)
    memos: list[dict[str, Any]] = Field(default_factory=list)
    epoch: int = 0


class VLMVerificationResult(BaseModel):
    tier: int  # 2 or 3
    trigger_ts: float
    response_ts: float
    epoch: int
    active_step_id: str | None = None
    completed_step_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    completion_condition_met: bool | None = None
    reason: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    stale: bool = False


class EscalationRecord(BaseModel):
    ts: float
    tier: int  # 1, 2, 3, 4
    reason: str
    step_id: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    confidence: float = 0.0
    result_summary: str = ""
    stale: bool = False


class HighlightBox(BaseModel):
    ko_name: str
    bbox: BBox
    role: str = "current"  # "current" | "next" | "warning"
    direction_hint: str | None = None


class GuidanceMessage(BaseModel):
    guidance_id: str
    ts: float
    created_ts: float
    type: GuidanceType
    step_id: str | None = None
    text: str
    channel: GuidanceChannel = GuidanceChannel.AUDIO_AND_SCREEN
    priority: GuidancePriority = GuidancePriority.INFO
    confidence: float = 1.0
    citation: str | None = None
    deferred: bool = False
    suppressed_reason: str | None = None
    highlight_boxes: list[HighlightBox] = Field(default_factory=list)
    requires_response: bool = False
    response_context: dict[str, Any] = Field(default_factory=dict)
    useful: bool | None = None  # Tagged post-run by participant


class NetworkAuditRecord(BaseModel):
    ts: float
    endpoint: str
    host: str
    is_local: bool
    payload_type: str  # "TEXT" | "IMAGE" | "VIDEO" | "AUDIO"
    bytes_sent: int
    blocked: bool = False
    reason: str = ""


class SessionEvent(BaseModel):
    ts: float
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
