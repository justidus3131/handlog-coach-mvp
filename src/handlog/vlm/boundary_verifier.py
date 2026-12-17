"""ZeProM-inspired zero-training VLM step-boundary & completion verifier (Tier 2 & Tier 3)."""

from __future__ import annotations

import json
import re
import time

from handlog.core.schemas import SOPGraph, StepTrackerState, VLMVerificationResult
from handlog.vlm.adapter import OpenAICompatibleVLMClient

BOUNDARY_SYSTEM_PROMPT = """당신은 학습 없이 SOP 단계 목록과 시간순 작업 키프레임 2~4장을 보고 현재 진행 단계와 완료된 단계를 판별하는 VLM입니다.
중요 규칙:
1) 도구가 책상 위에 놓여 있기만 한 것은 완료 증거가 아닙니다.
2) 키프레임들 사이에서 손이 해당 도구를 실제로 다루고 끝낸 변화가 관찰되었거나 [이미 완료]로 표시된 단계만 completed_step_ids에 넣으세요.
3) 아직 시작하지 않은 후속 단계는 절대 completed_step_ids에 넣지 마세요.
반드시 아래 JSON 형식만 출력하세요. 다른 설명은 쓰지 마세요.
{
  "active_step_id": "step_1 또는 null",
  "completed_step_ids": ["완료가 확인된 step_id 목록"],
  "confidence": 0.0에서 1.0 사이 실수,
  "completion_condition_met": true 또는 false 또는 null,
  "reason": "한국어 한 줄 근거"
}"""


def _extract_json(text: str) -> dict:
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    else:
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s != -1 and e > s:
            cleaned = cleaned[s : e + 1]
    return json.loads(cleaned)


class BoundaryVerifier:
    """Queries Tier 2 (2B VLM) or Tier 3 (30B MoE VLM) with 2-4 keyframes + SOP step list."""

    def __init__(self, client: OpenAICompatibleVLMClient, tier: int = 2) -> None:
        self.client = client
        self.tier = tier

    def _build_prompt(self, sop: SOPGraph, state: StepTrackerState, check_completion: bool = False) -> str:
        lines = [f"SOP 제목: {sop.title}", "단계 목록:"]
        for s in sop.steps:
            tools = ", ".join(t.ko_name for t in s.target_tools) or "없음"
            done_mark = " [이미 완료]" if s.id in state.completed_steps else ""
            lines.append(
                f"- {s.id} ({s.order}. {s.name}){done_mark}: 도구=[{tools}], 완료조건=[{s.completion_cue or s.description}]"
            )
        lines.append(
            f"\n온디바이스 추적기 현재 추정: active={state.current_step_id} (신뢰도={state.current_step_confidence:.2f})"
        )
        lines.append("첨부된 키프레임(시간순)을 보고 어느 단계가 끝났고 현재 어느 단계인지 JSON으로 답하세요.")
        if check_completion:
            lines.append("현재 단계의 완료 조건(뚜껑 닫힘, 도구 내려놓음 등)이 충족되었는지도 completion_condition_met에 표시하세요.")
        return "\n".join(lines)

    async def verify(
        self,
        sop: SOPGraph,
        state: StepTrackerState,
        keyframes_jpeg: list[bytes],
        trigger_ts: float,
        check_completion: bool = False,
    ) -> VLMVerificationResult:
        prompt = self._build_prompt(sop, state, check_completion=check_completion)
        resp = await self.client.chat_vision(
            system_prompt=BOUNDARY_SYSTEM_PROMPT,
            user_prompt=prompt,
            jpeg_images=keyframes_jpeg,
            max_tokens=256,
            json_mode=True,
        )
        now = time.time()
        try:
            parsed = _extract_json(resp["content"])
        except Exception:
            return VLMVerificationResult(
                tier=self.tier,
                trigger_ts=trigger_ts,
                response_ts=now,
                epoch=state.epoch,
                active_step_id=state.current_step_id,
                completed_step_ids=[],
                confidence=0.0,
                reason=f"JSON parse failed: {resp['content'][:120]}",
                latency_ms=resp["latency_ms"],
                input_tokens=resp["input_tokens"],
                output_tokens=resp["output_tokens"],
            )

        valid_ids = {s.id for s in sop.steps}
        active = parsed.get("active_step_id")
        if active not in valid_ids:
            active = state.current_step_id
        completed = [sid for sid in (parsed.get("completed_step_ids") or []) if sid in valid_ids]
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
        cond = parsed.get("completion_condition_met")
        if not isinstance(cond, bool):
            cond = None

        return VLMVerificationResult(
            tier=self.tier,
            trigger_ts=trigger_ts,
            response_ts=now,
            epoch=state.epoch,
            active_step_id=active,
            completed_step_ids=completed,
            confidence=conf,
            completion_condition_met=cond,
            reason=str(parsed.get("reason", ""))[:200],
            latency_ms=resp["latency_ms"],
            input_tokens=resp["input_tokens"],
            output_tokens=resp["output_tokens"],
        )
