"""Tier 3 Voice Q&A assistant grounded strictly in current step, SOP text, and prior lab notes."""

from __future__ import annotations

import json
import re
from typing import Any

from handlog.core.schemas import SOPGraph, StepTrackerState
from handlog.vlm.adapter import OpenAICompatibleVLMClient

QA_SYSTEM_PROMPT = """당신은 연구실 실험 코치입니다. 제공된 SOP와 이전 실험 노트 범위 안에서만 간결하고 정확하게 한국어로 답하세요.
추측하거나 외부 논문 지식을 지어내지 말고, 근거가 없으면 "현재 SOP와 이전 노트에는 해당 내용이 없습니다"라고 답하세요.
반드시 JSON으로만 응답하세요:
{"answer": "이어폰으로 들을 1~2문장 핵심 답변", "citation": "근거 출처 (예: SOP 1단계 주의사항 / 이전 실험 노트)"}"""


class VoiceQAAssistant:
    def __init__(
        self,
        client: OpenAICompatibleVLMClient | None,
        fallback_client: OpenAICompatibleVLMClient | None = None,
    ) -> None:
        self.client = client
        self.fallback_client = fallback_client

    async def answer_question(
        self,
        question: str,
        sop: SOPGraph,
        state: StepTrackerState,
        previous_notes_text: str = "",
    ) -> dict[str, Any]:
        cur_step = sop.get_step(state.current_step_id) if state.current_step_id else None
        step_label = f"{cur_step.order}단계 {cur_step.name}" if cur_step else "진행 중"

        clients = [c for c in (self.client, self.fallback_client) if c is not None]
        if not clients:
            return self._local_fallback(question, sop, cur_step)

        sop_summary = "\n".join(
            f"- {s.order}단계 {s.name}: {s.description} | 주의: {', '.join(s.cautions) or '없음'}"
            for s in sop.steps
        )
        user_prompt = (
            f"현재 진행 중인 단계: {step_label}\n"
            f"질문: {question}\n\n"
            f"[SOP 원문 및 단계]\n{sop_summary}\n\n"
            f"[이전 실험 노트 요약]\n{previous_notes_text or '이전 기록 없음'}"
        )

        for cli in clients:
            try:
                resp = await cli.chat_text(
                    system_prompt=QA_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    max_tokens=320,
                    json_mode=True,
                )
                cleaned = resp["content"].strip()
                m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
                data = json.loads(m.group(0) if m else cleaned)
                return {
                    "answer": str(data.get("answer") or cleaned)[:300],
                    "citation": str(data.get("citation") or f"SOP {step_label}"),
                    "latency_ms": resp["latency_ms"],
                    "input_tokens": resp["input_tokens"],
                    "output_tokens": resp["output_tokens"],
                    "used_llm": True,
                    "model": resp.get("model", ""),
                }
            except Exception:
                continue

        return self._local_fallback(question, sop, cur_step)

    def _local_fallback(self, question: str, sop: SOPGraph, cur_step: Any) -> dict[str, Any]:
        if cur_step:
            caution_txt = " ".join(cur_step.cautions) if cur_step.cautions else cur_step.description
            prev_vals = ", ".join(
                f"{m.label} 지난번 {m.prev_value}{m.unit}" for m in cur_step.required_metrics if m.prev_value is not None
            )
            answer = f"{cur_step.name} 단계입니다. {caution_txt}"
            if prev_vals:
                answer = f"{answer} ({prev_vals})"
            return {
                "answer": answer[:240],
                "citation": f"SOP {cur_step.order}단계 [{cur_step.name}]",
                "latency_ms": 1.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "used_llm": False,
            }
        return {
            "answer": "현재 SOP에서 해당 단계 정보를 찾지 못했습니다.",
            "citation": sop.title,
            "latency_ms": 1.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "used_llm": False,
        }
