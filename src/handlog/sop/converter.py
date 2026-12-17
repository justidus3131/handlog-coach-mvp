"""Converts raw SOP text into a structured SOPGraph (LLM 1-shot + heuristic fallback)."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from handlog.core.schemas import (
    MetricSpec,
    SafetyReminderSpec,
    SOPGraph,
    SOPStep,
    ToolSpec,
)

# Built-in Korean -> English open-vocabulary prompt dictionary for reliable YOLOE detection
KO_TO_VISUAL_PROMPTS: dict[str, tuple[list[str], str]] = {
    "스패튀라": (["metal spatula", "lab scoop"], "solid_tool"),
    "약수저": (["metal spatula", "lab scoop"], "solid_tool"),
    "피펫": (["micropipette", "pipette"], "liquid_tool"),
    "마이크로피펫": (["micropipette", "pipette"], "liquid_tool"),
    "스포이드": (["dropper", "pipette"], "liquid_tool"),
    "저울": (["digital scale", "analytical balance"], "equipment"),
    "전자저울": (["digital scale", "analytical balance"], "equipment"),
    "비커": (["glass beaker", "beaker"], "vessel"),
    "플라스크": (["erlenmeyer flask", "glass flask"], "vessel"),
    "바이알": (["small glass vial", "sample vial"], "vessel"),
    "튜브": (["centrifuge tube", "test tube"], "vessel"),
    "코니칼튜브": (["conical centrifuge tube", "plastic tube"], "vessel"),
    "원심분리기": (["lab centrifuge", "centrifuge"], "equipment"),
    "교반기": (["magnetic stirrer", "hot plate stirrer"], "equipment"),
    "볼텍스": (["vortex mixer"], "equipment"),
    "초음파세척기": (["ultrasonic cleaner", "sonicator"], "equipment"),
    "핫플레이트": (["hot plate", "magnetic stirrer"], "equipment"),
    "오븐": (["laboratory oven", "drying oven"], "equipment"),
    "핀셋": (["metal tweezers", "forceps"], "solid_tool"),
    "주사기": (["plastic syringe", "syringe"], "liquid_tool"),
    "필터": (["syringe filter", "membrane filter"], "consumable"),
    "칭량지": (["weighing paper", "weigh boat"], "consumable"),
    "칭량보트": (["weigh boat", "plastic weighing dish"], "consumable"),
    "세척병": (["wash bottle", "squeeze bottle"], "liquid_tool"),
    "메스실린더": (["graduated cylinder"], "vessel"),
    "커넥터": (["electrical connector", "wire connector"], "assembly_part"),
    "드라이버": (["screwdriver"], "assembly_tool"),
    "마우스": (["computer mouse", "black mouse"], "solid_tool"),
    "머그컵": (["white mug", "coffee mug"], "vessel"),
    "연구노트": (["notebook", "lab notebook"], "consumable"),
    "펜": (["pen", "marker"], "writing_tool"),
}

# Transparent/low-contrast vessels flagged in review UI (Day 1 finding: clear bottle recall ~11.9%)
TRANSPARENT_RISK_TOOLS: set[str] = {"비커", "플라스크", "바이알", "튜브", "메스실린더", "물병"}

SOP_CONVERSION_SYSTEM_PROMPT = """당신은 웻랩 및 현장 SOP(표준작업절차)를 구조화된 JSON 절차 그래프로 변환하는 어시스턴트입니다.
반드시 유효한 JSON 객체만 출력하세요. 마크다운 코드블록이나 설명을 붙이지 마세요.

출력 스키마:
{
  "title": "절차 제목",
  "steps": [
    {
      "id": "step_1",
      "order": 1,
      "name": "짧은 단계 이름 (예: 시약 정량)",
      "description": "단계 상세 설명",
      "prerequisites": [],
      "target_tools": [
        {
          "ko_name": "한국어 도구명",
          "visual_prompts": ["concise English visual phrase for open-vocab object detection"],
          "distinct_group": "solid_tool | liquid_tool | vessel | equipment | assembly_tool | general"
        }
      ],
      "work_zone": "balance_zone | mixing_zone | heating_zone | general_bench",
      "cautions": ["안전 또는 품질 주의사항"],
      "required_metrics": [
        {"key": "mass_a", "label": "시약 A 질량", "unit": "g", "tolerance_pct": 5.0}
      ],
      "timer_sec": null,
      "safety_reminders": [{"interval_sec": 300, "message": "산소 농도 확인하세요"}],
      "completion_cue": "이 단계가 끝났음을 시각적으로 확인할 수 있는 상태 설명"
    }
  ]
}"""


def create_sample_wetlab_sop() -> SOPGraph:
    """Default non-confidential wet-lab SOP (reagent weighing & mixing) for demo and testing."""
    return SOPGraph(
        sop_id="wetlab_weighing_mixing_v1",
        title="시약 정량 및 혼합 일반 절차 (샘플)",
        version=1,
        raw_text=(
            "1. 시약 정량: 전자저울 영점을 확인하고 스패튀라로 시약 A 0.50g을 칭량지에 정량한다.\n"
            "2. 용매 분주: 마이크로피펫으로 증류수 10mL를 비커에 분주한다.\n"
            "3. 교반 혼합: 시약을 비커에 투입하고 교반기에서 500rpm으로 3분간 교반한다.\n"
            "4. 열처리 안정화: 핫플레이트 60도에서 10분간 유지하며 용해 상태를 관찰한다."
        ),
        steps=[
            SOPStep(
                id="step_1",
                order=1,
                name="시약 정량",
                description="전자저울 영점을 확인하고 스패튀라로 시약 A를 정량한다.",
                prerequisites=[],
                target_tools=[
                    ToolSpec(ko_name="스패튀라", visual_prompts=["metal spatula", "lab scoop"], distinct_group="solid_tool"),
                    ToolSpec(ko_name="전자저울", visual_prompts=["digital scale", "analytical balance"], distinct_group="equipment"),
                ],
                work_zone="balance_zone",
                cautions=["저울 영점 확인하세요"],
                required_metrics=[
                    MetricSpec(key="reagent_a_mass", label="시약 A 투입량", unit="g", prev_value=0.48, tolerance_pct=5.0)
                ],
                completion_cue="칭량 완료 후 스패튀라를 내려놓고 저울 앞을 떠남",
            ),
            SOPStep(
                id="step_2",
                order=2,
                name="용매 분주",
                description="피펫으로 용매를 비커에 정확히 분주한다.",
                prerequisites=["step_1"],
                target_tools=[
                    ToolSpec(ko_name="피펫", visual_prompts=["micropipette", "pipette"], distinct_group="liquid_tool"),
                    ToolSpec(ko_name="비커", visual_prompts=["glass beaker", "beaker"], distinct_group="vessel"),
                ],
                work_zone="pipetting_zone",
                cautions=["피펫 팁 체결 상태를 확인하세요"],
                required_metrics=[
                    MetricSpec(key="solvent_vol", label="용매 부피", unit="mL", prev_value=10.0, tolerance_pct=5.0)
                ],
                completion_cue="피펫을 거치대에 내려놓음",
            ),
            SOPStep(
                id="step_3",
                order=3,
                name="교반 혼합",
                description="정량한 시약을 비커에 넣고 교반기에서 균일하게 혼합한다.",
                prerequisites=["step_1", "step_2"],
                target_tools=[
                    ToolSpec(ko_name="비커", visual_prompts=["glass beaker", "beaker"], distinct_group="vessel"),
                    ToolSpec(ko_name="교반기", visual_prompts=["magnetic stirrer", "hot plate stirrer"], distinct_group="equipment"),
                ],
                work_zone="mixing_zone",
                cautions=["교반 바가 튀지 않게 서서히 RPM을 올리세요"],
                required_metrics=[
                    MetricSpec(key="stir_rpm", label="교반 속도", unit="rpm", prev_value=500.0, tolerance_pct=10.0)
                ],
                timer_sec=180.0,
                completion_cue="교반기 위 비커가 안정적으로 회전 중이거나 교반 종료 후 비커를 내림",
            ),
            SOPStep(
                id="step_4",
                order=4,
                name="열처리 안정화",
                description="핫플레이트에서 설정 온도로 열처리하며 상태를 기록한다.",
                prerequisites=["step_3"],
                target_tools=[
                    ToolSpec(ko_name="핫플레이트", visual_prompts=["hot plate", "magnetic stirrer"], distinct_group="equipment"),
                    ToolSpec(ko_name="바이알", visual_prompts=["small glass vial", "sample vial"], distinct_group="vessel"),
                ],
                work_zone="heating_zone",
                cautions=["열판 화상에 주의하고 온도를 확인하세요"],
                required_metrics=[
                    MetricSpec(key="heat_temp", label="열처리 온도", unit="°C", prev_value=60.0, tolerance_pct=5.0)
                ],
                timer_sec=600.0,
                safety_reminders=[SafetyReminderSpec(interval_sec=300.0, message="온도와 환기 상태를 확인하세요")],
                completion_cue="열처리 완료 후 시료를 내리고 안전 위치로 이동함",
            ),
        ],
    )


def _extract_json_block(text: str) -> str:
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    if fence:
        return fence.group(1)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def parse_sop_heuristic(raw_text: str, title: str = "사용자 SOP", sop_id: str | None = None) -> SOPGraph:
    """Fast deterministic fallback parser when LLM server is unavailable."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    step_lines: list[str] = []
    for ln in lines:
        if re.match(r"^(\d+[\.\)]\s*|[-*]\s*|단계\s*\d+)", ln):
            step_lines.append(re.sub(r"^(\d+[\.\)]\s*|[-*]\s*|단계\s*\d+[:\.]?\s*)", "", ln))
        elif step_lines:
            step_lines[-1] = f"{step_lines[-1]} {ln}"
        else:
            step_lines.append(ln)

    steps: list[SOPStep] = []
    for idx, desc in enumerate(step_lines, start=1):
        step_id = f"step_{idx}"
        # Extract short name before ':' or first 2 words
        if ":" in desc:
            name_part, detail_part = desc.split(":", 1)
            name = name_part.strip()[:30]
            detail = detail_part.strip()
        else:
            name = " ".join(desc.split()[:3])[:30]
            detail = desc

        tools: list[ToolSpec] = []
        seen_tools: set[str] = set()
        # Sort longest Korean tool name first so '전자저울' matches before '저울'
        for ko in sorted(KO_TO_VISUAL_PROMPTS.keys(), key=len, reverse=True):
            prompts, group = KO_TO_VISUAL_PROMPTS[ko]
            if ko in desc and ko not in seen_tools:
                # Avoid adding shorter substring alias if a more specific tool with same group is already added
                if any(ko in existing for existing in seen_tools):
                    continue
                tools.append(ToolSpec(ko_name=ko, visual_prompts=prompts, distinct_group=group))
                seen_tools.add(ko)

        metrics: list[MetricSpec] = []
        unit_matches = re.findall(r"(\d+(?:\.\d+)?)\s*(mg|g|kg|uL|µL|mL|L|°C|도|rpm|bar|ppm|%)", desc, flags=re.IGNORECASE)
        for m_idx, (val_str, unit_raw) in enumerate(unit_matches):
            unit = "°C" if unit_raw == "도" else unit_raw
            metrics.append(
                MetricSpec(
                    key=f"step_{idx}_metric_{m_idx+1}",
                    label=f"{name} 수치({unit})",
                    unit=unit,
                    prev_value=None,
                )
            )

        timer_sec: float | None = None
        t_min = re.search(r"(\d+(?:\.\d+)?)\s*분", desc)
        t_sec = re.search(r"(\d+(?:\.\d+)?)\s*초", desc)
        if t_min:
            timer_sec = float(t_min.group(1)) * 60.0
        elif t_sec:
            timer_sec = float(t_sec.group(1))

        cautions: list[str] = []
        for kw in ("주의", "확인", "영점", "화상", "산소", "장갑"):
            if kw in desc:
                cautions.append(detail[:80])
                break

        work_zone = "general_bench"
        if any(k in desc for k in ("저울", "정량", "칭량")):
            work_zone = "balance_zone"
        elif any(k in desc for k in ("교반", "혼합")):
            work_zone = "mixing_zone"
        elif any(k in desc for k in ("열처리", "가열", "핫플레이트", "온도")):
            work_zone = "heating_zone"
        elif any(k in desc for k in ("피펫", "분주")):
            work_zone = "pipetting_zone"

        steps.append(
            SOPStep(
                id=step_id,
                order=idx,
                name=name or f"단계 {idx}",
                description=detail,
                prerequisites=[f"step_{idx - 1}"] if idx > 1 else [],
                target_tools=tools,
                work_zone=work_zone,
                cautions=cautions,
                required_metrics=metrics,
                timer_sec=timer_sec,
                completion_cue=f"{name} 작업 완료 후 도구를 내려놓음",
            )
        )

    return SOPGraph(
        sop_id=sop_id or f"sop_{uuid.uuid4().hex[:8]}",
        title=title,
        raw_text=raw_text,
        steps=steps,
    )


async def convert_sop_with_llm(
    raw_text: str,
    vlm_client: Any | None = None,
    title: str = "사용자 SOP",
    sop_id: str | None = None,
    fallback_to_heuristic: bool = True,
) -> SOPGraph | None:
    """Convert raw SOP text using LLM (1x before run), optionally falling back to heuristic parser."""
    if vlm_client is not None:
        try:
            resp = await vlm_client.chat_text(
                system_prompt=SOP_CONVERSION_SYSTEM_PROMPT,
                user_prompt=f"다음 SOP를 절차 그래프 JSON으로 변환하세요:\n\n{raw_text}",
                max_tokens=1536,
            )
            raw_json = _extract_json_block(resp["content"])
            data = json.loads(raw_json)
            data["sop_id"] = sop_id or f"sop_{uuid.uuid4().hex[:8]}"
            data["raw_text"] = raw_text
            if not data.get("title"):
                data["title"] = title
            graph = SOPGraph.model_validate(data)
            if graph.steps:
                return graph
        except Exception:
            pass

    if not fallback_to_heuristic:
        return None
    return parse_sop_heuristic(raw_text, title=title, sop_id=sop_id)
