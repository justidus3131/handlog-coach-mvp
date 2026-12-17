"""Previous experiment step-aligned comparison, LLM root-cause summary, and next-run tips."""

from __future__ import annotations

import json
import re
from typing import Any

from handlog.addons.notebook_exporter import NotebookRow, build_notebook_rows
from handlog.core.event_bus import SessionStore
from handlog.core.schemas import SOPGraph
from handlog.vlm.adapter import OpenAICompatibleVLMClient


def compute_run_diff(
    sop: SOPGraph,
    prev_store: SessionStore,
    curr_store: SessionStore,
) -> list[dict[str, Any]]:
    """Align previous and current experiment logs by step name and compute metric/time/order deltas."""
    prev_rows = build_notebook_rows(sop, prev_store)
    curr_rows = build_notebook_rows(sop, curr_store)

    prev_by_name: dict[str, NotebookRow] = {r.step_name: r for r in prev_rows}
    curr_by_name: dict[str, NotebookRow] = {r.step_name: r for r in curr_rows}

    prev_order = [r.step_name for r in sorted(prev_rows, key=lambda x: x.started_ts or 1e18) if r.started_ts]
    curr_order = [r.step_name for r in sorted(curr_rows, key=lambda x: x.started_ts or 1e18) if r.started_ts]

    diff_rows: list[dict[str, Any]] = []
    for step in sop.steps:
        p = prev_by_name.get(step.name)
        c = curr_by_name.get(step.name)

        p_metrics = ", ".join(f"{m['label']}:{m['value']}{m['unit']}" for m in (p.metrics if p else [])) or "-"
        c_metrics = ", ".join(f"{m['label']}:{m['value']}{m['unit']}" for m in (c.metrics if c else [])) or "-"

        p_dur = p.duration_sec if p else None
        c_dur = c.duration_sec if c else None
        dur_delta = round(c_dur - p_dur, 1) if (p_dur is not None and c_dur is not None) else None

        p_pos = prev_order.index(step.name) if step.name in prev_order else None
        c_pos = curr_order.index(step.name) if step.name in curr_order else None
        order_changed = (p_pos is not None and c_pos is not None and p_pos != c_pos)

        diff_rows.append(
            {
                "step_id": step.id,
                "step_name": step.name,
                "prev_metrics_str": p_metrics,
                "curr_metrics_str": c_metrics,
                "metrics_changed": p_metrics != c_metrics,
                "prev_duration_sec": p_dur,
                "curr_duration_sec": c_dur,
                "duration_delta_sec": dur_delta,
                "order_changed": order_changed,
                "intentional_changes_str": "; ".join(c.intentional_changes) if (c and c.intentional_changes) else "-",
                "memos": c.memos if c else [],
            }
        )
    return diff_rows


async def summarize_diff_and_tips(
    sop: SOPGraph,
    diff_rows: list[dict[str, Any]],
    curr_rows: list[NotebookRow],
    vlm_client: OpenAICompatibleVLMClient | None = None,
) -> dict[str, Any]:
    """Generate root-cause candidates and next-run briefing tips (Tier 3 LLM + heuristic fallback)."""
    if vlm_client is not None:
        prompt = (
            f"SOP: {sop.title}\n"
            f"이전 실험과 이번 실험의 단계별 차이표:\n{json.dumps(diff_rows, ensure_ascii=False, indent=2)}\n\n"
            "반드시 아래 JSON으로만 답하세요:\n"
            '{"cause_summary": "차이 원인 후보 2~3줄 요약", "next_run_tips": {"step_1": ["다음 회차 브리핑용 짧은 주의점"]}}'
        )
        try:
            resp = await vlm_client.chat_text(
                system_prompt="실험 비교 분석가로서 간결한 한국어 JSON만 출력하세요.",
                user_prompt=prompt,
                max_tokens=512,
                json_mode=True,
            )
            m = re.search(r"\{.*\}", resp["content"], flags=re.DOTALL)
            parsed = json.loads(m.group(0) if m else resp["content"])
            return {
                "cause_summary": str(parsed.get("cause_summary", "")),
                "next_run_tips": parsed.get("next_run_tips") or {},
                "used_llm": True,
            }
        except Exception:
            pass

    # Deterministic fallback summary
    causes: list[str] = []
    tips: dict[str, list[str]] = {}
    for d in diff_rows:
        if d["metrics_changed"]:
            causes.append(f"[{d['step_name']}] 수치 변동 ({d['prev_metrics_str']} -> {d['curr_metrics_str']})")
            tips.setdefault(d["step_id"], []).append(f"지난 회차 수치({d['curr_metrics_str']}) 기준 확인 필요")
        if d["duration_delta_sec"] is not None and abs(d["duration_delta_sec"]) >= 30.0:
            sign = "+" if d["duration_delta_sec"] > 0 else ""
            causes.append(f"[{d['step_name']}] 소요시간 차이 ({sign}{d['duration_delta_sec']}초)")
        if d["order_changed"]:
            causes.append(f"[{d['step_name']}] 수행 순서가 이전 실험과 다름")
            tips.setdefault(d["step_id"], []).append("이전 회차와 수행 순서 차이 주의")

    for r in curr_rows:
        if not r.completed:
            tips.setdefault(r.step_id, []).append(f"{r.step_name} 완료 확인 및 기록 누락 주의")

    summary = "\n".join(f"- {c}" for c in causes) if causes else "이전 실험과 주요 수치·순서 차이가 없습니다."
    return {"cause_summary": summary, "next_run_tips": tips, "used_llm": False}
