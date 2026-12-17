"""Automatic Lab Notebook generator exporting chronological tables to Markdown and Excel (.xlsx)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill

from handlog.core.event_bus import SessionStore
from handlog.core.schemas import SOPGraph


@dataclass
class NotebookRow:
    order: int
    step_id: str
    step_name: str
    started_ts: float | None = None
    ended_ts: float | None = None
    duration_sec: float | None = None
    metrics: list[dict[str, Any]] = field(default_factory=list)
    intentional_changes: list[str] = field(default_factory=list)
    memos: list[str] = field(default_factory=list)
    keyframes: list[str] = field(default_factory=list)
    completed: bool = False


def build_notebook_rows(sop: SOPGraph, store: SessionStore) -> list[NotebookRow]:
    """Reconstruct chronological step rows directly from events.jsonl."""
    events = store.read_events()
    row_map: dict[str, NotebookRow] = {
        s.id: NotebookRow(order=s.order, step_id=s.id, step_name=s.name) for s in sop.steps
    }

    last_state_payload: dict[str, Any] | None = None
    for evt in events:
        if evt.event_type == "tracker_state":
            last_state_payload = evt.payload
        elif evt.event_type == "keyframe_saved":
            sid = evt.payload.get("step_id")
            rel = evt.payload.get("rel_path")
            if sid in row_map and rel:
                row_map[sid].keyframes.append(str(rel))

    if last_state_payload:
        completed_set = set(last_state_payload.get("completed_steps") or [])
        timings = last_state_payload.get("step_timings") or {}
        for sid, row in row_map.items():
            row.completed = sid in completed_set
            tinfo = timings.get(sid)
            if tinfo:
                row.started_ts = tinfo.get("started_ts")
                row.ended_ts = tinfo.get("ended_ts")
                if row.started_ts is not None and row.ended_ts is not None:
                    row.duration_sec = round(max(0.0, float(row.ended_ts) - float(row.started_ts)), 1)

        for m in last_state_payload.get("recorded_metrics") or []:
            sid = m.get("step_id")
            if sid in row_map:
                row_map[sid].metrics.append(m)
                if m.get("intentional_change"):
                    prev_v = m.get("prev_value")
                    row_map[sid].intentional_changes.append(
                        f"{m.get('label')}: {prev_v} -> {m.get('value')}{m.get('unit')}"
                    )

        for memo in last_state_payload.get("memos") or []:
            sid = memo.get("step_id")
            txt = memo.get("text")
            if sid in row_map and txt:
                row_map[sid].memos.append(str(txt))

    return [row_map[s.id] for s in sorted(sop.steps, key=lambda x: x.order)]


def _fmt_ts(ts: float | None) -> str:
    if ts is None or ts <= 0:
        return "-"
    if ts > 1_000_000_000:
        return datetime.fromtimestamp(ts).strftime("%H:%M:%S")
    mins, secs = divmod(int(round(ts)), 60)
    return f"{mins:02d}:{secs:02d}"


def export_markdown_notebook(
    sop: SOPGraph,
    store: SessionStore,
    rows: list[NotebookRow] | None = None,
    next_run_tips: dict[str, list[str]] | None = None,
    diff_summary: str | None = None,
) -> Path:
    rows = rows if rows is not None else build_notebook_rows(sop, store)
    meta = store.read_meta()

    lines = [
        f"# 실험노트: {sop.title}",
        "",
        f"- **세션 ID**: `{store.session_id}`",
        f"- **SOP ID**: `{sop.sop_id}` (v{sop.version})",
        f"- **모드**: `{meta.get('user_mode', 'research')}` / `{meta.get('run_mode', 'full_guidance')}` / tier=`{meta.get('tier_profile', 'upper')}`",
        "",
        "## 단계별 수행 기록",
        "",
        "| 순서 | 단계 | 상태 | 시간 | 소요(초) | 기록 수치 | 의도적 변경 | 관찰 메모 | 키프레임 |",
        "| :---: | :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- |",
    ]

    for r in rows:
        status = "완료" if r.completed else "미확인"
        time_range = f"{_fmt_ts(r.started_ts)}~{_fmt_ts(r.ended_ts)}"
        dur = f"{r.duration_sec:.1f}" if r.duration_sec is not None else "-"
        metrics_str = "<br>".join(f"{m['label']}: {m['value']}{m['unit']}" for m in r.metrics) or "-"
        changes_str = "<br>".join(r.intentional_changes) or "-"
        memos_str = "<br>".join(r.memos) or "-"
        kfs_str = ", ".join(f"[사진{i+1}]({kf})" for i, kf in enumerate(r.keyframes[:3])) or "-"
        lines.append(
            f"| {r.order} | {r.step_name} | {status} | {time_range} | {dur} | {metrics_str} | {changes_str} | {memos_str} | {kfs_str} |"
        )

    if diff_summary:
        lines.extend(["", "## 이전 실험 비교 및 원인 후보 요약", "", diff_summary])

    if next_run_tips:
        lines.extend(["", "## 다음 회차 브리핑 주의 팁", ""])
        for sid, tips in next_run_tips.items():
            step = sop.get_step(sid)
            sname = step.name if step else sid
            for tip in tips:
                lines.append(f"- **{sname}**: {tip}")

    out_path = store.root / "notebook.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_excel_notebook(
    sop: SOPGraph,
    store: SessionStore,
    rows: list[NotebookRow] | None = None,
    diff_rows: list[dict[str, Any]] | None = None,
) -> Path:
    rows = rows if rows is not None else build_notebook_rows(sop, store)
    wb = Workbook()
    ws = wb.active
    ws.title = "실험노트"

    headers = ["순서", "단계", "완료여부", "시작", "종료", "소요시간(초)", "기록 수치", "의도적 변경", "관찰 메모", "키프레임"]
    ws.append(headers)

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for r_idx, r in enumerate(rows, start=2):
        metrics_str = "\n".join(f"{m['label']}: {m['value']}{m['unit']}" for m in r.metrics)
        changes_str = "\n".join(r.intentional_changes)
        memos_str = "\n".join(r.memos)
        kf_text = ", ".join(r.keyframes[:3])
        ws.append(
            [
                r.order,
                r.step_name,
                "완료" if r.completed else "미확인",
                _fmt_ts(r.started_ts),
                _fmt_ts(r.ended_ts),
                r.duration_sec if r.duration_sec is not None else "",
                metrics_str,
                changes_str,
                memos_str,
                kf_text,
            ]
        )
        for col_idx in range(1, len(headers) + 1):
            ws.cell(row=r_idx, column=col_idx).alignment = Alignment(vertical="top", wrap_text=True)

        # Embed first keyframe thumbnail if present
        if r.keyframes:
            kf_path = store.root / r.keyframes[0]
            if kf_path.exists():
                try:
                    xl_img = XLImage(str(kf_path))
                    xl_img.width = 120
                    xl_img.height = 90
                    ws.row_dimensions[r_idx].height = 72
                    ws.add_image(xl_img, f"J{r_idx}")
                except Exception:
                    pass

    widths = [8, 18, 10, 12, 12, 14, 26, 26, 30, 22]
    for col_idx, width in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = width

    if diff_rows:
        ws_diff = wb.create_sheet("이전실험비교")
        d_headers = ["단계", "이전 수치", "이번 수치", "이전 소요(초)", "이번 소요(초)", "소요 차이(초)", "순서 변경", "의도적 변경"]
        ws_diff.append(d_headers)
        for d in diff_rows:
            ws_diff.append(
                [
                    d.get("step_name", ""),
                    d.get("prev_metrics_str", "-"),
                    d.get("curr_metrics_str", "-"),
                    d.get("prev_duration_sec", ""),
                    d.get("curr_duration_sec", ""),
                    d.get("duration_delta_sec", ""),
                    "예" if d.get("order_changed") else "아니오",
                    d.get("intentional_changes_str", "-"),
                ]
            )

    out_path = store.root / "notebook.xlsx"
    wb.save(out_path)
    return out_path
