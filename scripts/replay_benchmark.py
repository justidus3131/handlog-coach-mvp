#!/usr/bin/env python3
"""Offline 3-Tier Benchmark Replay Script (Phone vs Hub vs Upper-Bound).

Replays the exact same recorded video (+ optional voice transcripts JSON + ground-truth step labels JSON)
under configs/tiers/{phone,hub,upper}.yaml and computes all core KPIs:
  - Frame-level step tracking accuracy (target >= 85%)
  - On-device guidance latency p50/p95 (target <= 1000ms)
  - Tier 2 VLM latency p50/p95 (target <= 3000ms)
  - Omission questions count & false-positive rate per 10 min
  - Escalation call counts & calls/hour per tier (replacing CP2 60 calls/hr assumption)
  - External media bytes transmitted (target = 0 byte)

Ground-truth labels JSON format:
  [{"start_sec": 0.0, "end_sec": 25.0, "step_id": "step_1"}, ...]

Optional voice transcripts JSON format:
  [{"ts": 12.5, "text": "영점 사팔 그램"}, {"ts": 26.0, "text": "다음 단계"}]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handlog.core.config import load_config
from handlog.core.event_bus import SessionStore
from handlog.core.pipeline import HandLogPipeline
from handlog.core.schemas import RunMode, UserMode
from handlog.ingest.audio_source import FileAudioSource
from handlog.ingest.video_source import FileVideoSource
from handlog.sop.repository import SOPRepository


def lookup_gt_step(ts: float, gt_segments: list[dict[str, Any]]) -> str | None:
    for seg in gt_segments:
        if float(seg["start_sec"]) <= ts <= float(seg["end_sec"]):
            return str(seg["step_id"])
    return None


async def run_single_tier(
    tier: str,
    video_path: Path,
    sop_id: str,
    data_dir: Path,
    gt_segments: list[dict[str, Any]],
    transcripts: list[dict[str, Any]],
    user_mode: UserMode,
    allow_omission: bool,
    audio_wav: Path | None = None,
) -> dict[str, Any]:
    cfg = load_config(tier_profile=tier)
    sop_repo = SOPRepository(data_dir)
    sop = sop_repo.get(sop_id) or sop_repo.ensure_sample_exists()
    store = SessionStore(data_dir, session_id=f"bench_{tier}_{int(time.time())}")

    pipeline = HandLogPipeline(
        sop=sop,
        cfg=cfg,
        store=store,
        user_mode=user_mode,
        run_mode=RunMode.FULL_GUIDANCE,
        allow_omission_in_research=allow_omission,
        save_raw_video=False,
        await_escalation=True,  # deterministic offline evaluation
    )

    source = FileVideoSource(video_path, target_fps=float(cfg["perception"]["target_fps"]))
    transcripts_sorted = sorted(transcripts, key=lambda x: float(x["ts"]))
    tr_idx = 0

    audio_chunks = list(FileAudioSource(audio_wav, use_vad=True).chunks()) if (audio_wav and audio_wav.exists()) else []
    aud_idx = 0

    matched_frames = 0
    labeled_frames = 0
    frame_latencies_ms: list[float] = []
    omission_alerts = 0
    last_ts = 0.0

    for vf in source.frames():
        last_ts = vf.ts
        while tr_idx < len(transcripts_sorted) and float(transcripts_sorted[tr_idx]["ts"]) <= vf.ts:
            await pipeline.process_voice_text(str(transcripts_sorted[tr_idx]["text"]), ts=float(transcripts_sorted[tr_idx]["ts"]))
            tr_idx += 1

        while aud_idx < len(audio_chunks) and audio_chunks[aud_idx].ts <= vf.ts:
            chk = audio_chunks[aud_idx]
            evt = pipeline.stt_engine.transcribe_chunk(
                chk.pcm_float32, chk.ts, sop=pipeline.sop, current_step=pipeline.tracker.current_step
            )
            if evt and evt.raw_text:
                await pipeline.process_voice_text(evt.raw_text, ts=evt.ts)
            aud_idx += 1

        out = await pipeline.process_frame(vf.image_rgb, ts=vf.ts, frame_idx=vf.frame_idx)
        frame_latencies_ms.append(float(out["perception"]["pipeline_latency_ms"]))
        for g in out["guidances"]:
            if g["type"] == "omission_order_question":
                omission_alerts += 1

        gt_step = lookup_gt_step(vf.ts, gt_segments)
        if gt_step is not None:
            labeled_frames += 1
            if out["tracker_state"]["current_step_id"] == gt_step:
                matched_frames += 1

    summary = await pipeline.finalize()
    esc_events = [e.payload for e in store.read_events("escalation")]
    t2_lats = [float(e["latency_ms"]) for e in esc_events if e.get("tier") == 2 and float(e.get("latency_ms", 0)) > 0]

    duration_min = max(1e-3, last_ts / 60.0)
    accuracy = round(matched_frames / labeled_frames, 4) if labeled_frames > 0 else None

    return {
        "tier": tier,
        "session_id": store.session_id,
        "duration_sec": round(last_ts, 2),
        "labeled_frames": labeled_frames,
        "step_tracking_accuracy": accuracy,
        "accuracy_gate_pass": (accuracy >= 0.85) if accuracy is not None else None,
        "ondevice_latency_p50_ms": round(float(np.percentile(frame_latencies_ms, 50)), 2) if frame_latencies_ms else 0.0,
        "ondevice_latency_p95_ms": round(float(np.percentile(frame_latencies_ms, 95)), 2) if frame_latencies_ms else 0.0,
        "tier2_vlm_latency_p50_ms": round(float(np.percentile(t2_lats, 50)), 2) if t2_lats else None,
        "tier2_vlm_latency_p95_ms": round(float(np.percentile(t2_lats, 95)), 2) if t2_lats else None,
        "omission_questions_count": omission_alerts,
        "omission_per_10min": round(omission_alerts / (duration_min / 10.0), 2),
        "escalation_stats": summary["escalation_stats"],
        "privacy_audit": summary["privacy_audit"],
    }


def format_markdown_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "# 3설정(폰급 / 허브급 / 상한) 내부 비교 결과",
        "",
        "| 설정 | 단계 추적 정확도 | 온디바이스 지연 p95(ms) | ② VLM 지연 p95(ms) | ②/③/④ 호출 수 | 시간당 VLM 호출 | 외부 미디어 전송 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        acc = f"{r['step_tracking_accuracy']*100:.1f}%" if r["step_tracking_accuracy"] is not None else "라벨 없음"
        es = r["escalation_stats"]
        calls = f"{es['tier2_calls']} / {es['tier3_calls']} / {es['tier4_calls']}"
        t2_lat = f"{r['tier2_vlm_latency_p95_ms']:.0f}" if r["tier2_vlm_latency_p95_ms"] is not None else "-"
        ext_b = r["privacy_audit"]["external_media_bytes"]
        lines.append(
            f"| `{r['tier']}` | {acc} | {r['ondevice_latency_p95_ms']:.1f} | {t2_lat} | {calls} | {es['total_vlm_calls_per_hour']:.1f}/hr | {ext_b} byte |"
        )
    lines.append("")
    lines.append("> 참고: 폰 단독 및 35만 원급 엣지 허브의 실제 장치 지연(Latency)은 공개 벤치마크 수치로 추정해 보고서에 병기합니다.")
    return "\n".join(lines) + "\n"


async def async_main() -> None:
    parser = argparse.ArgumentParser(description="HandLog Coach 3-Tier Offline Benchmark")
    parser.add_argument("--video", type=Path, required=True, help="Recorded experiment MP4 path")
    parser.add_argument("--sop-id", type=str, default="wetlab_weighing_mixing_v1")
    parser.add_argument("--labels", type=Path, help="Ground-truth step timeline JSON path")
    parser.add_argument("--transcripts", type=Path, help="Optional timestamped voice transcript JSON path")
    parser.add_argument("--audio-wav", type=Path, help="Optional 16kHz mono WAV audio track for real faster-whisper replay")
    parser.add_argument("--tiers", nargs="+", default=["phone", "hub", "upper"], choices=["phone", "hub", "upper"])
    parser.add_argument("--mode", choices=["research", "onboarding"], default="onboarding")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/benchmarks"))
    args = parser.parse_args()

    gt_segments = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels and args.labels.exists() else []
    transcripts = (
        json.loads(args.transcripts.read_text(encoding="utf-8"))
        if args.transcripts and args.transcripts.exists()
        else []
    )

    results: list[dict[str, Any]] = []
    for tier in args.tiers:
        print(f"[Benchmark] Replaying {args.video} under tier='{tier}'...")
        res = await run_single_tier(
            tier=tier,
            video_path=args.video,
            sop_id=args.sop_id,
            data_dir=args.data_dir,
            gt_segments=gt_segments,
            transcripts=transcripts,
            user_mode=UserMode(args.mode),
            allow_omission=True,
            audio_wav=args.audio_wav,
        )
        results.append(res)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    json_path = args.output_dir / f"benchmark_{stamp}.json"
    md_path = args.output_dir / f"benchmark_{stamp}.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = format_markdown_table(results)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"\n[DONE] Saved JSON -> {json_path}\n[DONE] Saved Markdown -> {md_path}\n")
    print(md_text)


if __name__ == "__main__":
    asyncio.run(async_main())
