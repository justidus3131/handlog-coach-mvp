#!/usr/bin/env python3
"""Day 1 (12/3) Gate 1 Feasibility Test Script.

Tests the 3 primary technical risks on recorded Android phone videos/photos:
  1. Nitrile-gloved hand detection rate (target >= 90%) & thumb gesture accuracy (target >= 90% of 20 trials)
  2. Open-vocabulary lab tool recall via YOLOE text prompts (target >= 80%)
  3. 2B VLM comparison (e.g., qwen3-vl:2b vs cosmos-reason2-2b) on lab tool keyframes (latency <= 3s)

Usage examples:
  uv run python scripts/day1_feasibility_test.py \
      --glove-video data/day1/glove_hands.mp4 \
      --thumb-trials 20 \
      --tool-video data/day1/lab_tools.mp4 \
      --tools "metal spatula,pipette,beaker,digital scale,vial" \
      --vlm-images data/day1/frame1.jpg data/day1/frame2.jpg \
      --vlm-models qwen3-vl:2b cosmos-reason2-2b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly without editable install
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handlog.core.config import load_config
from handlog.core.privacy_guard import PrivacyGuard
from handlog.core.schemas import GestureType, SOPGraph, SOPStep, ToolSpec
from handlog.ingest.video_source import FileVideoSource, encode_rgb_to_jpeg
from handlog.perception.hand_tracker import MediaPipeHandTracker
from handlog.perception.tool_detector import YOLOEToolDetector
from handlog.vlm.adapter import OpenAICompatibleVLMClient


def run_glove_test(
    video_path: Path,
    expected_thumb_trials: int,
    conf_thresholds: list[float],
    clahe: bool,
    gesture_model_path: Path,
) -> dict[str, Any]:
    """Measure hand detection rate and confirmed thumb gesture count on gloved-hand video."""
    results_by_conf: dict[str, Any] = {}
    for conf in conf_thresholds:
        tracker = MediaPipeHandTracker(
            min_hand_detection_confidence=conf,
            min_tracking_confidence=conf,
            clahe_preprocess=clahe,
            thumb_debounce_sec=0.45,
            gesture_model_path=gesture_model_path,
        )
        source = FileVideoSource(video_path, target_fps=12.0)
        total_frames = 0
        detected_frames = 0
        thumb_up_events = 0
        thumb_down_events = 0
        thumb_timestamps: list[dict[str, Any]] = []
        prev_confirmed = GestureType.NONE
        latencies_ms: list[float] = []

        for vf in source.frames():
            t0 = time.perf_counter()
            hands, _, _, confirmed = tracker.process(vf.image_rgb, vf.ts)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_frames += 1
            if hands:
                detected_frames += 1
            if confirmed in {GestureType.THUMB_UP, GestureType.THUMB_DOWN} and confirmed != prev_confirmed:
                if confirmed == GestureType.THUMB_UP:
                    thumb_up_events += 1
                else:
                    thumb_down_events += 1
                thumb_timestamps.append({"ts": round(vf.ts, 2), "gesture": confirmed.value})
            prev_confirmed = confirmed

        backend_used = tracker._backend
        tracker.close()

        thumb_events = thumb_up_events + thumb_down_events
        det_rate = (detected_frames / total_frames) if total_frames else 0.0
        thumb_rate = min(1.0, thumb_events / max(1, expected_thumb_trials)) if expected_thumb_trials > 0 else None
        results_by_conf[f"conf_{conf:.2f}"] = {
            "backend": backend_used,
            "total_frames": total_frames,
            "detected_frames": detected_frames,
            "hand_detection_rate": round(det_rate, 4),
            "hand_gate_pass": det_rate >= 0.90,
            "thumb_up_events": thumb_up_events,
            "thumb_down_events": thumb_down_events,
            "thumb_events_detected": thumb_events,
            "expected_thumb_trials": expected_thumb_trials,
            "thumb_recognition_rate": round(thumb_rate, 4) if thumb_rate is not None else None,
            "thumb_gate_pass": (thumb_rate >= 0.90) if thumb_rate is not None else None,
            "thumb_timestamps": thumb_timestamps,
            "avg_inference_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        }

    best_key = max(results_by_conf, key=lambda k: results_by_conf[k]["hand_detection_rate"])
    best = results_by_conf[best_key]

    # Also test YOLOE-seg gloved-hand + silhouette thumb fallback (crucial for white nitrile gloves)
    yoloe_glove_stats: dict[str, Any] | None = None
    try:
        dummy_sop = SOPGraph(sop_id="glove_fallback", title="Glove Hand Test", steps=[])
        ydet = YOLOEToolDetector(conf_threshold=0.15, include_glove_hand_prompts=True)
        ydet.configure_for_sop(dummy_sop)
        htrk = MediaPipeHandTracker(thumb_debounce_sec=0.40)
        ysrc = FileVideoSource(video_path, target_fps=10.0)
        ytot, yhit = 0, 0
        y_thumb_up, y_thumb_down = 0, 0
        y_thumb_ts: list[dict[str, Any]] = []
        prev_y_conf = GestureType.NONE
        ylats: list[float] = []
        for vf in ysrc.frames():
            t0 = time.perf_counter()
            _, glove_hands = ydet.detect_with_hands(vf.image_rgb)
            hands_syn, _, _, confirmed = htrk.synthesize_from_boxes(glove_hands, vf.ts)
            ylats.append((time.perf_counter() - t0) * 1000.0)
            ytot += 1
            if hands_syn:
                yhit += 1
            if confirmed in {GestureType.THUMB_UP, GestureType.THUMB_DOWN} and confirmed != prev_y_conf:
                if confirmed == GestureType.THUMB_UP:
                    y_thumb_up += 1
                else:
                    y_thumb_down += 1
                y_thumb_ts.append({"ts": round(vf.ts, 2), "gesture": confirmed.value})
            prev_y_conf = confirmed
        yrate = round(yhit / max(1, ytot), 4)
        y_thumb_total = y_thumb_up + y_thumb_down
        y_thumb_rate = (
            round(min(1.0, y_thumb_total / max(1, expected_thumb_trials)), 4) if expected_thumb_trials > 0 else None
        )
        yoloe_glove_stats = {
            "total_frames": ytot,
            "detected_frames": yhit,
            "hand_detection_rate": yrate,
            "hand_gate_pass": yrate >= 0.90,
            "thumb_up_events": y_thumb_up,
            "thumb_down_events": y_thumb_down,
            "thumb_events_detected": y_thumb_total,
            "expected_thumb_trials": expected_thumb_trials,
            "thumb_recognition_rate": y_thumb_rate,
            "thumb_gate_pass": (y_thumb_rate >= 0.90) if y_thumb_rate is not None else None,
            "thumb_timestamps": y_thumb_ts,
            "avg_inference_ms": round(sum(ylats) / max(1, len(ylats)), 2),
        }
    except Exception as exc:
        yoloe_glove_stats = {"error": str(exc)}

    hybrid_pass = best["hand_gate_pass"] or bool(yoloe_glove_stats and yoloe_glove_stats.get("hand_gate_pass"))
    hybrid_thumb_pass = bool(best.get("thumb_gate_pass")) or bool(
        yoloe_glove_stats and yoloe_glove_stats.get("thumb_gate_pass")
    )
    return {
        "video": str(video_path),
        "best_mediapipe_setting": best_key,
        "best_mediapipe_rate": best["hand_detection_rate"],
        "yoloe_gloved_hand_fallback": yoloe_glove_stats,
        "gate_pass_mediapipe_only": best["hand_gate_pass"],
        "gate_pass_hybrid_hand": hybrid_pass,
        "gate_pass_hybrid_thumb": hybrid_thumb_pass,
        "fallback_recommendation": (
            "PASS - MediaPipe 장갑 손·제스처 인식 정상."
            if (best["hand_gate_pass"] and best.get("thumb_gate_pass"))
            else (
                "HYBRID FULL PASS (YOLOE-seg 하이브리드로 장갑 손 ≥90% 및 엄지 제스처 ≥90% 모두 복구 완료)"
                if (hybrid_pass and hybrid_thumb_pass)
                else (
                    "HYBRID HAND PASS (손 위치/파지=YOLOE 90%+ 복구, 엄지 제스처는 음성 확인 병행)"
                    if hybrid_pass
                    else "GATE FAIL (<90%) - 음성 단계 전환 및 음성 응답 우선 모드로 즉시 조정 필요."
                )
            )
        ),
        "details": results_by_conf,
    }


def run_tool_test(video_path: Path, tools_csv: str, model_name: str, conf: float) -> dict[str, Any]:
    """Measure open-vocabulary YOLOE detection recall across SOP lab tools."""
    prompts = [t.strip() for t in tools_csv.split(",") if t.strip()]
    sop = SOPGraph(
        sop_id="day1_test",
        title="Day 1 Tool Test",
        steps=[
            SOPStep(
                id="s1",
                order=1,
                name="도구 테스트",
                target_tools=[ToolSpec(ko_name=p, visual_prompts=[p]) for p in prompts],
            )
        ],
    )
    detector = YOLOEToolDetector(model_name=model_name, conf_threshold=conf)
    detector.configure_for_sop(sop)

    source = FileVideoSource(video_path, target_fps=6.0)
    total_frames = 0
    frames_with_any_tool = 0
    per_tool_frames: dict[str, int] = {p: 0 for p in prompts}
    latencies_ms: list[float] = []

    for vf in source.frames():
        t0 = time.perf_counter()
        dets = detector.detect(vf.image_rgb)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_frames += 1
        seen_in_frame = {d.ko_name for d in dets}
        if seen_in_frame:
            frames_with_any_tool += 1
        for name in seen_in_frame:
            per_tool_frames[name] = per_tool_frames.get(name, 0) + 1

    any_recall = (frames_with_any_tool / total_frames) if total_frames else 0.0
    per_tool_rate = {k: round(v / max(1, total_frames), 4) for k, v in per_tool_frames.items()}
    return {
        "video": str(video_path),
        "model": model_name,
        "prompts": prompts,
        "total_frames": total_frames,
        "frames_with_any_tool_rate": round(any_recall, 4),
        "per_tool_frame_presence_rate": per_tool_rate,
        "avg_inference_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "gate_pass_proxy": any_recall >= 0.80,
        "note": "정확한 재현율 계산을 위해 프레임별 GT 도구가 화면에 있는 구간 기준 재확인 권장 (목표 >= 80%).",
    }


def run_vlm_comparison(
    image_paths: list[Path],
    base_url: str,
    api_key: str,
    models: list[str],
) -> dict[str, Any]:
    """Benchmark candidate 2B VLM models on lab images for JSON compliance and <=3s latency."""
    from PIL import Image, ImageOps
    import numpy as np

    jpegs = []
    for p in image_paths:
        with Image.open(p) as img:
            img = ImageOps.exif_transpose(img)
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            jpegs.append(encode_rgb_to_jpeg(rgb, max_side=640, quality=80))

    guard = PrivacyGuard(allow_external_media=False, allow_external_text=False)
    prompt = (
        "당신은 웻랩 실험 보조 VLM입니다. 제공된 사진에서 보이는 실험 도구와 현재 수행 중인 작업을 "
        "반드시 JSON 형식으로만 답하세요: "
        '{"visible_tools": ["..."], "inferred_action": "...", "confidence": 0.0}'
    )

    comparison: dict[str, Any] = {}
    for model in models:
        client = OpenAICompatibleVLMClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            privacy_guard=guard,
            timeout_sec=30.0,
        )
        t0 = time.perf_counter()
        try:
            resp = client.chat_vision_sync(
                system_prompt="Respond strictly with valid JSON.",
                user_prompt=prompt,
                jpeg_images=jpegs,
                max_tokens=256,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            parsed_json = None
            json_ok = False
            try:
                parsed_json = json.loads(resp["content"])
                json_ok = True
            except json.JSONDecodeError:
                json_ok = False
            comparison[model] = {
                "status": "ok",
                "latency_ms": round(latency_ms, 1),
                "latency_gate_pass": latency_ms <= 3000.0,
                "valid_json": json_ok,
                "parsed": parsed_json,
                "raw_text": resp["content"][:500],
                "input_tokens": resp.get("input_tokens", 0),
                "output_tokens": resp.get("output_tokens", 0),
            }
        except Exception as exc:
            comparison[model] = {
                "status": "error",
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

    return {
        "images": [str(p) for p in image_paths],
        "base_url": base_url,
        "privacy_audit": guard.summary(),
        "models": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HandLog Coach Day 1 Gate 1 Feasibility Test")
    parser.add_argument("--glove-video", type=Path, help="MP4 video of nitrile-gloved hands & thumb gestures")
    parser.add_argument("--thumb-trials", type=int, default=20, help="Number of intentional thumb gesture trials")
    parser.add_argument("--gesture-model", type=Path, default=Path("models/gesture_recognizer.task"))
    parser.add_argument("--clahe", action="store_true", help="Enable CLAHE contrast enhancement for dark gloves")
    parser.add_argument("--tool-video", type=Path, help="MP4 video containing SOP lab tools")
    parser.add_argument(
        "--tools",
        type=str,
        default="metal spatula,pipette,beaker,digital scale,vial",
        help="Comma-separated English visual tool prompts for YOLOE",
    )
    parser.add_argument("--yoloe-model", type=str, default="yoloe-11s-seg.pt")
    parser.add_argument("--vlm-images", type=Path, nargs="*", help="Lab tool photo paths for 2B VLM benchmark")
    parser.add_argument("--vlm-models", type=str, nargs="*", default=["qwen3-vl:2b"])
    parser.add_argument("--vlm-base-url", type=str, default=None)
    parser.add_argument("--output", type=Path, default=Path("data/day1_gate1_report.json"))
    args = parser.parse_args()

    cfg = load_config()
    vlm_base_url = args.vlm_base_url or cfg["vlm"]["tier2"]["base_url"]
    vlm_api_key = cfg["vlm"]["tier2"]["api_key"]

    report: dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    if args.glove_video:
        print(f"[Gate 1-A] Running nitrile-glove hand & thumb test on {args.glove_video}...")
        report["glove_test"] = run_glove_test(
            args.glove_video,
            expected_thumb_trials=args.thumb_trials,
            conf_thresholds=[0.25, 0.35, 0.50],
            clahe=args.clahe,
            gesture_model_path=args.gesture_model,
        )

    if args.tool_video:
        print(f"[Gate 1-B] Running YOLOE open-vocab tool detection on {args.tool_video}...")
        report["tool_test"] = run_tool_test(
            args.tool_video,
            tools_csv=args.tools,
            model_name=args.yoloe_model,
            conf=cfg["perception"]["yoloe"]["conf_threshold"],
        )

    if args.vlm_images:
        print(f"[Gate 1-C] Running 2B VLM comparison across {args.vlm_models}...")
        report["vlm_comparison"] = run_vlm_comparison(
            image_paths=args.vlm_images,
            base_url=vlm_base_url,
            api_key=vlm_api_key,
            models=args.vlm_models,
        )

    if len(report) == 1:
        parser.print_help()
        print("\nTip: Provide --glove-video, --tool-video, and/or --vlm-images.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Day 1 Gate 1 report written to: {args.output}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
