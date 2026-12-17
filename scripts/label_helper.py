#!/usr/bin/env python3
"""CLI helper to validate, summarize, or generate ground-truth step labels JSON for replay_benchmark.py.

Usage:
  # Validate an existing labels.json against a video & SOP
  uv run python scripts/label_helper.py validate --video data/internal/run1.mp4 --labels data/internal/labels.json --sop-id powder_dissolution_v1

  # Create a quick labels.json from compact CLI intervals ("step_1:0-15,step_2:15-35,step_3:35-60")
  uv run python scripts/label_helper.py create --spec "step_1:0-15,step_2:15-35,step_3:35-60" --output data/internal/labels.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handlog.sop.repository import SOPRepository


def parse_spec(spec: str) -> list[dict[str, object]]:
    segments: list[dict[str, object]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        step_id, span = item.split(":", 1)
        start_s, end_s = span.split("-", 1)
        s_val, e_val = float(start_s), float(end_s)
        if e_val < s_val:
            raise ValueError(f"Invalid interval {item}: end < start")
        segments.append({"start_sec": round(s_val, 2), "end_sec": round(e_val, 2), "step_id": step_id.strip()})
    return sorted(segments, key=lambda x: float(x["start_sec"]))


def validate_labels(labels_path: Path, video_path: Path | None, sop_id: str | None, data_dir: Path) -> dict[str, object]:
    segments = json.loads(labels_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    valid_ids: set[str] | None = None
    if sop_id:
        sop = SOPRepository(data_dir).get(sop_id)
        if sop is None:
            errors.append(f"SOP not found: {sop_id}")
        else:
            valid_ids = {s.id for s in sop.steps}

    prev_end = -1.0
    total_labeled_sec = 0.0
    for idx, seg in enumerate(segments):
        s, e, sid = float(seg["start_sec"]), float(seg["end_sec"]), str(seg["step_id"])
        if e <= s:
            errors.append(f"Segment {idx} ({sid}): end_sec ({e}) <= start_sec ({s})")
        if s < prev_end - 0.05:
            errors.append(f"Segment {idx} ({sid}) overlaps previous segment ending at {prev_end}s")
        if valid_ids is not None and sid not in valid_ids:
            errors.append(f"Segment {idx}: unknown step_id '{sid}' not in SOP '{sop_id}'")
        total_labeled_sec += max(0.0, e - s)
        prev_end = max(prev_end, e)

    video_dur = None
    if video_path and video_path.exists():
        try:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            cap.release()
            video_dur = round(frames / fps, 2)
        except Exception:
            pass

    coverage = round(total_labeled_sec / video_dur, 4) if (video_dur and video_dur > 0) else None
    return {
        "valid": len(errors) == 0,
        "num_segments": len(segments),
        "total_labeled_sec": round(total_labeled_sec, 2),
        "video_duration_sec": video_dur,
        "coverage_ratio": coverage,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ground-truth step label helper for HandLog Coach")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="Create labels.json from compact spec string")
    p_create.add_argument("--spec", required=True, help="e.g. step_1:0-15,step_2:15-35,step_3:35-60")
    p_create.add_argument("--output", type=Path, required=True)

    p_val = sub.add_parser("validate", help="Validate labels.json against video & SOP")
    p_val.add_argument("--labels", type=Path, required=True)
    p_val.add_argument("--video", type=Path, default=None)
    p_val.add_argument("--sop-id", type=str, default=None)
    p_val.add_argument("--data-dir", type=Path, default=Path("data"))

    args = parser.parse_args()
    if args.cmd == "create":
        segs = parse_spec(args.spec)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(segs, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[DONE] Wrote {len(segs)} label segments -> {args.output}")
    elif args.cmd == "validate":
        report = validate_labels(args.labels, args.video, args.sop_id, args.data_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["valid"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
