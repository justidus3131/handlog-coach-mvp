#!/usr/bin/env python3
"""Appendix C Asset Anonymizer: blurs faces and masks sensitive reagent/composition regions."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


def parse_mask_box(spec: str) -> tuple[float, float, float, float]:
    parts = [float(p.strip()) for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Mask must be 'x1,y1,x2,y2' in [0,1]: {spec}")
    return parts[0], parts[1], parts[2], parts[3]


def anonymize_image(
    src_path: Path,
    dst_path: Path,
    mask_boxes: list[tuple[float, float, float, float]],
    blur_top_ratio: float = 0.0,
    auto_face_blur: bool = True,
) -> Path:
    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        boxes_px: list[tuple[int, int, int, int]] = []

        # Optional automatic face detection using OpenCV Haar Cascade if available
        if auto_face_blur:
            try:
                import cv2
                import numpy as np

                gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                clf = cv2.CascadeClassifier(cascade_path)
                for (fx, fy, fw, fh) in clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)):
                    pad_x, pad_y = int(fw * 0.15), int(fh * 0.15)
                    boxes_px.append((max(0, fx - pad_x), max(0, fy - pad_y), min(w, fx + fw + pad_x), min(h, fy + fh + pad_y)))
            except Exception:
                pass

        if blur_top_ratio > 0.0:
            boxes_px.append((0, 0, w, int(h * min(1.0, blur_top_ratio))))

        for x1, y1, x2, y2 in mask_boxes:
            boxes_px.append((int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)))

        for x1, y1, x2, y2 in boxes_px:
            if x2 <= x1 or y2 <= y1:
                continue
            region = rgb.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=18))
            rgb.paste(region, (x1, y1))

        # Solid mask label overlay for explicit composition boxes
        draw = ImageDraw.Draw(rgb)
        for x1, y1, x2, y2 in mask_boxes:
            px1, py1, px2, py2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
            draw.rectangle([px1, py1, px2, py2], outline=(245, 158, 11), width=2)

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dst_path, quality=90)
        return dst_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Anonymize lab photos for Appendix C (blur faces & compositions)")
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder of keyframes")
    parser.add_argument("--output", type=Path, required=True, help="Output file or folder")
    parser.add_argument(
        "--mask",
        action="append",
        default=[],
        help="Normalized box x1,y1,x2,y2 to blur (repeatable, e.g. --mask 0.1,0.5,0.4,0.8)",
    )
    parser.add_argument("--blur-top", type=float, default=0.0, help="Optional top frame ratio to blur (e.g. 0.25)")
    parser.add_argument("--no-auto-face", action="store_true", help="Disable OpenCV Haar face auto-blur")
    args = parser.parse_args()

    masks = [parse_mask_box(m) for m in args.mask]
    if args.input.is_file():
        anonymize_image(args.input, args.output, masks, blur_top_ratio=args.blur_top, auto_face_blur=not args.no_auto_face)
        print(f"[DONE] Anonymized {args.input} -> {args.output}")
        return

    count = 0
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for img_path in sorted(args.input.glob(ext)):
            dst = args.output / img_path.name
            anonymize_image(img_path, dst, masks, blur_top_ratio=args.blur_top, auto_face_blur=not args.no_auto_face)
            count += 1
    print(f"[DONE] Anonymized {count} images -> {args.output}")


if __name__ == "__main__":
    main()
