"""Video ingestion adapters: MP4 offline replay, live JPEG decoding, and optional recording."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageOps


@dataclass
class VideoFrame:
    frame_idx: int
    ts: float  # Seconds from start (offline) or epoch timestamp (live)
    image_rgb: np.ndarray  # H x W x 3 uint8 RGB
    jpeg_bytes: bytes | None = None


def decode_jpeg_to_rgb(jpeg_bytes: bytes, apply_exif: bool = True) -> np.ndarray:
    """Decode JPEG bytes into an upright RGB uint8 numpy array (fast cv2 path when EXIF is unused)."""
    if not apply_exif:
        try:
            import cv2

            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            pass
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        if apply_exif:
            img = ImageOps.exif_transpose(img)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def encode_rgb_to_jpeg(
    image_rgb: np.ndarray,
    max_side: int | None = None,
    quality: int = 80,
) -> bytes:
    """Encode RGB numpy array to JPEG bytes with optional max-dimension resize."""
    img = Image.fromarray(image_rgb, mode="RGB")
    if max_side is not None:
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def jpeg_to_data_url(jpeg_bytes: bytes) -> str:
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class FileVideoSource:
    """Offline MP4/video reader emitting VideoFrame instances subsampled to target_fps."""

    def __init__(self, video_path: str | Path, target_fps: float = 12.0) -> None:
        self.video_path = Path(video_path)
        self.target_fps = target_fps
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

    def frames(self) -> Iterator[VideoFrame]:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "opencv-python-headless is required to read MP4 files. Install via `uv sync --extra vision`."
            ) from exc

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.video_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(1, int(round(src_fps / max(0.5, self.target_fps))))
        raw_idx = 0
        emitted = 0
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if raw_idx % stride == 0:
                    ts = raw_idx / src_fps
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    yield VideoFrame(frame_idx=emitted, ts=ts, image_rgb=frame_rgb)
                    emitted += 1
                raw_idx += 1
        finally:
            cap.release()


class RawVideoRecorder:
    """Optional MP4 recorder for live sessions; disabled automatically when save_raw_video=False."""

    def __init__(self, output_path: Path, fps: float = 12.0, enabled: bool = True) -> None:
        self.output_path = output_path
        self.fps = fps
        self.enabled = enabled
        self._writer = None
        self._last_write_ts: float = -1e9
        self._min_interval: float = 1.0 / max(1.0, float(fps))

    def write(self, image_rgb: np.ndarray, ts: float | None = None) -> None:
        if not self.enabled:
            return
        if ts is not None and (ts - self._last_write_ts) < (self._min_interval * 0.92):
            return
        try:
            import cv2
        except ImportError:
            return
        h, w = image_rgb.shape[:2]
        if self._writer is None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (w, h))
        self._writer.write(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        if ts is not None:
            self._last_write_ts = ts

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
