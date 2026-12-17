"""Automatic keyframe saver on hand pause and step boundaries."""

from __future__ import annotations

from pathlib import Path

from handlog.core.event_bus import SessionStore


class KeyframeSaver:
    """Persists JPEG keyframes to session_dir/keyframes/ and emits keyframe_saved events."""

    def __init__(self, store: SessionStore, min_interval_sec: float = 2.0) -> None:
        self.store = store
        self.min_interval_sec = min_interval_sec
        self._last_saved_ts: float = -1e9
        self._counter = 0

    def save(
        self,
        jpeg_bytes: bytes,
        ts: float,
        step_id: str | None,
        reason: str,
        force: bool = False,
    ) -> Path | None:
        if not force and (ts - self._last_saved_ts) < self.min_interval_sec:
            return None
        self._counter += 1
        self._last_saved_ts = ts
        safe_step = step_id or "unknown"
        filename = f"kf_{self._counter:04d}_{safe_step}_{reason}.jpg"
        out_path = self.store.keyframes_dir / filename
        out_path.write_bytes(jpeg_bytes)
        self.store.emit(
            "keyframe_saved",
            {
                "filename": filename,
                "rel_path": f"keyframes/{filename}",
                "step_id": step_id,
                "reason": reason,
            },
            ts=ts,
        )
        return out_path
