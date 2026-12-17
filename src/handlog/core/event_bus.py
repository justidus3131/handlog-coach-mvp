"""Append-only event-sourced session store and async event dispatcher."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from handlog.core.schemas import SessionEvent


class SessionStore:
    """Manages a single session directory: events.jsonl, keyframes/, metadata, and raw video purge."""

    def __init__(self, data_dir: str | Path, session_id: str | None = None) -> None:
        self.data_dir = Path(data_dir)
        if session_id is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            session_id = f"session_{stamp}"
        self.session_id = session_id
        self.root = self.data_dir / "sessions" / self.session_id
        self.keyframes_dir = self.root / "keyframes"
        self.events_path = self.root / "events.jsonl"
        self.meta_path = self.root / "meta.json"
        self.audit_path = self.root / "audit.json"
        self.raw_video_path = self.root / "raw_video.mp4"

        self.root.mkdir(parents=True, exist_ok=True)
        self.keyframes_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write_meta(self, meta: dict[str, Any]) -> None:
        existing: dict[str, Any] = {}
        if self.meta_path.exists():
            existing = json.loads(self.meta_path.read_text(encoding="utf-8"))
        existing.update(meta)
        existing["session_id"] = self.session_id
        existing["updated_ts"] = time.time()
        self.meta_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    def read_meta(self) -> dict[str, Any]:
        if not self.meta_path.exists():
            return {"session_id": self.session_id}
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def emit(self, event_type: str, payload: dict[str, Any], ts: float | None = None) -> SessionEvent:
        evt = SessionEvent(ts=time.time() if ts is None else ts, event_type=event_type, payload=payload)
        line = evt.model_dump_json() + "\n"
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
        return evt

    def read_events(self, event_type: str | None = None) -> list[SessionEvent]:
        if not self.events_path.exists():
            return []
        events: list[SessionEvent] = []
        with self.events_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                evt = SessionEvent.model_validate_json(line)
                if event_type is None or evt.event_type == event_type:
                    events.append(evt)
        return events

    def purge_raw_video(self) -> dict[str, Any]:
        """One-click researcher-controlled deletion of raw video files in this session."""
        deleted: list[str] = []
        for pattern in ("*.mp4", "*.mkv", "*.avi", "*.webm"):
            for vid in self.root.glob(pattern):
                vid.unlink(missing_ok=True)
                deleted.append(vid.name)
        self.emit("raw_video_purged", {"deleted_files": deleted})
        self.write_meta({"raw_video_purged": True, "deleted_files": deleted})
        return {"purged": True, "deleted_files": deleted}

    @classmethod
    def list_sessions(cls, data_dir: str | Path) -> list[dict[str, Any]]:
        sessions_root = Path(data_dir) / "sessions"
        if not sessions_root.exists():
            return []
        items: list[dict[str, Any]] = []
        for p in sorted(sessions_root.iterdir(), reverse=True):
            if not p.is_dir():
                continue
            meta_file = p / "meta.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            else:
                meta = {"session_id": p.name}
            items.append(meta)
        return items
