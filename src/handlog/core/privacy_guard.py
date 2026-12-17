"""Privacy guard & network transfer auditor proving 0-byte external media transmission."""

from __future__ import annotations

import ipaddress
import json
import threading
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from handlog.core.schemas import NetworkAuditRecord


class PrivacyViolationError(RuntimeError):
    """Raised when an outbound request violates the local-only media/text policy."""


def is_local_or_private_host(host: str) -> bool:
    """Return True iff host is loopback or RFC1918 private LAN address."""
    clean = host.strip().lower().strip("[]")
    if clean in {"localhost", "127.0.0.1", "::1"} or clean.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(clean)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return False


class PrivacyGuard:
    """Enforces zero external media policy and records every outbound byte for audit."""

    def __init__(
        self,
        allow_external_media: bool = False,
        allow_external_text: bool = False,
        on_record: Callable[[NetworkAuditRecord], None] | None = None,
    ) -> None:
        self.allow_external_media = allow_external_media
        self.allow_external_text = allow_external_text
        self._on_record = on_record
        self._lock = threading.Lock()
        self.records: list[NetworkAuditRecord] = []

    def check_and_record(
        self,
        endpoint: str,
        payload_type: str,
        bytes_sent: int,
    ) -> NetworkAuditRecord:
        parsed = urlparse(endpoint)
        host = parsed.hostname or ""
        is_local = is_local_or_private_host(host)
        ptype = payload_type.upper()

        blocked = False
        reason = "ok"
        if not is_local:
            if ptype in {"IMAGE", "VIDEO", "AUDIO"} and not self.allow_external_media:
                blocked = True
                reason = f"Blocked external {ptype} transmission to {host}"
            elif ptype == "TEXT" and not self.allow_external_text:
                blocked = True
                reason = f"Blocked external TEXT transmission to {host}"

        rec = NetworkAuditRecord(
            ts=time.time(),
            endpoint=endpoint,
            host=host,
            is_local=is_local,
            payload_type=ptype,
            bytes_sent=0 if blocked else max(0, int(bytes_sent)),
            blocked=blocked,
            reason=reason,
        )
        with self._lock:
            self.records.append(rec)

        if self._on_record:
            self._on_record(rec)

        if blocked:
            raise PrivacyViolationError(reason)
        return rec

    def summary(self) -> dict[str, int | bool]:
        with self._lock:
            ext_media = sum(
                r.bytes_sent
                for r in self.records
                if not r.is_local and not r.blocked and r.payload_type in {"IMAGE", "VIDEO", "AUDIO"}
            )
            ext_text = sum(
                r.bytes_sent
                for r in self.records
                if not r.is_local and not r.blocked and r.payload_type == "TEXT"
            )
            local_bytes = sum(r.bytes_sent for r in self.records if r.is_local and not r.blocked)
            blocked_count = sum(1 for r in self.records if r.blocked)
            return {
                "external_media_bytes": ext_media,
                "external_text_bytes": ext_text,
                "local_bytes": local_bytes,
                "blocked_attempts": blocked_count,
                "total_requests": len(self.records),
                "zero_external_media_verified": ext_media == 0,
            }

    def export_audit(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.summary(),
            "records": [r.model_dump() for r in self.records],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
