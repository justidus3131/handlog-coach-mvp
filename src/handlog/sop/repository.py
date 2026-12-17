"""Local JSON storage for confirmed SOP graphs and prior-run hydration."""

from __future__ import annotations

import json
from pathlib import Path

from handlog.core.schemas import SOPGraph
from handlog.sop.converter import create_sample_wetlab_sop


class SOPRepository:
    def __init__(self, data_dir: str | Path) -> None:
        self.sops_dir = Path(data_dir) / "sops"
        self.sops_dir.mkdir(parents=True, exist_ok=True)

    def save(self, sop: SOPGraph) -> Path:
        path = self.sops_dir / f"{sop.sop_id}.json"
        path.write_text(sop.model_dump_json(indent=2), encoding="utf-8")
        return path

    def get(self, sop_id: str) -> SOPGraph | None:
        path = self.sops_dir / f"{sop_id}.json"
        if not path.exists():
            return None
        return SOPGraph.model_validate_json(path.read_text(encoding="utf-8"))

    def list_all(self) -> list[dict[str, object]]:
        self.ensure_sample_exists()
        results: list[dict[str, object]] = []
        for path in sorted(self.sops_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            results.append(
                {
                    "sop_id": data.get("sop_id", path.stem),
                    "title": data.get("title", path.stem),
                    "num_steps": len(data.get("steps", [])),
                    "version": data.get("version", 1),
                }
            )
        return results

    def ensure_sample_exists(self) -> SOPGraph:
        sample = create_sample_wetlab_sop()
        path = self.sops_dir / f"{sample.sop_id}.json"
        if not path.exists():
            self.save(sample)
            return sample
        return SOPGraph.model_validate_json(path.read_text(encoding="utf-8"))
