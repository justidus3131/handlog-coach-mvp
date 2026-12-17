"""YAML configuration loader with tier-profile override merging."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"
TIERS_DIR = Path(__file__).resolve().parents[3] / "configs" / "tiers"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = deepcopy(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = deepcopy(val)
    return merged


def load_config(
    config_path: str | Path | None = None,
    tier_profile: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load default YAML config, apply optional tier profile (phone/hub/upper) and overrides."""
    base_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with base_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if tier_profile:
        tier_file = TIERS_DIR / f"{tier_profile}.yaml"
        if not tier_file.exists():
            raise FileNotFoundError(f"Unknown tier profile '{tier_profile}': {tier_file}")
        with tier_file.open("r", encoding="utf-8") as f:
            tier_cfg = yaml.safe_load(f) or {}
        cfg = deep_merge(cfg, tier_cfg)

    if overrides:
        cfg = deep_merge(cfg, overrides)

    return cfg
