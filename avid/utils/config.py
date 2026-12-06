"""Small dependency-light configuration layer used by all entry points."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping


class Config(dict):
    """Dictionary with attribute access and explicit override support."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def copy(self) -> "Config":
        return Config(super().copy())

    def update_from(self, values: Mapping[str, Any]) -> "Config":
        for key, value in values.items():
            if value is not None:
                self[key] = value
        return self


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if not value:
        return value
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.lower() in {"none", "null"}:
        return None
    if value.startswith(("\"", "'")) and value.endswith(value[0]):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        return [_parse_scalar(item) for item in value[1:-1].split(",") if item.strip()]
    try:
        return float(value) if any(ch in value for ch in ".eE") else int(value)
    except ValueError:
        return value


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError:
        data: dict[str, Any] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            data[key.strip()] = _parse_scalar(value)
        return data
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return loaded


def load_config(path: str | Path, cli_namespace: argparse.Namespace | None = None,
                explicit: Mapping[str, Any] | None = None) -> Config:
    """Load a YAML config, then apply non-None CLI values."""
    path = Path(path)
    cfg = Config(_read_yaml(path))
    if cli_namespace is not None:
        cfg.update_from(vars(cli_namespace))
    if explicit is not None:
        cfg.update_from(explicit)
    return cfg


def namespace_defaults(cfg: Config, *keys: str) -> argparse.Namespace:
    return argparse.Namespace(**{key: cfg.get(key) for key in keys})

