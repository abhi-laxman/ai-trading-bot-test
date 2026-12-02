import os
from dataclasses import fields, is_dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin, get_type_hints

import yaml
from dotenv import load_dotenv

from quant_ai_bot.risk.sizing import to_decimal

env = os.environ.get("APP_ENV", "test")
load_dotenv(f".env.{env}")

DataclassT = TypeVar("DataclassT")

# Cache keyed by (resolved_path, dataclass_type) -> (mtime, mapped_dict)
_YAML_CACHE: dict[tuple[Path, type], tuple[float, dict[str, Any]]] = {}


def _flatten_mapping(raw: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested dicts so top-level and nested YAML keys can match dataclass fields."""
    flat: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            flat.update(_flatten_mapping(value))
        flat[key] = value
    return flat


def _coerce_value(value: Any, target_type: Any) -> Any:
    """Coerce a YAML value to the dataclass field's expected type (including Decimal)."""
    if value is None:
        return None

    origin = get_origin(target_type)
    if origin is not None:
        # Handle union types such as Decimal | None or float | None
        non_none = [t for t in get_args(target_type) if t is not type(None)]
        if non_none:
            target_type = non_none[0]

    if target_type is Decimal:
        return to_decimal(value)
    if target_type is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes", "on")
        return bool(value)
    if target_type is int:
        return int(value)
    if target_type is float:
        return float(value)
    if target_type is str:
        return str(value)

    return value


def _load_yaml_cached(path: Path, _dataclass: type[DataclassT]) -> dict[str, Any]:
    """Load YAML at `path`, map keys matching `_dataclass` fields, cache by mtime, and return a dict."""  # noqa: E501
    if not is_dataclass(_dataclass):
        raise TypeError(f"_dataclass must be a dataclass type, got {_dataclass!r}")

    if not path.exists():
        raise FileNotFoundError(f"YAML config not found: {path}")

    resolved_path = path.resolve()
    cache_key = (resolved_path, _dataclass)
    mtime = resolved_path.stat().st_mtime

    cached = _YAML_CACHE.get(cache_key)
    if cached is not None and cached[0] == mtime:
        return dict(cached[1])

    with resolved_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {path}")

    flat_data = _flatten_mapping(data)
    type_hints = get_type_hints(_dataclass)
    mapped: dict[str, Any] = {}

    for dc_field in fields(_dataclass):
        field_name = dc_field.name
        if field_name in flat_data:
            expected_type = type_hints.get(field_name, dc_field.type)
            mapped[field_name] = _coerce_value(flat_data[field_name], expected_type)

    _YAML_CACHE[cache_key] = (mtime, mapped)
    return dict(mapped)


_YAML_CACHE: dict[Path, tuple[float, dict]] = {}


def _load_yaml_cached_1(path: Path, _dataclass: type[DataclassT]) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"YAML config not found: {path}")

    mtime = path.stat().st_mtime
    cached = _YAML_CACHE.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {path}")

    _YAML_CACHE[path] = (mtime, data)
    return data
