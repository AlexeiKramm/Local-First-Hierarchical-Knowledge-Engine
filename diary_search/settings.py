"""
diary_search/settings.py
========================
Loads and validates ``EmbeddingSettings`` from config file, ``.env`` file, and environment.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import dotenv_values

from diary_search.types import EmbeddingSettings

_SETTING_NAMES = frozenset(item.name for item in fields(EmbeddingSettings))
_ENV_OVERRIDES: tuple[tuple[str, str], ...] = (
    ("EMBEDDING_API_BASE", "api_base"),
    ("EMBEDDING_MODEL", "model"),
    ("EMBEDDING_API_KEY", "api_key"),
    ("EMBEDDING_TOKENIZER_FILE", "tokenizer_file"),
)


def load_embedding_settings(
    config_file: Path,
    env_file: Path | None,
    environ: Mapping[str, str],
) -> EmbeddingSettings:
    """Load embedding settings from JSON config, optional ``.env`` file, and environment.

    Precedence from lowest to highest: ``EmbeddingSettings`` defaults, the ``"embedding"``
    section of ``config_file``, ``env_file``, and ``environ``. Blank environment values count
    as unset.

    Args:
        config_file: Path to ``ingest_config.json``; missing file or section uses defaults.
        env_file: Optional path to a ``.env`` file; missing file is ignored.
        environ: Environment variable mapping.

    Returns:
        Validated ``EmbeddingSettings`` instance.

    Raises:
        ValueError: If a file cannot be read, an unknown field is present, or any setting has
            an invalid type or value. Messages name only the file or setting, never values.
    """
    raw: dict[str, Any] = _read_config_section(config_file)

    if env_file is not None and env_file.exists():
        _apply_env_mapping(raw, _read_env_file(env_file))

    _apply_env_mapping(raw, environ)
    return _build_settings(raw)


def _read_config_section(config_file: Path) -> dict[str, Any]:
    """Read the ``embedding`` object from ``config_file``, or return empty dict if absent."""
    if not config_file.exists():
        return {}

    try:
        data = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError(f"Could not read config file: {config_file}") from None

    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a JSON object: {config_file}")  # noqa: TRY004

    section = data.get("embedding")
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError("Invalid embedding setting: embedding section must be an object")  # noqa: TRY004

    for name in section:
        if name not in _SETTING_NAMES:
            raise ValueError(f"Unknown embedding setting: {name}")

    return dict(section)


def _read_env_file(env_file: Path) -> Mapping[str, str | None]:
    """Read a ``.env`` file without variable interpolation."""
    try:
        return dotenv_values(env_file, interpolate=False)
    except (OSError, UnicodeDecodeError):
        raise ValueError(f"Could not read env file: {env_file}") from None


def _apply_env_mapping(target: dict[str, Any], mapping: Mapping[str, str | None]) -> None:
    """Overlay non-blank embedding environment variables onto ``target``."""
    for env_name, field_name in _ENV_OVERRIDES:
        value = mapping.get(env_name)
        if value is not None and value.strip():
            target[field_name] = value.strip()


def _build_settings(overrides: Mapping[str, Any]) -> EmbeddingSettings:
    """Merge overrides with defaults and validate every field."""
    defaults = EmbeddingSettings()
    values: dict[str, Any] = {item.name: getattr(defaults, item.name) for item in fields(EmbeddingSettings)}
    values.update(overrides)

    _check_api_base(values["api_base"])
    _check_non_empty_str("model", values["model"])
    _check_str("api_key", values["api_key"])
    _check_str("model_sha256", values["model_sha256"])
    _check_non_empty_str("pooling", values["pooling"])
    _check_positive_int("dimensions", values["dimensions"])
    _check_str("tokenizer_file", values["tokenizer_file"])
    _check_template("document_template", values["document_template"], "{text}")
    _check_template("query_template", values["query_template"], "{query}")
    _check_positive_int("chunk_tokens", values["chunk_tokens"])
    _check_overlap(values["overlap_tokens"], values["chunk_tokens"])
    values["query_timeout_seconds"] = _check_positive_float("query_timeout_seconds", values["query_timeout_seconds"])
    values["ingest_timeout_seconds"] = _check_positive_float("ingest_timeout_seconds", values["ingest_timeout_seconds"])

    return EmbeddingSettings(**values)


def _check_str(name: str, value: Any) -> None:
    """Ensure ``value`` is a string."""
    if not isinstance(value, str):
        raise ValueError(f"Invalid embedding setting: {name} must be a string")  # noqa: TRY004


def _check_non_empty_str(name: str, value: Any) -> None:
    """Ensure ``value`` is a non-blank string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid embedding setting: {name} must be a non-empty string")


def _check_api_base(value: Any) -> None:
    """Ensure ``api_base`` is either empty or an HTTP(S) URL with a host."""
    _check_str("api_base", value)
    if not value:
        return
    try:
        parsed = urlsplit(value)
        _ = parsed.port
    except ValueError:
        raise ValueError("Invalid embedding setting: api_base must be a valid http(s) URL") from None
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
        raise ValueError("Invalid embedding setting: api_base must be an http(s) URL")


def _check_positive_int(name: str, value: Any) -> None:
    """Ensure ``value`` is a positive integer (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Invalid embedding setting: {name} must be a positive integer")


def _check_overlap(overlap: Any, chunk_tokens: int) -> None:
    """Ensure ``overlap_tokens`` is a non-negative integer smaller than ``chunk_tokens``."""
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0 or overlap >= chunk_tokens:
        raise ValueError("Invalid embedding setting: overlap_tokens must be in [0, chunk_tokens)")


def _check_positive_float(name: str, value: Any) -> float:
    """Ensure ``value`` is a finite positive number (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid embedding setting: {name} must be a positive number")
    return float(value)


def _check_template(name: str, value: Any, placeholder: str) -> None:
    """Ensure a template string contains its required placeholder."""
    if not isinstance(value, str) or placeholder not in value:
        raise ValueError(f"Invalid embedding setting: {name} must contain {placeholder}")
