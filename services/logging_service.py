from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from config import BASE_DIR


LOGGER_NAME = "ecommerce_ai_agent"
DEFAULT_LOG_ROOT = BASE_DIR / "logs"
DEFAULT_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_BACKUP_COUNT = 5

_TOKEN_PATTERN = re.compile(
    r"(?i)(anthropic_auth_token|api[_-]?key)"
    r"([\"']?\s*[:=]\s*[\"']?)([^\"'\s,;]+)"
)
_BEARER_PATTERN = re.compile(r"(?i)\b(bearer)(\s+)([A-Za-z0-9._~+/=-]+)")


def _configured_log_root() -> Path:
    configured = os.getenv("LOG_DIR")
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else BASE_DIR / path
    return DEFAULT_LOG_ROOT


def new_trace_id(prefix: str = "trace") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def redact_sensitive_text(text: Any) -> str:
    value = str(text or "")
    secret = os.getenv("ANTHROPIC_AUTH_TOKEN", "")
    if secret:
        value = value.replace(secret, "[REDACTED]")
    value = _TOKEN_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]", value
    )
    value = _BEARER_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]", value
    )
    return value


class RedactingFormatter(logging.Formatter):
    """Redact credentials before either runtime or error logs hit disk."""

    def format(self, record: logging.LogRecord) -> str:
        rendered = redact_sensitive_text(record.getMessage())
        record.msg = rendered
        record.args = ()
        return super().format(record)


def reset_logging() -> None:
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


def configure_logging(*, force: bool = False) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers and not force:
        return logger
    if force:
        reset_logging()

    log_root = _configured_log_root()
    runtime_path = log_root / "runtime" / "app.log"
    error_path = log_root / "errors" / "errors.log"
    try:
        runtime_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.parent.mkdir(parents=True, exist_ok=True)
        max_bytes = max(1_024, int(os.getenv("LOG_MAX_BYTES", DEFAULT_MAX_BYTES)))
        backups = max(1, int(os.getenv("LOG_BACKUP_COUNT", DEFAULT_BACKUP_COUNT)))
        formatter = RedactingFormatter(
            "%(asctime)s %(levelname)s %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )
        runtime_handler = RotatingFileHandler(
            runtime_path,
            maxBytes=max_bytes,
            backupCount=backups,
            encoding="utf-8",
        )
        runtime_handler.setLevel(logging.INFO)
        runtime_handler.setFormatter(formatter)

        error_handler = RotatingFileHandler(
            error_path,
            maxBytes=max_bytes,
            backupCount=backups,
            encoding="utf-8",
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
    except (OSError, ValueError):
        logger.addHandler(logging.NullHandler())
        return logger

    logger.addHandler(runtime_handler)
    logger.addHandler(error_handler)
    return logger


def log_event(
    event: str,
    *,
    level: int = logging.INFO,
    trace_id: str | None = None,
    **fields: Any,
) -> str:
    """Write one safe JSON event line and return the trace ID used."""
    active_trace_id = trace_id or new_trace_id()
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "trace_id": active_trace_id,
    }
    for key, value in fields.items():
        if value is not None:
            payload[key] = value
    logger = configure_logging()
    logger.log(
        level,
        json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":")),
    )
    return active_trace_id


def get_log_paths() -> dict[str, Path]:
    root = _configured_log_root()
    return {
        "runtime": root / "runtime" / "app.log",
        "errors": root / "errors" / "errors.log",
    }


def _parse_log_line(line: str, source: str) -> dict[str, Any] | None:
    brace = line.find("{")
    if brace < 0:
        return None
    try:
        payload = json.loads(line[brace:])
    except json.JSONDecodeError:
        return None
    prefix = line[:brace].strip().split()
    if prefix:
        payload.setdefault("level", prefix[1] if len(prefix) > 1 else prefix[0])
    payload["log_source"] = source
    return payload


def read_log_events(
    *,
    limit: int = 100,
    trace_id: str | None = None,
    level: str | None = None,
    include_runtime: bool = True,
    include_errors: bool = True,
) -> list[dict[str, Any]]:
    """Read bounded, already-redacted local log events for the admin monitor."""
    bounded_limit = max(1, min(int(limit), 1000))
    paths = get_log_paths()
    records: list[dict[str, Any]] = []
    sources = []
    if include_runtime:
        sources.append(("runtime", paths["runtime"]))
    if include_errors:
        sources.append(("errors", paths["errors"]))
    for source, path in sources:
        if not path.exists():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines[-bounded_limit * 3 :]:
            parsed = _parse_log_line(line, source)
            if parsed is None:
                continue
            if trace_id and str(parsed.get("trace_id") or "") != trace_id:
                continue
            if level and str(parsed.get("level") or "").upper() != level.upper():
                continue
            records.append(parsed)
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for item in records:
        marker = (
            item.get("timestamp"),
            item.get("level"),
            item.get("event"),
            item.get("trace_id"),
            item.get("error_type"),
            item.get("error"),
        )
        if marker in seen:
            continue
        seen.add(marker)
        deduped.append(item)
    deduped.sort(key=lambda item: str(item.get("timestamp") or ""), reverse=True)
    return deduped[:bounded_limit]


def monitoring_summary() -> dict[str, Any]:
    paths = get_log_paths()
    runtime_events = 0
    error_events = 0
    latest_timestamp = None
    for source, path in paths.items():
        if not path.exists():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        count = 0
        for line in lines:
            parsed = _parse_log_line(line, source)
            if parsed is None:
                continue
            count += 1
            timestamp = str(parsed.get("timestamp") or "")
            if timestamp and (latest_timestamp is None or timestamp > latest_timestamp):
                latest_timestamp = timestamp
        if source == "runtime":
            runtime_events = count
        elif source == "errors":
            error_events = count
    return {
        "runtime_event_count": runtime_events,
        "error_event_count": error_events,
        "latest_timestamp": latest_timestamp,
        "runtime_log_path": str(paths["runtime"].resolve()),
        "error_log_path": str(paths["errors"].resolve()),
    }
