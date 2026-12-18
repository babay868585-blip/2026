"""Centralized rotating file logging for 2026 (errors, outputs, healing, session)."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from . import config
from .fs.repofs import mask_text_secrets
from .healing import redact_and_truncate

LOG_FILES: tuple[str, ...] = (
    "errors.log",
    "outputs.log",
    "healing.log",
    "session.log",
)

_HANDLER_TAG = "_assistant_2026_rotating"
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


class RedactingFormatter(logging.Formatter):
    """Log formatter that redacts API keys, tokens, secrets, and auth headers."""

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return mask_text_secrets(rendered, reveal_secrets=False)


class _PrefixFilter(logging.Filter):
    def __init__(self, *, exact: tuple[str, ...] = (), prefixes: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._exact = exact
        self._prefixes = prefixes

    def filter(self, record: logging.LogRecord) -> bool:
        name = record.name
        if name in self._exact:
            return True
        return any(name.startswith(p) for p in self._prefixes)


def _clear_managed_handlers(root_logger: logging.Logger) -> None:
    kept = []
    for handler in root_logger.handlers:
        if getattr(handler, _HANDLER_TAG, False):
            try:
                handler.close()
            except Exception:
                pass
        else:
            kept.append(handler)
    root_logger.handlers = kept


def configure_logging(
    log_dir: Optional[Path | str] = None,
    *,
    max_bytes: Optional[int] = None,
    backup_count: Optional[int] = None,
    enabled: Optional[bool] = None,
) -> dict[str, Path]:
    """Attach idempotent rotating file handlers under *log_dir* on the ``2026`` logger.

    Creates four focused logs:
    - ``errors.log``: WARNING+ events across all ``2026.*`` modules.
    - ``outputs.log``: tool executions and subprocess command outputs/exit statuses.
    - ``healing.log``: health probes, incidents, NVIDIA triage/diagnosis, and recoveries.
    - ``session.log``: session lifecycle, LiveKit events, memory, FS, and tool builder.
    """
    root_logger = logging.getLogger("2026")
    _clear_managed_handlers(root_logger)

    is_enabled = config.LOG_FILE_ENABLED if enabled is None else bool(enabled)
    if not is_enabled:
        return {}

    target_dir = Path(log_dir) if log_dir is not None else Path(config.LOG_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    byte_cap = int(max_bytes if max_bytes is not None else config.LOG_MAX_BYTES)
    backups = int(backup_count if backup_count is not None else config.LOG_BACKUP_COUNT)

    if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
        root_logger.setLevel(logging.INFO)

    formatter = RedactingFormatter(_DEFAULT_FORMAT, datefmt=_DATE_FORMAT)

    specs: tuple[tuple[str, int, Optional[logging.Filter]], ...] = (
        ("errors.log", logging.WARNING, None),
        (
            "outputs.log",
            logging.INFO,
            _PrefixFilter(
                exact=("2026.outputs", "2026.nvidia"),
                prefixes=("2026.tools.", "2026.tool_builder.sandbox"),
            ),
        ),
        (
            "healing.log",
            logging.INFO,
            _PrefixFilter(exact=("2026.healing",), prefixes=("2026.healing.",)),
        ),
        (
            "session.log",
            logging.INFO,
            _PrefixFilter(
                exact=("2026",),
                prefixes=("2026.memory", "2026.fs", "2026.tool_builder"),
            ),
        ),
    )

    paths: dict[str, Path] = {}
    for filename, level, flt in specs:
        fpath = target_dir / filename
        handler = RotatingFileHandler(
            fpath,
            maxBytes=byte_cap,
            backupCount=backups,
            encoding="utf-8",
            delay=False,
        )
        handler.setLevel(level)
        handler.setFormatter(formatter)
        if flt is not None:
            handler.addFilter(flt)
        setattr(handler, _HANDLER_TAG, True)
        root_logger.addHandler(handler)
        paths[filename] = fpath

    return paths


def close_logging() -> None:
    """Flush and close managed rotating file handlers cleanly."""
    _clear_managed_handlers(logging.getLogger("2026"))


def log_command_output(
    source: str,
    command: str,
    *,
    ok: bool,
    exit_code: Optional[int] = None,
    duration_ms: Optional[float] = None,
    output: str = "",
    error: str = "",
) -> None:
    """Write a concise, redacted tool/command execution record to ``outputs.log``."""
    out_logger = logging.getLogger("2026.outputs")
    safe_cmd = redact_and_truncate(command, limit=160)
    safe_detail = redact_and_truncate(error if not ok and error else output, limit=300)
    parts = [f"[{source}] {safe_cmd}", f"ok={ok}"]
    if exit_code is not None:
        parts.append(f"rc={exit_code}")
    if duration_ms is not None:
        parts.append(f"{duration_ms:.0f}ms")
    if safe_detail:
        parts.append(f"| {safe_detail}")
    msg = " ".join(parts)
    if ok:
        out_logger.info("%s", msg)
    else:
        out_logger.warning("%s", msg)
