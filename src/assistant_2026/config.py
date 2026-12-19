"""Runtime configuration and environment loading for 2026."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    """Return a filesystem path from *name*, or *default* when unset."""
    raw = os.getenv(name, "").strip()
    return Path(raw).expanduser() if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def reload_env() -> None:
    """Reload ``.env`` and ``.env.local`` in memory and refresh module values."""
    global GEMINI_API_KEY, GITHUB_TOKEN, GITHUB_OWNER, GITHUB_REPO
    global DATA_DIR, DB_PATH, PLUGINS_DIR, TOOL_JOBS_DIR, TOOL_NOTIFICATIONS_PATH
    global HEAL_MAX_ATTEMPTS, HEAL_BUDGET_SECONDS
    global HEAL_WATCHDOG_INTERVAL, HEAL_PROBE_MIN_INTERVAL, HEAL_ENABLED_PROBES
    global NVIDIA_MIN_CONFIDENCE, NVIDIA_FALLBACK_MODEL
    global GEMINI_PROBE_MODEL, GEMINI_FALLBACK_MODEL
    global TOOL_BUILDER_ENABLED, TOOL_BUILDER_ALLOW_CUSTOM_CODE
    global TOOL_BUILDER_ALLOW_SECRETS, TOOL_BUILDER_ALLOW_FILESYSTEM, TOOL_BUILDER_ALLOW_SHELL
    global TOOL_BUILDER_MAX_ITERATIONS, TOOL_BUILDER_BUDGET_SECONDS, TOOL_BUILDER_SANDBOX_TIMEOUT
    global NVIDIA_CODE_MODEL, NVIDIA_CODE_URL
    global FS_ENABLED, FS_CONFIRM_DESTRUCTIVE, FS_CONFIRM_BYTES
    global FS_REVEAL_SECRETS, FS_GIT_SNAPSHOT, FS_TRASH_MAX_MB, FS_MAP_PROMPT_CHARS
    global FS_TRASH_DIR, FS_AUDIT_LOG, PROJECT_MAP_JSON, PROJECT_MAP_MD, FS_NOTICES_LOG
    global LOG_DIR, LOG_MAX_BYTES, LOG_BACKUP_COUNT, LOG_FILE_ENABLED
    global WEB_ENABLED, WEB_CONFIRM_WRITE, WEB_ALLOWED_DOMAINS
    global WEB_SEARCH_MODEL, WEB_GEMINI_SEARCH_COOLDOWN_S
    global WEB_BROWSER_BIN, WEB_BROWSER_SIDECAR_PYTHON, WEB_MAX_BYTES

    if os.getenv("ASSISTANT_2026_SKIP_DOTENV", "") != "1":
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        load_dotenv(PROJECT_ROOT / ".env.local", override=True)

    GEMINI_API_KEY = (
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    ).strip()

    GITHUB_TOKEN = (
        os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN") or ""
    ).strip()
    GITHUB_OWNER = os.getenv("GITHUB_OWNER", "").strip()
    GITHUB_REPO = os.getenv("GITHUB_REPO", "").strip()

    DATA_DIR = _env_path("MEMORY_DATA_DIR", PROJECT_ROOT / "data")
    DB_PATH = _env_path("MEMORY_DB_PATH", DATA_DIR / "memory_2026.db")
    PLUGINS_DIR = _env_path("TOOL_PLUGINS_DIR", PROJECT_ROOT / "plugins")
    TOOL_JOBS_DIR = _env_path("TOOL_JOBS_DIR", DATA_DIR / "tool_jobs")
    TOOL_NOTIFICATIONS_PATH = _env_path(
        "TOOL_NOTIFICATIONS_PATH", DATA_DIR / "tool_notifications.jsonl"
    )

    HEAL_MAX_ATTEMPTS = max(1, _env_int("HEAL_MAX_ATTEMPTS", 5))
    HEAL_BUDGET_SECONDS = max(1.0, _env_float("HEAL_BUDGET_SECONDS", 120.0))
    HEAL_WATCHDOG_INTERVAL = max(5.0, _env_float("HEAL_WATCHDOG_INTERVAL", 45.0))
    HEAL_PROBE_MIN_INTERVAL = max(0.0, _env_float("HEAL_PROBE_MIN_INTERVAL", 30.0))
    raw_probes = os.getenv("HEAL_ENABLED_PROBES", "").strip()
    HEAL_ENABLED_PROBES = tuple(
        p.strip().lower() for p in raw_probes.split(",") if p.strip()
    )
    NVIDIA_MIN_CONFIDENCE = min(
        1.0, max(0.0, _env_float("NVIDIA_MIN_CONFIDENCE", 0.6))
    )
    NVIDIA_FALLBACK_MODEL = os.getenv("NVIDIA_FALLBACK_MODEL", "").strip()
    GEMINI_PROBE_MODEL = (
        os.getenv("GEMINI_PROBE_MODEL", "gemini-2.5-flash").strip()
        or "gemini-2.5-flash"
    )
    GEMINI_FALLBACK_MODEL = (
        os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash").strip()
        or "gemini-2.5-flash"
    )

    TOOL_BUILDER_ENABLED = _env_bool("TOOL_BUILDER_ENABLED", False)
    TOOL_BUILDER_ALLOW_CUSTOM_CODE = _env_bool("TOOL_BUILDER_ALLOW_CUSTOM_CODE", False)
    TOOL_BUILDER_ALLOW_SECRETS = _env_bool("TOOL_BUILDER_ALLOW_SECRETS", False)
    TOOL_BUILDER_ALLOW_FILESYSTEM = _env_bool("TOOL_BUILDER_ALLOW_FILESYSTEM", False)
    TOOL_BUILDER_ALLOW_SHELL = _env_bool("TOOL_BUILDER_ALLOW_SHELL", False)
    TOOL_BUILDER_MAX_ITERATIONS = max(1, _env_int("TOOL_BUILDER_MAX_ITERATIONS", 5))
    TOOL_BUILDER_BUDGET_SECONDS = max(
        1.0, _env_float("TOOL_BUILDER_BUDGET_SECONDS", 600.0)
    )
    TOOL_BUILDER_SANDBOX_TIMEOUT = max(
        1.0, _env_float("TOOL_BUILDER_SANDBOX_TIMEOUT", 20.0)
    )
    NVIDIA_CODE_MODEL = os.getenv("NVIDIA_CODE_MODEL", "").strip()
    NVIDIA_CODE_URL = os.getenv("NVIDIA_CODE_URL", "").strip()

    FS_ENABLED = _env_bool("FS_ENABLED", True)
    FS_CONFIRM_DESTRUCTIVE = _env_bool("FS_CONFIRM_DESTRUCTIVE", True)
    FS_CONFIRM_BYTES = max(0, _env_int("FS_CONFIRM_BYTES", 2000))
    FS_REVEAL_SECRETS = _env_bool("FS_REVEAL_SECRETS", False)
    FS_GIT_SNAPSHOT = _env_bool("FS_GIT_SNAPSHOT", False)
    FS_TRASH_MAX_MB = max(1.0, _env_float("FS_TRASH_MAX_MB", 500.0))
    FS_MAP_PROMPT_CHARS = max(200, _env_int("FS_MAP_PROMPT_CHARS", 4000))
    FS_TRASH_DIR = _env_path("FS_TRASH_DIR", DATA_DIR / "fs_trash")
    FS_AUDIT_LOG = _env_path("FS_AUDIT_LOG", DATA_DIR / "fs_audit.jsonl")
    FS_NOTICES_LOG = _env_path("FS_NOTICES_LOG", DATA_DIR / "fs_notices.jsonl")
    PROJECT_MAP_JSON = _env_path("PROJECT_MAP_JSON", DATA_DIR / "project_map.json")
    PROJECT_MAP_MD = _env_path("PROJECT_MAP_MD", PROJECT_ROOT / "PROJECT_MAP.md")

    LOG_DIR = _env_path("LOG_DIR", DATA_DIR / "logs")
    LOG_MAX_BYTES = max(1024, _env_int("LOG_MAX_BYTES", 2_097_152))
    LOG_BACKUP_COUNT = max(1, _env_int("LOG_BACKUP_COUNT", 3))
    LOG_FILE_ENABLED = _env_bool("LOG_FILE_ENABLED", True)

    WEB_ENABLED = _env_bool("WEB_ENABLED", True)
    WEB_CONFIRM_WRITE = _env_bool("WEB_CONFIRM_WRITE", True)
    raw_web_domains = os.getenv("WEB_ALLOWED_DOMAINS", "").strip()
    WEB_ALLOWED_DOMAINS = tuple(
        d.strip().lower() for d in raw_web_domains.split(",") if d.strip()
    )
    WEB_SEARCH_MODEL = (
        os.getenv("WEB_SEARCH_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    )
    WEB_GEMINI_SEARCH_COOLDOWN_S = max(
        0.0, _env_float("WEB_GEMINI_SEARCH_COOLDOWN_S", 300.0)
    )
    WEB_BROWSER_BIN = os.getenv("WEB_BROWSER_BIN", "/usr/bin/chromium").strip() or "/usr/bin/chromium"
    WEB_BROWSER_SIDECAR_PYTHON = os.getenv("WEB_BROWSER_SIDECAR_PYTHON", "").strip()
    WEB_MAX_BYTES = max(4096, _env_int("WEB_MAX_BYTES", 131_072))


MAX_INSTRUCTIONS = 32000
MAX_MEMORY_CHARS = 10000

reload_env()
