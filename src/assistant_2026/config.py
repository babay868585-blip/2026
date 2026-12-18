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


def reload_env() -> None:
    """Reload ``.env`` and ``.env.local`` in memory and refresh module values."""
    global GEMINI_API_KEY, GITHUB_TOKEN, GITHUB_OWNER, GITHUB_REPO
    global DATA_DIR, DB_PATH
    global HEAL_MAX_ATTEMPTS, HEAL_BUDGET_SECONDS
    global HEAL_WATCHDOG_INTERVAL, NVIDIA_MIN_CONFIDENCE
    global GEMINI_PROBE_MODEL, GEMINI_FALLBACK_MODEL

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

    HEAL_MAX_ATTEMPTS = max(1, _env_int("HEAL_MAX_ATTEMPTS", 5))
    HEAL_BUDGET_SECONDS = max(1.0, _env_float("HEAL_BUDGET_SECONDS", 120.0))
    HEAL_WATCHDOG_INTERVAL = max(5.0, _env_float("HEAL_WATCHDOG_INTERVAL", 45.0))
    NVIDIA_MIN_CONFIDENCE = min(
        1.0, max(0.0, _env_float("NVIDIA_MIN_CONFIDENCE", 0.6))
    )
    GEMINI_PROBE_MODEL = (
        os.getenv("GEMINI_PROBE_MODEL", "gemini-2.5-flash").strip()
        or "gemini-2.5-flash"
    )
    GEMINI_FALLBACK_MODEL = (
        os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.0-flash").strip()
        or "gemini-2.0-flash"
    )


MAX_INSTRUCTIONS = 32000
MAX_MEMORY_CHARS = 10000

reload_env()
