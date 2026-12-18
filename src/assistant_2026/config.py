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


# Load environment variables (.env.local overrides .env).
load_dotenv(PROJECT_ROOT / ".env")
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

MAX_INSTRUCTIONS = 32000
MAX_MEMORY_CHARS = 10000
