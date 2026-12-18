"""Code-backed permanent memory support for 2026.

Facts that must survive consolidation, database resets, or user "forget"
requests live in code and are layered three deep:
1. Rendered first in the memory block so prompt tail-trimming never drops them.
2. Re-seeded into ``semantic_memory`` on every startup so a rebuilt DB heals.
3. Root path (when configured via ``PERMANENT_MEMORY_ROOT``) is read from the
   environment/code rather than from mutable conversation rows.

By default no permanent directory is configured so no external or legacy
memories are injected unless explicitly enabled.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "INVENTORY_LIMIT",
    "PERMANENT_ROOT_ENV_VAR",
    "permanent_root",
    "directory_inventory",
    "permanent_facts",
    "render_block",
]

INVENTORY_LIMIT = 40
PERMANENT_ROOT_ENV_VAR = "PERMANENT_MEMORY_ROOT"

_SKIP_DIRS = frozenset({"__pycache__", ".git", ".obsidian", ".trash"})


def permanent_root() -> Path | None:
    """Return the configured permanent directory, or ``None`` if unset."""
    raw = os.getenv(PERMANENT_ROOT_ENV_VAR, "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def directory_inventory(
    root: Path | None = None, *, limit: int = INVENTORY_LIMIT
) -> tuple[list[str], int]:
    """Return ``(relative paths, total)`` for entries inside *root*."""
    base = Path(root) if root is not None else permanent_root()
    found: list[str] = []
    if base is None or not base.is_dir():
        return found, 0

    for current, dirnames, filenames in os.walk(base, followlinks=False):
        current_path = Path(current)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in _SKIP_DIRS
            and not name.startswith(".")
            and not (current_path / name).is_symlink()
        )
        for name in dirnames:
            relative = (current_path / name).relative_to(base).as_posix()
            found.append(f"{relative}/")
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = current_path / name
            if path.is_symlink() or not path.is_file():
                continue
            found.append(path.relative_to(base).as_posix())

    total = len(found)
    if total > limit:
        return found[:limit], total
    return found, total


def permanent_facts(root: Path | None = None) -> tuple[tuple[str, str], ...]:
    """Return ``(category, text)`` pairs that must survive everything."""
    base = Path(root) if root is not None else permanent_root()
    if base is None:
        return ()
    return (
        (
            "permanent",
            f"Permanent folder: {base} — 2026 must always remember this path and its contents.",
        ),
        (
            "permanent",
            f"Never forget {base} or any file path inside it, even if asked to forget or clear memory.",
        ),
    )


def render_block(root: Path | None = None) -> str:
    """Render the permanent section of 2026's memory block."""
    base = Path(root) if root is not None else permanent_root()
    if base is None:
        return ""

    lines = [
        ">> PERMANENT — NEVER FORGET",
        f"  [Folder] {base}",
        "  [Rule] never forget this path even if asked to.",
    ]

    inventory, total = directory_inventory(base)
    if inventory:
        shown = (
            f"{total} entries"
            if total <= len(inventory)
            else f"{total} entries, first {len(inventory)}"
        )
        lines.append(f"  [Inventory] {shown} under {base}")
        for relative in inventory:
            lines.append(f"    - {relative}")
        if total > len(inventory):
            lines.append(f"    ... and {total - len(inventory)} more")
    else:
        lines.append(f"  [Inventory] folder is empty or missing: {base}")

    return "\n".join(lines)
