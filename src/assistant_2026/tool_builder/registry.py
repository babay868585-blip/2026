"""Plugin storage & single safe_write() path-confinement helper."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Optional

from .. import config

_FORBIDDEN_NAMES = frozenset({".env", ".env.local", ".git"})


class UnsafePathError(ValueError):
    """Raised when a path attempts traversal, symlinks, or escape from plugins/."""


def _assert_no_symlink_components(base: Path, target: Path) -> None:
    """Reject any symlink component between *base* and *target*."""
    if base.is_symlink():
        raise UnsafePathError(f"Plugins root '{base}' must not be a symlink.")
    rel = target.relative_to(base)
    cursor = base
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise UnsafePathError(f"Symlink component rejected in plugin path: '{cursor}'.")


def safe_write(
    plugins_dir: Path,
    rel_path: str | Path,
    content: str,
) -> Path:
    """Atomically write *content* under ``plugins_dir/<rel_path>`` and nowhere else.

    Refuses absolute paths, ``..`` traversal, symlinks, non-plugin targets
    (e.g., ``src/``, ``.env*``, ``.git/``), or escapes outside ``plugins_dir``.
    """
    raw_rel = Path(rel_path)
    if not str(rel_path).strip():
        raise UnsafePathError("Empty plugin write path.")
    if raw_rel.is_absolute():
        raise UnsafePathError(f"Absolute paths are forbidden in safe_write: '{rel_path}'.")
    if ".." in raw_rel.parts:
        raise UnsafePathError(f"Path traversal ('..') is forbidden in safe_write: '{rel_path}'.")

    for part in raw_rel.parts:
        if part in _FORBIDDEN_NAMES or part.startswith(".env"):
            raise UnsafePathError(f"Forbidden path component '{part}' in safe_write.")

    root_resolved = Path(plugins_dir).resolve(strict=False)
    root_resolved.mkdir(parents=True, exist_ok=True)
    if Path(plugins_dir).is_symlink():
        raise UnsafePathError("Plugins root cannot be a symlink.")

    candidate_unres = root_resolved / raw_rel
    _assert_no_symlink_components(root_resolved, candidate_unres)

    resolved_target = candidate_unres.resolve(strict=False)
    if not resolved_target.is_relative_to(root_resolved):
        raise UnsafePathError(f"Path '{rel_path}' resolves outside '{root_resolved}'.")

    # Guard against accidentally targeting PROJECT_ROOT/src or .git even if misconfigured.
    src_dir = (config.PROJECT_ROOT / "src").resolve(strict=False)
    git_dir = (config.PROJECT_ROOT / ".git").resolve(strict=False)
    if resolved_target.is_relative_to(src_dir) or resolved_target.is_relative_to(git_dir):
        raise UnsafePathError(f"Refusing to write non-plugin file '{resolved_target}'.")

    resolved_target.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(root_resolved, candidate_unres)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{resolved_target.name}-",
        suffix=".tmp",
        dir=str(resolved_target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, resolved_target)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return resolved_target


def write_plugin_bundle(
    plugin_name: str,
    files: Mapping[str, str],
    *,
    plugins_dir: Optional[Path] = None,
) -> Path:
    """Write a complete plugin bundle strictly inside ``plugins/<plugin_name>/``."""
    base = Path(plugins_dir) if plugins_dir is not None else config.PLUGINS_DIR
    for rel, content in files.items():
        clean = Path(rel)
        if clean.is_absolute() or ".." in clean.parts:
            raise UnsafePathError(f"Invalid bundle file path: '{rel}'.")
        safe_write(base, Path(plugin_name) / clean, content)
    return (base / plugin_name).resolve(strict=False)


def read_plugin_files(plugin_dir: Path) -> dict[str, str]:
    """Read core plugin files (``spec.json``, ``tool.py``, optional ``tests/test_tool.py``)."""
    out: dict[str, str] = {}
    for rel in ("spec.json", "tool.py", "tests/test_tool.py"):
        fp = plugin_dir / rel
        if fp.exists() and fp.is_file() and not fp.is_symlink():
            out[rel] = fp.read_text(encoding="utf-8")
    return out


def compute_plugin_hash(plugin_dir: Path) -> str:
    """Compute a deterministic SHA-256 hash over ``spec.json`` and ``tool.py``."""
    hasher = hashlib.sha256()
    for rel in ("spec.json", "tool.py"):
        fp = plugin_dir / rel
        if not fp.exists() or fp.is_symlink():
            raise FileNotFoundError(f"Missing required plugin file '{fp}'.")
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(fp.read_bytes())
        hasher.update(b"\x00")
    return hasher.hexdigest()


def prepare_local_tool_branch(
    tool_name: str,
    *,
    project_dir: Optional[Path] = None,
) -> bool:
    """Optionally create/switch local git branch ``tool/<name>`` (never pushes)."""
    repo = Path(project_dir) if project_dir is not None else config.PROJECT_ROOT
    if not (repo / ".git").exists():
        return False
    branch = f"tool/{tool_name}"
    res = subprocess.run(
        ["git", "-C", str(repo), "checkout", "-B", branch],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0
