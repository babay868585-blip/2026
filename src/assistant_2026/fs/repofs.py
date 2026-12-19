"""Safe, audited, backup-before-change filesystem abstraction rooted at PROJECT_ROOT."""

from __future__ import annotations

import asyncio
import base64
import datetime
import difflib
import fnmatch
import json
import logging
import mimetypes
import os
import re
import shutil
import stat
import subprocess
import tempfile
import uuid
from pathlib import Path, PurePath
from typing import Any, Optional

from .. import config
from ..healing import redact_secrets

logger = logging.getLogger("2026.fs.repofs")

_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", "node_modules"})
_REDACTED_MARK = "[REDACTED]"

_LINE_SECRET_RE = re.compile(
    r"(?im)^([ \t]*(?:export[ \t]+)?['\"]?[A-Za-z0-9_.-]*(?:_KEY|_TOKEN|_SECRET|_PASSWORD)['\"]?\s*[:=]\s*)(.+)$"
)


class RepoFSError(RuntimeError):
    """Base error for guarded repository filesystem operations."""


class RepoPathError(RepoFSError):
    """Raised when a path escapes PROJECT_ROOT or targets forbidden .git internals."""


def mask_text_secrets(text: str, *, reveal_secrets: Optional[bool] = None) -> str:
    """Mask secret values unless ``FS_REVEAL_SECRETS`` (or *reveal_secrets*) is True."""
    reveal = config.FS_REVEAL_SECRETS if reveal_secrets is None else bool(reveal_secrets)
    if reveal or not text:
        return text

    def _mask_line(match: re.Match[str]) -> str:
        prefix = match.group(1)
        val = match.group(2).strip()
        if not val or val in {"[REDACTED]", '""', "''"} or val.startswith("your_"):
            return match.group(0)
        suffix = "," if val.endswith(",") else ""
        return f"{prefix}[REDACTED]{suffix}"

    masked = _LINE_SECRET_RE.sub(_mask_line, text)
    return redact_secrets(masked)


def _is_binary_bytes(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return True
    try:
        data.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def _utc_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _ts_compact() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


class RepoFS:
    """Async repository filesystem controller scoped strictly to *root*."""

    def __init__(
        self,
        root: Optional[Path | str] = None,
        *,
        trash_dir: Optional[Path | str] = None,
        audit_path: Optional[Path | str] = None,
    ) -> None:
        self.root = Path(os.path.realpath(root if root is not None else config.PROJECT_ROOT))
        default_root = Path(os.path.realpath(config.PROJECT_ROOT))
        if trash_dir is not None:
            self.trash_dir = Path(trash_dir)
        elif self.root == default_root:
            self.trash_dir = Path(config.FS_TRASH_DIR)
        else:
            self.trash_dir = self.root / "data" / "fs_trash"

        if audit_path is not None:
            self.audit_path = Path(audit_path)
        elif self.root == default_root:
            self.audit_path = Path(config.FS_AUDIT_LOG)
        else:
            self.audit_path = self.root / "data" / "fs_audit.jsonl"

        self._locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, rel_posix: str) -> asyncio.Lock:
        lock = self._locks.get(rel_posix)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[rel_posix] = lock
        return lock

    async def _with_locks(self, paths: list[str], coro_fn):
        unique = sorted(set(paths))
        locks = [self._lock_for(p) for p in unique]
        for lk in locks:
            await lk.acquire()
        try:
            return await coro_fn()
        finally:
            for lk in reversed(locks):
                lk.release()

    def _resolve(
        self,
        raw_path: str | Path,
        *,
        for_write: bool = False,
        allow_root: bool = False,
    ) -> tuple[Path, str]:
        raw_str = str(raw_path or "").strip()
        if not raw_str or raw_str == ".":
            if not allow_root:
                raise RepoPathError("Operation requires a specific file or subdirectory path.")
            return self.root, "."

        pure = PurePath(raw_str)
        if ".." in pure.parts:
            raise RepoPathError(f"Path traversal ('..') is forbidden: '{raw_str}'.")

        if pure.is_absolute():
            candidate = Path(raw_str)
        else:
            candidate = self.root / raw_str

        # Resolve symlinks at each existing ancestor and the leaf itself.
        real = Path(os.path.realpath(candidate))
        if real != self.root and not real.is_relative_to(self.root):
            raise RepoPathError(
                f"Path '{raw_str}' escapes PROJECT_ROOT '{self.root}'."
            )

        # Also catch symlinks whose link target points outside root before leaf exists.
        if candidate.is_symlink():
            link_real = Path(os.path.realpath(candidate))
            if link_real != self.root and not link_real.is_relative_to(self.root):
                raise RepoPathError(f"Symlink '{raw_str}' points outside PROJECT_ROOT.")

        rel = "." if real == self.root else real.relative_to(self.root).as_posix()
        if rel == ".":
            if not allow_root:
                raise RepoPathError("Operation cannot target PROJECT_ROOT directly.")
            return real, rel

        first_part = rel.split("/", 1)[0]
        if first_part == ".git":
            if for_write:
                raise RepoPathError("Direct writes to .git/ internals are forbidden; use git CLI.")
        return real, rel

    def _is_in_trash_or_skip(self, abs_path: Path, rel_posix: str) -> bool:
        parts = PurePath(rel_posix).parts
        if any(p in _SKIP_DIRS for p in parts):
            return True
        trash_real = Path(os.path.realpath(self.trash_dir))
        p_real = Path(os.path.realpath(abs_path))
        return p_real == trash_real or p_real.is_relative_to(trash_real)

    def _guard_backup_store(self, target: Path, rel: str) -> None:
        """Refuse changes to the undo backup store, or to a folder that contains it.

        Backing up a folder into a trash directory that lives inside that same folder
        recurses forever, and removing it would also destroy the backup just made.
        """
        trash_real = Path(os.path.realpath(self.trash_dir))
        target_real = Path(os.path.realpath(target))
        try:
            trash_rel = trash_real.relative_to(self.root).as_posix()
        except ValueError:
            trash_rel = str(trash_real)

        if target_real == trash_real:
            raise RepoFSError(
                f"Refused: '{rel}' is the undo backup store; changing it would destroy "
                "the backups. Leave it alone."
            )
        if target_real.is_relative_to(trash_real):
            raise RepoFSError(
                f"Refused: '{rel}' is inside the undo backup store ({trash_rel}), "
                "which is protected so undo keeps working."
            )
        if trash_real.is_relative_to(target_real):
            raise RepoFSError(
                f"Refused: '{rel}' contains the undo backup store ({trash_rel}); removing "
                "or moving it would destroy the backups. Delete or move the files inside "
                "it one by one."
            )

    def _guard_masked_rewrite(self, target: Path, rel: str, new_content: str) -> None:
        """Refuse a full rewrite that would replace real secrets with the mask marker.

        While FS_REVEAL_SECRETS is off, reads show secret values as [REDACTED]. Writing that
        text back would overwrite the real secrets on disk with the marker itself.
        """
        if config.FS_REVEAL_SECRETS or _REDACTED_MARK not in new_content:
            return
        if not target.exists() or not target.is_file():
            return
        raw = target.read_bytes()
        if _is_binary_bytes(raw):
            return
        existing = raw.decode("utf-8")
        if mask_text_secrets(existing, reveal_secrets=False) != existing:
            raise RepoFSError(
                f"Refused: {rel} holds secrets that show as {_REDACTED_MARK} when read, so a "
                "full rewrite would erase them. Use edit or append instead."
            )

    def _atomic_write_bytes(self, target: Path, data: bytes, *, mode: Optional[int] = None) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        existing_mode: Optional[int] = mode
        if existing_mode is None and target.exists():
            existing_mode = stat.S_IMODE(target.stat().st_mode)

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}-", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            if existing_mode is not None:
                os.chmod(tmp_name, existing_mode)
            else:
                os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def _dir_size_bytes(self, path: Path) -> int:
        total = 0
        if not path.exists():
            return 0
        for item in path.rglob("*"):
            if item.is_file() and not item.is_symlink():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
        return total

    def _enforce_trash_cap(self, keep_dir: Optional[Path] = None) -> None:
        if not self.trash_dir.exists():
            return
        max_bytes = int(float(config.FS_TRASH_MAX_MB) * 1024 * 1024)
        dirs = [d for d in self.trash_dir.iterdir() if d.is_dir()]
        dirs.sort(key=lambda d: (d.stat().st_mtime_ns, d.name))
        total = sum(self._dir_size_bytes(d) for d in dirs)
        for d in dirs:
            if total <= max_bytes:
                break
            if keep_dir is not None and d == keep_dir and len(dirs) > 1:
                continue
            d_size = self._dir_size_bytes(d)
            shutil.rmtree(d, ignore_errors=True)
            total -= d_size

    def _create_backup(
        self,
        op_id: str,
        action: str,
        items: list[tuple[Path, str]],
    ) -> Optional[Path]:
        self.trash_dir.mkdir(parents=True, exist_ok=True)
        backup_dir = self.trash_dir / f"{_ts_compact()}_{op_id}"
        backup_dir.mkdir(parents=True, exist_ok=True)

        manifest_entries: list[dict[str, Any]] = []
        for target, rel_posix in items:
            if not target.exists() and not target.is_symlink():
                manifest_entries.append(
                    {
                        "rel_path": rel_posix,
                        "existed": False,
                        "is_dir": False,
                        "mode": None,
                        "backup_rel": None,
                    }
                )
                continue

            mode = stat.S_IMODE(target.stat().st_mode)
            dest = backup_dir / rel_posix
            dest.parent.mkdir(parents=True, exist_ok=True)
            if target.is_dir():
                shutil.copytree(target, dest, symlinks=True, dirs_exist_ok=True)
                manifest_entries.append(
                    {
                        "rel_path": rel_posix,
                        "existed": True,
                        "is_dir": True,
                        "mode": mode,
                        "backup_rel": rel_posix,
                    }
                )
            else:
                shutil.copy2(target, dest)
                manifest_entries.append(
                    {
                        "rel_path": rel_posix,
                        "existed": True,
                        "is_dir": False,
                        "mode": mode,
                        "backup_rel": rel_posix,
                    }
                )

        manifest = {
            "op_id": op_id,
            "timestamp": _utc_iso(),
            "action": action,
            "entries": manifest_entries,
        }
        self._atomic_write_bytes(
            backup_dir / ".manifest.json",
            json.dumps(manifest, indent=2).encode("utf-8"),
        )
        self._enforce_trash_cap(keep_dir=backup_dir)
        return backup_dir

    def _audit(
        self,
        *,
        op_id: str,
        action: str,
        path: str,
        dest_path: str = "",
        bytes_before: Optional[int] = None,
        bytes_after: Optional[int] = None,
        success: bool = True,
        error: str = "",
    ) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "op_id": op_id,
            "time": _utc_iso(),
            "action": action,
            "path": path,
            "dest_path": dest_path,
            "bytes_before": bytes_before,
            "bytes_after": bytes_after,
            "success": bool(success),
            "error": mask_text_secrets(error, reveal_secrets=False)[:200] if error else "",
        }
        with open(self.audit_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _maybe_git_snapshot(self, op_id: str, rel_posix: str) -> None:
        if not config.FS_GIT_SNAPSHOT or not (self.root / ".git").exists():
            return
        try:
            subprocess.run(
                ["git", "-C", str(self.root), "stash", "create", f"2026-fs-{op_id}-{rel_posix}"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5.0,
            )
        except Exception:
            pass

    # ── Read / Inspect Operations ─────────────────────────────────────────────

    async def list(self, path: str = ".") -> list[dict[str, Any]]:
        target, rel = self._resolve(path, for_write=False, allow_root=True)
        if not target.exists():
            raise RepoFSError(f"Path not found: {rel}")
        if not target.is_dir():
            raise RepoFSError(f"Not a directory: {rel}")

        entries: list[dict[str, Any]] = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if child.name == ".git":
                continue
            child_rel = child.relative_to(self.root).as_posix()
            st = child.stat()
            entries.append(
                {
                    "name": child.name,
                    "path": child_rel,
                    "type": "dir" if child.is_dir() else "file",
                    "size": st.st_size if child.is_file() else 0,
                    "mtime": datetime.datetime.fromtimestamp(
                        st.st_mtime, tz=datetime.timezone.utc
                    ).isoformat(),
                }
            )
        return entries

    async def tree(
        self,
        path: str = ".",
        *,
        max_depth: int = 4,
        max_entries: int = 200,
    ) -> list[str]:
        target, rel = self._resolve(path, for_write=False, allow_root=True)
        if not target.exists() or not target.is_dir():
            raise RepoFSError(f"Directory not found: {rel}")

        lines: list[str] = [rel if rel != "." else "."]

        def _walk(cur: Path, depth: int, prefix: str) -> None:
            if depth > max_depth or len(lines) >= max_entries:
                return
            children = sorted(
                cur.iterdir(),
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
            visible: list[Path] = []
            for ch in children:
                ch_rel = ch.relative_to(self.root).as_posix()
                if self._is_in_trash_or_skip(ch, ch_rel):
                    continue
                visible.append(ch)
            for idx, ch in enumerate(visible):
                if len(lines) >= max_entries:
                    lines.append(f"{prefix}... [truncated]")
                    return
                is_last = idx == len(visible) - 1
                branch = "`-- " if is_last else "|-- "
                suffix = "/" if ch.is_dir() else ""
                lines.append(f"{prefix}{branch}{ch.name}{suffix}")
                if ch.is_dir():
                    ext = "    " if is_last else "|   "
                    _walk(ch, depth + 1, prefix + ext)

        _walk(target, 1, "")
        return lines

    async def stat(self, path: str) -> dict[str, Any]:
        target, rel = self._resolve(path, for_write=False, allow_root=True)
        if not target.exists():
            return {"path": rel, "exists": False}
        st = target.stat()
        info: dict[str, Any] = {
            "path": rel,
            "exists": True,
            "type": "dir" if target.is_dir() else "file",
            "size": st.st_size,
            "mode": oct(stat.S_IMODE(st.st_mode)),
            "mtime": datetime.datetime.fromtimestamp(
                st.st_mtime, tz=datetime.timezone.utc
            ).isoformat(),
            "is_binary": False,
            "lines": None,
        }
        if target.is_file():
            raw = target.read_bytes()
            binary = _is_binary_bytes(raw)
            info["is_binary"] = binary
            if not binary:
                info["lines"] = len(raw.decode("utf-8").splitlines())
        return info

    async def read(
        self,
        path: str,
        *,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        max_bytes: int = 32_768,
        as_base64: bool = False,
    ) -> dict[str, Any]:
        target, rel = self._resolve(path, for_write=False, allow_root=False)
        if not target.exists():
            raise RepoFSError(f"File not found: {rel}")
        if not target.is_file():
            raise RepoFSError(f"Path is a directory, not a file: {rel}")

        raw = target.read_bytes()
        size = len(raw)
        binary = _is_binary_bytes(raw)

        if binary:
            mime, _ = mimetypes.guess_type(target.name)
            if not as_base64:
                return {
                    "path": rel,
                    "is_binary": True,
                    "size": size,
                    "mime_type": mime or "application/octet-stream",
                    "content": None,
                }
            if size > max_bytes:
                raise RepoFSError(
                    f"Binary file '{rel}' ({size} bytes) exceeds max_bytes ({max_bytes}) for base64 read."
                )
            return {
                "path": rel,
                "is_binary": True,
                "size": size,
                "mime_type": mime or "application/octet-stream",
                "encoding": "base64",
                "content": base64.b64encode(raw).decode("ascii"),
            }

        full_text = raw.decode("utf-8")
        lines = full_text.splitlines(keepends=True)
        total_lines = len(lines)

        s_idx = max(1, int(start_line)) if start_line is not None else 1
        e_idx = min(total_lines, int(end_line)) if end_line is not None else total_lines
        if s_idx > e_idx and total_lines > 0:
            selected = []
        else:
            selected = lines[s_idx - 1 : e_idx]

        joined = "".join(selected)
        truncated = False
        encoded = joined.encode("utf-8")
        if len(encoded) > max_bytes:
            truncated = True
            joined = encoded[:max_bytes].decode("utf-8", errors="ignore")
            actual_lines = len(joined.splitlines())
            e_idx = s_idx + max(0, actual_lines - 1)
        elif end_line is not None and e_idx < total_lines:
            truncated = True

        masked = mask_text_secrets(joined)
        return {
            "path": rel,
            "is_binary": False,
            "size": size,
            "total_lines": total_lines,
            "start_line": s_idx if total_lines else 0,
            "end_line": e_idx if total_lines else 0,
            "truncated": truncated,
            "content": masked,
        }

    # ── Mutating Operations (locked + backed up + audited) ────────────────────

    async def write(self, path: str, content: str, *, create_parents: bool = True) -> dict[str, Any]:
        target, rel = self._resolve(path, for_write=True, allow_root=False)
        op_id = uuid.uuid4().hex[:10]

        async def _op() -> dict[str, Any]:
            self._guard_backup_store(target, rel)
            if target.exists() and target.is_dir():
                raise RepoFSError(f"Cannot overwrite directory '{rel}' with a file.")
            self._guard_masked_rewrite(target, rel, content)
            if not create_parents and not target.parent.exists():
                raise RepoFSError(f"Parent directory does not exist for '{rel}'.")

            bytes_before = target.stat().st_size if target.exists() else None
            mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
            self._create_backup(op_id, "write", [(target, rel)])
            self._maybe_git_snapshot(op_id, rel)

            data = content.encode("utf-8")
            self._atomic_write_bytes(target, data, mode=mode)
            self._audit(
                op_id=op_id,
                action="write",
                path=rel,
                bytes_before=bytes_before,
                bytes_after=len(data),
                success=True,
            )
            return {"op_id": op_id, "path": rel, "bytes_written": len(data)}

        try:
            return await self._with_locks([rel], _op)
        except Exception as exc:
            self._audit(
                op_id=op_id,
                action="write",
                path=rel,
                success=False,
                error=str(exc),
            )
            raise

    async def append(self, path: str, content: str) -> dict[str, Any]:
        target, rel = self._resolve(path, for_write=True, allow_root=False)
        op_id = uuid.uuid4().hex[:10]

        async def _op() -> dict[str, Any]:
            self._guard_backup_store(target, rel)
            if target.exists() and target.is_dir():
                raise RepoFSError(f"Cannot append to directory '{rel}'.")
            existing_bytes = target.read_bytes() if target.exists() else b""
            if existing_bytes and _is_binary_bytes(existing_bytes):
                raise RepoFSError(f"Cannot append text to binary file '{rel}'.")

            bytes_before = len(existing_bytes) if target.exists() else None
            mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
            self._create_backup(op_id, "append", [(target, rel)])
            self._maybe_git_snapshot(op_id, rel)

            new_data = existing_bytes + content.encode("utf-8")
            self._atomic_write_bytes(target, new_data, mode=mode)
            self._audit(
                op_id=op_id,
                action="append",
                path=rel,
                bytes_before=bytes_before,
                bytes_after=len(new_data),
                success=True,
            )
            return {"op_id": op_id, "path": rel, "bytes_written": len(new_data)}

        try:
            return await self._with_locks([rel], _op)
        except Exception as exc:
            self._audit(op_id=op_id, action="append", path=rel, success=False, error=str(exc))
            raise

    async def edit(
        self,
        path: str,
        old: str,
        new: str,
        *,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        target, rel = self._resolve(path, for_write=True, allow_root=False)
        op_id = uuid.uuid4().hex[:10]

        async def _op() -> dict[str, Any]:
            self._guard_backup_store(target, rel)
            if not target.exists() or not target.is_file():
                raise RepoFSError(f"File not found: {rel}")
            if not old:
                raise RepoFSError("edit 'old' string must not be empty.")
            raw = target.read_bytes()
            if _is_binary_bytes(raw):
                raise RepoFSError(f"Cannot edit binary file: {rel}")
            text = raw.decode("utf-8")
            count = text.count(old)
            if count == 0:
                raise RepoFSError(f"Target text not found in {rel}.")
            if count > 1 and not replace_all:
                raise RepoFSError(
                    f"Ambiguous match in {rel}: found {count} occurrences; specify more context or replace_all=true."
                )

            updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
            replacements = count if replace_all else 1
            mode = stat.S_IMODE(target.stat().st_mode)
            self._create_backup(op_id, "edit", [(target, rel)])
            self._maybe_git_snapshot(op_id, rel)

            new_bytes = updated.encode("utf-8")
            self._atomic_write_bytes(target, new_bytes, mode=mode)
            diff_lines = list(
                difflib.unified_diff(
                    text.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            diff_text = mask_text_secrets("".join(diff_lines))
            self._audit(
                op_id=op_id,
                action="edit",
                path=rel,
                bytes_before=len(raw),
                bytes_after=len(new_bytes),
                success=True,
            )
            return {
                "op_id": op_id,
                "path": rel,
                "replacements": replacements,
                "diff": diff_text,
            }

        try:
            return await self._with_locks([rel], _op)
        except Exception as exc:
            self._audit(op_id=op_id, action="edit", path=rel, success=False, error=str(exc))
            raise

    async def copy(self, src: str, dst: str, *, overwrite: bool = False) -> dict[str, Any]:
        src_p, src_rel = self._resolve(src, for_write=False, allow_root=False)
        dst_p, dst_rel = self._resolve(dst, for_write=True, allow_root=False)
        op_id = uuid.uuid4().hex[:10]

        async def _op() -> dict[str, Any]:
            if not src_p.exists():
                raise RepoFSError(f"Source does not exist: {src_rel}")
            self._guard_backup_store(dst_p, dst_rel)
            if dst_p.exists() and not overwrite:
                raise RepoFSError(f"Destination already exists: {dst_rel}")

            bytes_before = dst_p.stat().st_size if dst_p.is_file() else None
            self._create_backup(op_id, "copy", [(dst_p, dst_rel)])
            self._maybe_git_snapshot(op_id, dst_rel)

            if src_p.is_dir():
                if dst_p.exists():
                    shutil.rmtree(dst_p)
                shutil.copytree(src_p, dst_p, symlinks=False)
                bytes_after = self._dir_size_bytes(dst_p)
            else:
                data = src_p.read_bytes()
                mode = stat.S_IMODE(src_p.stat().st_mode)
                self._atomic_write_bytes(dst_p, data, mode=mode)
                bytes_after = len(data)

            self._audit(
                op_id=op_id,
                action="copy",
                path=src_rel,
                dest_path=dst_rel,
                bytes_before=bytes_before,
                bytes_after=bytes_after,
                success=True,
            )
            return {"op_id": op_id, "src": src_rel, "dst": dst_rel}

        try:
            return await self._with_locks([src_rel, dst_rel], _op)
        except Exception as exc:
            self._audit(
                op_id=op_id, action="copy", path=src_rel, dest_path=dst_rel, success=False, error=str(exc)
            )
            raise

    async def move(self, src: str, dst: str, *, overwrite: bool = False) -> dict[str, Any]:
        src_p, src_rel = self._resolve(src, for_write=True, allow_root=False)
        dst_p, dst_rel = self._resolve(dst, for_write=True, allow_root=False)
        op_id = uuid.uuid4().hex[:10]

        async def _op() -> dict[str, Any]:
            if not src_p.exists():
                raise RepoFSError(f"Source does not exist: {src_rel}")
            self._guard_backup_store(src_p, src_rel)
            self._guard_backup_store(dst_p, dst_rel)
            if src_p == dst_p:
                return {"op_id": op_id, "src": src_rel, "dst": dst_rel}
            if dst_p.exists() and not overwrite:
                raise RepoFSError(f"Destination already exists: {dst_rel}")

            bytes_before = src_p.stat().st_size if src_p.is_file() else self._dir_size_bytes(src_p)
            self._create_backup(op_id, "move", [(src_p, src_rel), (dst_p, dst_rel)])
            self._maybe_git_snapshot(op_id, src_rel)

            dst_p.parent.mkdir(parents=True, exist_ok=True)
            if dst_p.exists():
                if dst_p.is_dir():
                    shutil.rmtree(dst_p)
                else:
                    dst_p.unlink()
            shutil.move(str(src_p), str(dst_p))
            bytes_after = dst_p.stat().st_size if dst_p.is_file() else self._dir_size_bytes(dst_p)

            self._audit(
                op_id=op_id,
                action="move",
                path=src_rel,
                dest_path=dst_rel,
                bytes_before=bytes_before,
                bytes_after=bytes_after,
                success=True,
            )
            return {"op_id": op_id, "src": src_rel, "dst": dst_rel}

        try:
            return await self._with_locks([src_rel, dst_rel], _op)
        except Exception as exc:
            self._audit(
                op_id=op_id, action="move", path=src_rel, dest_path=dst_rel, success=False, error=str(exc)
            )
            raise

    async def delete(self, path: str, *, recursive: bool = False) -> dict[str, Any]:
        target, rel = self._resolve(path, for_write=True, allow_root=False)
        op_id = uuid.uuid4().hex[:10]

        async def _op() -> dict[str, Any]:
            if not target.exists() and not target.is_symlink():
                raise RepoFSError(f"Path not found: {rel}")
            self._guard_backup_store(target, rel)
            if target.is_dir() and any(target.iterdir()) and not recursive:
                raise RepoFSError(
                    f"Directory '{rel}' is not empty; pass recursive=true to delete it."
                )

            bytes_before = (
                self._dir_size_bytes(target) if target.is_dir() else target.stat().st_size
            )
            self._create_backup(op_id, "delete", [(target, rel)])
            self._maybe_git_snapshot(op_id, rel)

            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()

            self._audit(
                op_id=op_id,
                action="delete",
                path=rel,
                bytes_before=bytes_before,
                bytes_after=0,
                success=True,
            )
            return {"op_id": op_id, "path": rel, "deleted": True}

        try:
            return await self._with_locks([rel], _op)
        except Exception as exc:
            self._audit(op_id=op_id, action="delete", path=rel, success=False, error=str(exc))
            raise

    async def mkdir(self, path: str) -> dict[str, Any]:
        target, rel = self._resolve(path, for_write=True, allow_root=False)
        op_id = uuid.uuid4().hex[:10]

        async def _op() -> dict[str, Any]:
            existed = target.exists()
            target.mkdir(parents=True, exist_ok=True)
            self._audit(op_id=op_id, action="mkdir", path=rel, bytes_before=0 if existed else None, bytes_after=0, success=True)
            return {"op_id": op_id, "path": rel, "created": not existed}

        return await self._with_locks([rel], _op)

    async def search(
        self,
        pattern: str,
        glob: str = "*",
        *,
        path: str = ".",
        max_results: int = 50,
        regex: bool = False,
    ) -> list[dict[str, Any]]:
        target, _ = self._resolve(path, for_write=False, allow_root=True)
        if not pattern:
            raise RepoFSError("search pattern must not be empty.")
        compiled = re.compile(pattern) if regex else None

        files: list[Path]
        if target.is_file():
            files = [target]
        elif target.is_dir():
            files = sorted(target.rglob("*"))
        else:
            raise RepoFSError(f"Search root not found: {path}")

        matches: list[dict[str, Any]] = []
        for fp in files:
            if not fp.is_file() or fp.is_symlink():
                continue
            rel = fp.relative_to(self.root).as_posix()
            if self._is_in_trash_or_skip(fp, rel):
                continue
            if glob and glob != "*" and not fnmatch.fnmatch(fp.name, glob) and not fnmatch.fnmatch(rel, glob):
                continue
            raw = fp.read_bytes()
            if _is_binary_bytes(raw):
                continue
            text = raw.decode("utf-8")
            for idx, line in enumerate(text.splitlines(), start=1):
                hit = bool(compiled.search(line)) if compiled else (pattern in line)
                if hit:
                    matches.append(
                        {
                            "path": rel,
                            "line": idx,
                            "text": mask_text_secrets(line.strip())[:200],
                        }
                    )
                    if len(matches) >= max_results:
                        return matches
        return matches

    async def diff(
        self,
        path_a: str,
        path_b: Optional[str] = None,
        *,
        op_id: Optional[str] = None,
    ) -> str:
        target_a, rel_a = self._resolve(path_a, for_write=False, allow_root=False)
        text_a = ""
        if target_a.exists() and target_a.is_file():
            raw_a = target_a.read_bytes()
            if _is_binary_bytes(raw_a):
                raise RepoFSError(f"Cannot diff binary file: {rel_a}")
            text_a = raw_a.decode("utf-8")

        if op_id:
            bdir = self._find_backup_dir(op_id)
            backup_file = bdir / rel_a
            old_text = (
                backup_file.read_bytes().decode("utf-8", errors="replace")
                if backup_file.exists() and backup_file.is_file()
                else ""
            )
            diff_lines = list(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    text_a.splitlines(keepends=True),
                    fromfile=f"backup:{op_id}/{rel_a}",
                    tofile=f"current/{rel_a}",
                )
            )
            return mask_text_secrets("".join(diff_lines))

        if path_b:
            target_b, rel_b = self._resolve(path_b, for_write=False, allow_root=False)
            raw_b = target_b.read_bytes() if target_b.exists() and target_b.is_file() else b""
            if raw_b and _is_binary_bytes(raw_b):
                raise RepoFSError(f"Cannot diff binary file: {rel_b}")
            text_b = raw_b.decode("utf-8")
            diff_lines = list(
                difflib.unified_diff(
                    text_a.splitlines(keepends=True),
                    text_b.splitlines(keepends=True),
                    fromfile=rel_a,
                    tofile=rel_b,
                )
            )
            return mask_text_secrets("".join(diff_lines))

        raise RepoFSError("diff requires either path_b or op_id.")

    def _find_backup_dir(self, op_id: str) -> Path:
        clean = str(op_id or "").strip()
        if not clean or "/" in clean or "\\" in clean or ".." in clean:
            raise RepoFSError(f"Invalid op_id: '{op_id}'.")
        if not self.trash_dir.exists():
            raise RepoFSError(f"No trash directory found for op_id '{clean}'.")
        for cand in sorted(self.trash_dir.iterdir(), reverse=True):
            if cand.is_dir() and (cand.name == clean or cand.name.endswith(f"_{clean}")):
                return cand
        raise RepoFSError(f"Backup not found for op_id '{clean}'.")

    async def undo(self, op_id: str) -> dict[str, Any]:
        bdir = self._find_backup_dir(op_id)
        manifest_path = bdir / ".manifest.json"
        if not manifest_path.exists():
            raise RepoFSError(f"Backup manifest missing for op_id '{op_id}'.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = list(manifest.get("entries") or [])
        lock_paths = [str(e["rel_path"]) for e in entries]
        undo_op_id = uuid.uuid4().hex[:10]

        async def _op() -> dict[str, Any]:
            restored: list[str] = []
            for entry in entries:
                rel_posix = str(entry["rel_path"])
                target, verified_rel = self._resolve(rel_posix, for_write=True, allow_root=False)
                if not entry.get("existed"):
                    if target.exists():
                        if target.is_dir():
                            shutil.rmtree(target)
                        else:
                            target.unlink()
                    restored.append(verified_rel)
                    continue

                backup_rel = str(entry.get("backup_rel") or rel_posix)
                src_backup = bdir / backup_rel
                if not src_backup.exists():
                    raise RepoFSError(f"Backed-up payload missing for '{verified_rel}'.")

                mode = entry.get("mode")
                if entry.get("is_dir"):
                    if target.exists():
                        shutil.rmtree(target)
                    shutil.copytree(src_backup, target, symlinks=True)
                else:
                    data = src_backup.read_bytes()
                    self._atomic_write_bytes(target, data, mode=mode)
                restored.append(verified_rel)

            self._audit(
                op_id=undo_op_id,
                action="undo",
                path=", ".join(restored),
                bytes_after=None,
                success=True,
            )
            return {"op_id": undo_op_id, "undone_op_id": op_id, "restored": restored}

        return await self._with_locks(lock_paths, _op)

    async def history(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.audit_path.exists():
            return []
        lines = self.audit_path.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for raw in lines[-max(1, int(limit)) :]:
            raw = raw.strip()
            if not raw:
                continue
            try:
                out.append(json.loads(raw))
            except Exception:
                continue
        return out
