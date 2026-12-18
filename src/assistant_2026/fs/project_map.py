"""Project map scanner, AST symbol index, and prompt-budget block renderer."""

from __future__ import annotations

import ast
import datetime
import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Any, Optional

from .. import config
from ..healing import redact_and_truncate

logger = logging.getLogger("2026.fs.project_map")

_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", "node_modules"})

_EXT_LANG = {
    ".py": "python",
    ".md": "markdown",
    ".json": "json",
    ".jsonl": "jsonl",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".txt": "text",
    ".env": "env",
    ".example": "env",
    ".sh": "shell",
    ".db": "sqlite",
    ".pt": "pytorch",
}


@dataclass
class FileEntry:
    path: str
    size: int
    mtime: str
    language: str
    purpose: str
    symbols: list[str] = field(default_factory=list)
    modified_this_session: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size": self.size,
            "mtime": self.mtime,
            "language": self.language,
            "purpose": self.purpose,
            "symbols": list(self.symbols),
            "modified_this_session": bool(self.modified_this_session),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FileEntry":
        return cls(
            path=str(raw["path"]),
            size=int(raw.get("size") or 0),
            mtime=str(raw.get("mtime") or ""),
            language=str(raw.get("language") or "other"),
            purpose=str(raw.get("purpose") or "project file"),
            symbols=list(raw.get("symbols") or []),
            modified_this_session=bool(raw.get("modified_this_session", False)),
        )


def _detect_language(path: Path) -> str:
    if path.name.startswith(".env"):
        return "env"
    return _EXT_LANG.get(path.suffix.lower(), "other")


def _fallback_purpose(rel_posix: str, language: str) -> str:
    lower = rel_posix.lower()
    if lower.startswith("tests/") or Path(rel_posix).name.startswith("test_"):
        return "test file"
    if lower.startswith("plugins/"):
        return "plugin file"
    if lower.startswith("data/"):
        return "data"
    if Path(rel_posix).name in {"pyproject.toml", "requirements.txt", ".gitignore", ".env.example"} or language in {"toml", "env", "yaml"}:
        return "config"
    if language == "markdown":
        return "documentation"
    if language == "json":
        return "json data/config"
    return f"{language} file"


def _inspect_python_file(path: Path, rel_posix: str) -> tuple[str, list[str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    purpose = ""
    symbols: list[str] = []

    try:
        tree = ast.parse(text)
        doc = ast.get_docstring(tree)
        if doc:
            first_line = next((ln.strip() for ln in doc.splitlines() if ln.strip()), "")
            purpose = redact_and_truncate(first_line, limit=100)

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                symbols.append(node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                is_tool = False
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call):
                        func = dec.func
                        if isinstance(func, ast.Attribute) and func.attr == "function_tool":
                            tool_name = node.name
                            for kw in dec.keywords:
                                if (
                                    kw.arg == "name"
                                    and isinstance(kw.value, ast.Constant)
                                    and isinstance(kw.value.value, str)
                                ):
                                    tool_name = kw.value.value
                            symbols.append(f"tool:{tool_name}")
                            is_tool = True
                if not is_tool and not node.name.startswith("_"):
                    symbols.append(node.name)
    except SyntaxError:
        pass

    if not purpose:
        for line in text.splitlines()[:10]:
            s = line.strip()
            if s.startswith("#") and not s.startswith("#!"):
                comment = s.lstrip("# ").strip()
                if comment:
                    purpose = redact_and_truncate(comment, limit=100)
                    break

    if not purpose:
        purpose = _fallback_purpose(rel_posix, "python")

    return purpose, symbols[:20]


def _inspect_text_header(path: Path, rel_posix: str, language: str) -> str:
    try:
        raw = path.read_bytes()
        if b"\x00" in raw[:4096]:
            return _fallback_purpose(rel_posix, language)
        text = raw[:2048].decode("utf-8", errors="ignore")
    except Exception:
        return _fallback_purpose(rel_posix, language)

    for line in text.splitlines()[:8]:
        s = line.strip()
        if not s:
            continue
        if language == "markdown" and s.startswith("#"):
            return redact_and_truncate(s.lstrip("# ").strip(), limit=100)
        if s.startswith("#") and not rel_posix.startswith(".env"):
            clean = s.lstrip("# ").strip()
            if clean:
                return redact_and_truncate(clean, limit=100)
        break
    return _fallback_purpose(rel_posix, language)


def scan_single_file(
    root: Path,
    abs_file: Path,
    *,
    modified_this_session: bool = False,
) -> FileEntry:
    rel = abs_file.relative_to(root).as_posix()
    st = abs_file.stat()
    mtime = datetime.datetime.fromtimestamp(
        st.st_mtime, tz=datetime.timezone.utc
    ).isoformat()
    lang = _detect_language(abs_file)
    if lang == "python":
        purpose, symbols = _inspect_python_file(abs_file, rel)
    else:
        purpose = _inspect_text_header(abs_file, rel, lang)
        symbols = []
    return FileEntry(
        path=rel,
        size=st.st_size,
        mtime=mtime,
        language=lang,
        purpose=purpose,
        symbols=symbols,
        modified_this_session=modified_this_session,
    )


class ProjectMap:
    """Maintains an indexed map of project files and writes JSON/Markdown views."""

    def __init__(
        self,
        root: Optional[Path | str] = None,
        *,
        json_path: Optional[Path | str] = None,
        md_path: Optional[Path | str] = None,
    ) -> None:
        self.root = Path(os.path.realpath(root if root is not None else config.PROJECT_ROOT))
        default_root = Path(os.path.realpath(config.PROJECT_ROOT))
        self.json_path = (
            Path(json_path)
            if json_path is not None
            else (
                Path(config.PROJECT_MAP_JSON)
                if self.root == default_root
                else self.root / "data" / "project_map.json"
            )
        )
        self.md_path = (
            Path(md_path)
            if md_path is not None
            else (
                Path(config.PROJECT_MAP_MD)
                if self.root == default_root
                else self.root / "PROJECT_MAP.md"
            )
        )
        self.entries: dict[str, FileEntry] = {}
        self.modified_paths: set[str] = set()
        self.scanned_at: str = ""

    def _should_skip(self, abs_path: Path, rel_posix: str) -> bool:
        parts = PurePath(rel_posix).parts
        if any(p in _SKIP_DIRS for p in parts):
            return True
        if rel_posix == "data/fs_trash" or rel_posix.startswith("data/fs_trash/"):
            return True
        if rel_posix == "data/logs" or rel_posix.startswith("data/logs/"):
            return True
        trash_real = Path(os.path.realpath(config.FS_TRASH_DIR))
        log_real = Path(os.path.realpath(config.LOG_DIR))
        p_real = Path(os.path.realpath(abs_path))
        if (
            p_real == trash_real
            or p_real.is_relative_to(trash_real)
            or p_real == log_real
            or p_real.is_relative_to(log_real)
        ):
            return True
        return False

    def rebuild(self) -> "ProjectMap":
        """Scan the full workspace under *root* and persist JSON + Markdown outputs."""
        new_entries: dict[str, FileEntry] = {}
        for item in sorted(self.root.rglob("*")):
            if not item.is_file() or item.is_symlink():
                continue
            rel = item.relative_to(self.root).as_posix()
            if self._should_skip(item, rel):
                continue
            entry = scan_single_file(
                self.root,
                item,
                modified_this_session=(rel in self.modified_paths),
            )
            new_entries[rel] = entry
        self.entries = new_entries
        self.scanned_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.save()
        return self

    def update_file(self, rel_posix: str, *, mark_modified: bool = False) -> None:
        clean = rel_posix.lstrip("/")
        if mark_modified:
            self.modified_paths.add(clean)
        abs_file = Path(os.path.realpath(self.root / clean))
        if (
            abs_file.exists()
            and abs_file.is_file()
            and not abs_file.is_symlink()
            and abs_file.is_relative_to(self.root)
            and not self._should_skip(abs_file, clean)
        ):
            self.entries[clean] = scan_single_file(
                self.root,
                abs_file,
                modified_this_session=(clean in self.modified_paths),
            )
        else:
            self.entries.pop(clean, None)
        self.scanned_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.save()

    def remove_file(self, rel_posix: str) -> None:
        clean = rel_posix.lstrip("/")
        self.entries.pop(clean, None)
        self.scanned_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.save()

    def mark_modified(self, rel_posix: str) -> None:
        clean = rel_posix.lstrip("/")
        self.modified_paths.add(clean)
        if clean in self.entries:
            self.entries[clean].modified_this_session = True
            self.save()

    def _atomic_write(self, dest: Path, text: str) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{dest.name}-", suffix=".tmp", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o644)
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def save(self) -> None:
        payload = {
            "scanned_at": self.scanned_at,
            "file_count": len(self.entries),
            "files": [self.entries[k].to_dict() for k in sorted(self.entries)],
        }
        self._atomic_write(
            self.json_path,
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        )

        md_lines = [
            "# 2026 Project Map",
            "",
            f"Last scan: {self.scanned_at} ({len(self.entries)} files)",
            "",
            "| Path | Language | Size | Purpose | Symbols |",
            "| :--- | :--- | ---: | :--- | :--- |",
        ]
        for k in sorted(self.entries):
            e = self.entries[k]
            syms = ", ".join(e.symbols[:8])
            mod_tag = " [modified this session]" if e.modified_this_session else ""
            md_lines.append(
                f"| `{e.path}` | {e.language} | {e.size} | {e.purpose}{mod_tag} | {syms} |"
            )
        self._atomic_write(self.md_path, "\n".join(md_lines) + "\n")

    def render_compact_prompt_block(self, max_chars: Optional[int] = None) -> str:
        """Render a compact paths + purposes summary trimmed cleanly to *max_chars*."""
        limit = int(max_chars if max_chars is not None else config.FS_MAP_PROMPT_CHARS)
        header = (
            "PROJECT MAP (reflects last scan; call files(action='stat'|'read') before relying on contents):"
        )
        if not self.entries:
            return header + "\n(no indexed files)"

        lines = [header]
        for k in sorted(self.entries):
            e = self.entries[k]
            tag = " [modified this session]" if e.modified_this_session else ""
            lines.append(f"{e.path} - {e.purpose}{tag}")

        joined = "\n".join(lines)
        if len(joined) <= limit:
            return joined

        footer = "\n[...project map trimmed; call files(action='map') for full list]"
        budget = max(len(header) + 10, limit - len(footer))
        kept: list[str] = []
        used = 0
        for line in lines:
            cost = len(line) + (1 if kept else 0)
            if used + cost > budget:
                break
            kept.append(line)
            used += cost
        return "\n".join(kept) + footer

    def render_plain_full_index(self, *, max_chars: int = 8000) -> str:
        """Render a markdown-free text summary for the `files(action='map')` tool."""
        if not self.entries:
            return "Project map is empty."
        lines = [
            f"Project map ({len(self.entries)} files, scanned {self.scanned_at}). "
            "Call files(action='stat' or 'read') before relying on contents."
        ]
        for k in sorted(self.entries):
            e = self.entries[k]
            sym = f" symbols: {', '.join(e.symbols[:6])}" if e.symbols else ""
            mod = " [modified this session]" if e.modified_this_session else ""
            lines.append(f"{e.path} ({e.size}B): {e.purpose}{mod}{sym}")
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[:max_chars].rsplit("\n", 1)[0] + "\n... [use files search or list to inspect more]"
        return text
