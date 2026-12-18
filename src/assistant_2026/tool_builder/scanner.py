"""AST static security scanner for Path B custom generated plugin code."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Iterable
from urllib.parse import urlparse

from ..healing import redact_and_truncate

BANNED_MODULES = frozenset(
    {
        "os",
        "subprocess",
        "socket",
        "ctypes",
        "importlib",
        "shutil",
        "pty",
        "fcntl",
        "pickle",
        "marshal",
        "multiprocessing",
        "builtins",
        "sys",
    }
)

BANNED_CALLS = frozenset({"eval", "exec", "compile", "__import__", "globals", "locals", "vars"})
BANNED_DUNDER_ATTRS = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__builtins__",
        "__globals__",
        "__code__",
        "__class__",
        "__dict__",
        "__import__",
        "__loader__",
        "__spec__",
    }
)
PATHLIB_WRITE_METHODS = frozenset(
    {"write_text", "write_bytes", "unlink", "rmdir", "mkdir", "rename", "replace", "chmod", "open"}
)
_URL_RE = re.compile(r"https?://[^\s'\"]+", re.IGNORECASE)


@dataclass(frozen=True)
class ScanFinding:
    rule: str
    message: str
    lineno: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "rule": self.rule,
            "message": redact_and_truncate(self.message, limit=200),
            "lineno": self.lineno,
        }


@dataclass
class ScanResult:
    passed: bool
    findings: list[ScanFinding] = field(default_factory=list)


def scan_source(source: str, *, allowed_domains: Iterable[str] = ()) -> ScanResult:
    """Scan Python *source* using AST rules before it can ever enter the sandbox."""
    findings: list[ScanFinding] = []
    allowed = {d.strip().lower() for d in allowed_domains if d and d.strip()}

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        findings.append(
            ScanFinding(
                rule="syntax_error",
                message=redact_and_truncate(f"SyntaxError: {exc.msg}", limit=200),
                lineno=exc.lineno or 0,
            )
        )
        return ScanResult(passed=False, findings=findings)

    def _add(rule: str, msg: str, node: ast.AST) -> None:
        findings.append(
            ScanFinding(
                rule=rule,
                message=redact_and_truncate(msg, limit=200),
                lineno=getattr(node, "lineno", 0),
            )
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in BANNED_MODULES:
                    _add("banned_import", f"Import of '{alias.name}' is forbidden.", node)

        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod in BANNED_MODULES:
                _add("banned_import", f"Import from '{node.module}' is forbidden.", node)

        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_DUNDER_ATTRS:
                _add("dunder_access", f"Attribute access '{node.attr}' is forbidden.", node)
            if node.attr in PATHLIB_WRITE_METHODS:
                _add("filesystem_write", f"Method/attribute '{node.attr}' is forbidden.", node)
            if node.attr in {"environ", "getenv"}:
                _add("env_access", f"Environment access '.{node.attr}' is forbidden.", node)

        elif isinstance(node, ast.Name):
            if node.id in BANNED_DUNDER_ATTRS:
                _add("dunder_name", f"Identifier '{node.id}' is forbidden.", node)

        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else None
            if fn_name in BANNED_CALLS:
                _add("banned_call", f"Call to '{fn_name}()' is forbidden.", node)
            elif fn_name == "getenv":
                _add("env_access", "Call to 'getenv()' is forbidden.", node)
            elif fn_name == "open":
                # Only allow read-only literal modes ('r', 'rb', 'rt'); reject writes/dynamic modes
                mode_val: str | None = "r"
                if len(node.args) >= 2:
                    arg2 = node.args[1]
                    mode_val = arg2.value if isinstance(arg2, ast.Constant) and isinstance(arg2.value, str) else None
                for kw in node.keywords:
                    if kw.arg == "mode":
                        mode_val = (
                            kw.value.value
                            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
                            else None
                        )
                if mode_val is None or any(ch in mode_val for ch in ("w", "a", "x", "+")):
                    _add(
                        "open_write_mode",
                        f"open() with non-readonly mode '{mode_val}' is forbidden.",
                        node,
                    )
            elif isinstance(fn, ast.Attribute) and fn.attr in PATHLIB_WRITE_METHODS:
                _add("filesystem_write", f"Call to '.{fn.attr}()' is forbidden.", node)

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for match in _URL_RE.findall(node.value):
                host = (urlparse(match).hostname or "").lower()
                if not host or (allowed and host not in allowed) or (not allowed):
                    _add(
                        "disallowed_domain",
                        f"URL host '{host}' is not allowed by spec.allowed_domains.",
                        node,
                    )

    return ScanResult(passed=(len(findings) == 0), findings=findings)
