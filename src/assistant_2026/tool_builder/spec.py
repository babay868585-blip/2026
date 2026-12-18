"""Strict tool specification validation and prompt-injection guards."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
_DOMAIN_RE = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$|^localhost$",
    re.IGNORECASE,
)

VALID_KINDS = ("http_get_json", "custom_python")
TRUSTED_SPEC_SOURCES = frozenset({"user_confirmed", "user_voice", "user_text", "cli"})
UNTRUSTED_SPEC_SOURCES = frozenset(
    {"web", "web_page", "github", "github_content", "tool_output", "external", "untrusted"}
)


class SpecValidationError(ValueError):
    """Raised when a candidate ToolSpec violates schema or trust rules."""


def normalize_domain(raw: str) -> str:
    """Validate and normalize an allowed domain hostname (no scheme, path, or wildcard)."""
    val = str(raw or "").strip().lower()
    if not val:
        raise SpecValidationError("allowed_domains entries must not be empty.")
    if any(ch in val for ch in ("*", "/", ":", "@", "?", "#", " ")):
        raise SpecValidationError(
            f"Invalid allowed domain '{val}': must be a plain hostname without scheme, port, or wildcard."
        )
    if not _DOMAIN_RE.match(val):
        raise SpecValidationError(f"Invalid hostname '{val}' in allowed_domains.")
    return val


@dataclass
class ToolSpec:
    """Declarative specification for a requested voice assistant tool."""

    name: str
    description: str
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    kind: str = "http_get_json"
    allowed_domains: list[str] = field(default_factory=list)
    needs_secrets: bool = False
    needs_filesystem: bool = False
    needs_shell: bool = False
    template_config: dict[str, Any] = field(default_factory=dict)
    source_channel: str = "user_confirmed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs),
            "kind": self.kind,
            "allowed_domains": list(self.allowed_domains),
            "needs_secrets": bool(self.needs_secrets),
            "needs_filesystem": bool(self.needs_filesystem),
            "needs_shell": bool(self.needs_shell),
            "template_config": dict(self.template_config),
            "source_channel": self.source_channel,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ToolSpec":
        return cls(
            name=str(raw.get("name", "")).strip(),
            description=str(raw.get("description", "")).strip(),
            inputs=dict(raw.get("inputs") or {}),
            outputs=dict(raw.get("outputs") or {}),
            kind=str(raw.get("kind") or "http_get_json").strip(),
            allowed_domains=list(raw.get("allowed_domains") or []),
            needs_secrets=bool(raw.get("needs_secrets", False)),
            needs_filesystem=bool(raw.get("needs_filesystem", False)),
            needs_shell=bool(raw.get("needs_shell", False)),
            template_config=dict(raw.get("template_config") or {}),
            source_channel=str(raw.get("source_channel") or "user_confirmed").strip(),
        )

    def render_readback(self) -> str:
        """Return a concise readback string for Gemini to confirm with the user."""
        domains = ", ".join(self.allowed_domains) if self.allowed_domains else "none"
        inputs_desc = ", ".join(self.inputs.keys()) if self.inputs else "none"
        outputs_desc = ", ".join(self.outputs.keys()) if self.outputs else "summary"
        return (
            f"Tool '{self.name}' ({self.kind}): {self.description}. "
            f"Inputs: {inputs_desc}. Outputs: {outputs_desc}. Allowed domains: {domains}."
        )


def validate_spec(spec: ToolSpec) -> ToolSpec:
    """Validate *spec* strictly and return a normalized copy."""
    src = (spec.source_channel or "").strip().lower()
    if src in UNTRUSTED_SPEC_SOURCES or src not in TRUSTED_SPEC_SOURCES:
        raise SpecValidationError(
            f"Untrusted tool spec source '{spec.source_channel}': "
            "specs may only come from confirmed user requests."
        )

    name = (spec.name or "").strip()
    if not TOOL_NAME_RE.match(name):
        raise SpecValidationError(
            f"Invalid tool name '{name}': must match ^[a-z][a-z0-9_]{{2,40}}$."
        )

    desc = " ".join((spec.description or "").split())
    if not desc or len(desc) > 400:
        raise SpecValidationError(
            "Tool description must be non-empty and at most 400 characters."
        )

    if spec.kind not in VALID_KINDS:
        raise SpecValidationError(
            f"Unsupported tool kind '{spec.kind}': expected one of {VALID_KINDS}."
        )

    if not isinstance(spec.inputs, dict) or not isinstance(spec.outputs, dict):
        raise SpecValidationError("inputs and outputs must be JSON schema dicts.")

    domains = [normalize_domain(d) for d in (spec.allowed_domains or [])]

    return ToolSpec(
        name=name,
        description=desc,
        inputs=dict(spec.inputs),
        outputs=dict(spec.outputs),
        kind=spec.kind,
        allowed_domains=domains,
        needs_secrets=bool(spec.needs_secrets),
        needs_filesystem=bool(spec.needs_filesystem),
        needs_shell=bool(spec.needs_shell),
        template_config=dict(spec.template_config),
        source_channel=src,
    )
