"""NVIDIA SystemOne triage and permission checks for tool requests."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from .. import config
from ..healing import healing_guard, redact_and_truncate
from .spec import ToolSpec

logger = logging.getLogger("2026.tool_builder.triage")

TRIAGE_OPTIONS = ("safe_template", "needs_custom_code", "reject")


@dataclass(frozen=True)
class TriageResult:
    """Structured triage decision from NVIDIA SystemOne + local policy checks."""

    decision: str  # safe_template | needs_custom_code | reject | clarify
    confidence: float = 0.0
    needs_clarification: bool = False
    clarifying_question: str = ""
    rejected_reason: str = ""
    needs_secrets: bool = False
    needs_filesystem: bool = False
    needs_shell: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "confidence": self.confidence,
            "needs_clarification": self.needs_clarification,
            "clarifying_question": self.clarifying_question,
            "rejected_reason": self.rejected_reason,
            "needs_secrets": self.needs_secrets,
            "needs_filesystem": self.needs_filesystem,
            "needs_shell": self.needs_shell,
        }


async def _ask_yes_no(
    client: Any,
    state: str,
    question: str,
    *,
    min_confidence: float,
) -> tuple[Optional[bool], float]:
    with healing_guard():
        res = await client.query(state=state, question=question, timeout=8.0)
    if not isinstance(res, dict) or "error" in res:
        return None, 0.0
    conf = float(res.get("confidence") or 0.0)
    if conf < min_confidence:
        return None, conf
    verdict = str(res.get("verdict") or "").strip().lower()
    if verdict == "yes":
        return True, conf
    if verdict == "no":
        return False, conf
    return None, conf


async def triage_spec(
    spec: ToolSpec,
    *,
    client: Any = None,
    min_confidence: Optional[float] = None,
    allow_custom_code: Optional[bool] = None,
) -> TriageResult:
    """Triage *spec* using NVIDIA's decision model under ``healing_guard()``.

    Rejects permission requests for secrets, shell execution, or filesystem
    writes unless explicitly enabled in configuration. Asks a clarifying
    question when NVIDIA confidence is below ``NVIDIA_MIN_CONFIDENCE``.
    """
    # Explicit spec flags fail fast on disabled dangerous capabilities.
    if spec.needs_secrets and not config.TOOL_BUILDER_ALLOW_SECRETS:
        return TriageResult(
            decision="reject",
            confidence=1.0,
            rejected_reason="Tool requires secrets/credentials, which is disabled.",
            needs_secrets=True,
        )
    if spec.needs_filesystem and not config.TOOL_BUILDER_ALLOW_FILESYSTEM:
        return TriageResult(
            decision="reject",
            confidence=1.0,
            rejected_reason="Tool requires filesystem write access, which is disabled.",
            needs_filesystem=True,
        )
    if spec.needs_shell and not config.TOOL_BUILDER_ALLOW_SHELL:
        return TriageResult(
            decision="reject",
            confidence=1.0,
            rejected_reason="Tool requires shell execution, which is disabled.",
            needs_shell=True,
        )

    if client is None:
        from ..tools.nvidia import NvidiaClient

        client = NvidiaClient()

    if not getattr(client, "is_configured", False):
        return TriageResult(
            decision="clarify",
            confidence=0.0,
            needs_clarification=True,
            clarifying_question=(
                f"NVIDIA triage is unavailable. Please confirm whether tool '{spec.name}' "
                "can run as a simple read-only JSON GET lookup (`http_get_json`)."
            ),
        )

    threshold = (
        config.NVIDIA_MIN_CONFIDENCE
        if min_confidence is None
        else float(min_confidence)
    )
    state = redact_and_truncate(
        (
            f"name={spec.name}; kind={spec.kind}; "
            f"description={spec.description}; "
            f"domains={','.join(spec.allowed_domains) or 'none'}"
        ),
        limit=200,
    )

    try:
        with healing_guard():
            choice_res = await client.query(
                state=state,
                question=(
                    "Classify this requested voice assistant tool into one implementation tier: "
                    "safe_template (read-only http_get_json config), needs_custom_code, or reject."
                ),
                options=list(TRIAGE_OPTIONS),
                timeout=8.0,
            )
    except Exception as exc:
        logger.warning("Triage call failed: %s", redact_and_truncate(exc, limit=200))
        choice_res = {"error": "triage exception"}

    if not isinstance(choice_res, dict) or "error" in choice_res:
        return TriageResult(
            decision="clarify",
            confidence=0.0,
            needs_clarification=True,
            clarifying_question=(
                f"Could not triage '{spec.name}' right now. Should it only fetch read-only "
                "JSON data from a specific URL without secrets or local file writes?"
            ),
        )

    conf = float(choice_res.get("confidence") or 0.0)
    verdict = str(choice_res.get("verdict") or "").strip()
    if conf < threshold or verdict not in TRIAGE_OPTIONS:
        return TriageResult(
            decision="clarify",
            confidence=conf,
            needs_clarification=True,
            clarifying_question=(
                f"I want to be sure about '{spec.name}'. Which domain should it query, "
                "and is it strictly a read-only JSON lookup without secrets or shell commands?"
            ),
        )

    if verdict == "reject":
        return TriageResult(
            decision="reject",
            confidence=conf,
            rejected_reason="Triage rejected this tool request as unsafe or out of scope.",
        )

    try:
        ask_secrets, c1 = await _ask_yes_no(
            client, state, "Does this tool require API keys, tokens, or secrets?", min_confidence=threshold
        )
        ask_fs, c2 = await _ask_yes_no(
            client, state, "Does this tool require writing or deleting local files?", min_confidence=threshold
        )
        ask_shell, c3 = await _ask_yes_no(
            client, state, "Does this tool require executing shell or system commands?", min_confidence=threshold
        )
    except Exception as exc:
        logger.warning("Triage safety check failed: %s", redact_and_truncate(exc, limit=200))
        return TriageResult(
            decision="clarify",
            confidence=0.0,
            needs_clarification=True,
            clarifying_question=(
                f"Please clarify if '{spec.name}' needs any secrets, file writes, or shell access."
            ),
        )

    if ask_secrets is None or ask_fs is None or ask_shell is None:
        return TriageResult(
            decision="clarify",
            confidence=min(conf, c1, c2, c3),
            needs_clarification=True,
            clarifying_question=(
                f"Could you confirm whether '{spec.name}' needs any credentials, file writes, "
                "or shell commands?"
            ),
        )

    if ask_secrets and not config.TOOL_BUILDER_ALLOW_SECRETS:
        return TriageResult(
            decision="reject",
            confidence=min(conf, c1),
            rejected_reason="Triage determined the tool requires secrets, which is disabled.",
            needs_secrets=True,
        )
    if ask_fs and not config.TOOL_BUILDER_ALLOW_FILESYSTEM:
        return TriageResult(
            decision="reject",
            confidence=min(conf, c2),
            rejected_reason="Triage determined the tool requires filesystem writes, which is disabled.",
            needs_filesystem=True,
        )
    if ask_shell and not config.TOOL_BUILDER_ALLOW_SHELL:
        return TriageResult(
            decision="reject",
            confidence=min(conf, c3),
            rejected_reason="Triage determined the tool requires shell commands, which is disabled.",
            needs_shell=True,
        )

    custom_ok = (
        config.TOOL_BUILDER_ALLOW_CUSTOM_CODE
        if allow_custom_code is None
        else allow_custom_code
    )
    if verdict == "needs_custom_code" and not custom_ok:
        return TriageResult(
            decision="reject",
            confidence=conf,
            rejected_reason=(
                "Custom Python tool generation is disabled (TOOL_BUILDER_ALLOW_CUSTOM_CODE=false)."
            ),
        )

    return TriageResult(
        decision=verdict,
        confidence=conf,
        needs_secrets=bool(ask_secrets),
        needs_filesystem=bool(ask_fs),
        needs_shell=bool(ask_shell),
    )
