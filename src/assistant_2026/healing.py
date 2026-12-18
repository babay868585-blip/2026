"""Self-healing integration loop, error classification, probes, and watchdog."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import email.utils
import inspect
import logging
import os
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Literal, Mapping, Optional, Sequence, TypeVar

import aiohttp

from . import config

logger = logging.getLogger("2026.healing")

T = TypeVar("T")

REMEDIATION_WHITELIST: tuple[str, ...] = (
    "retry_backoff",
    "reload_env",
    "reset_http_session",
    "use_fallback_model",
    "reconnect_livekit",
    "pause_integration",
    "escalate_to_user",
)

PERMANENT_HTTP_STATUSES = frozenset({401, 403, 404})
TRANSIENT_HTTP_STATUSES = frozenset({408, 429})

_SENSITIVE_ENV_SUFFIXES = ("_API_KEY", "_KEY", "_TOKEN", "_SECRET", "_PASSWORD")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"\bBasic\s+[A-Za-z0-9+/]+=*", re.IGNORECASE), "Basic [REDACTED]"),
    (
        re.compile(
            r"(?i)(authorization\s*[:=]\s*['\"]?(?:bearer\s+|basic\s+|token\s+)?)[^\s,;'\"]+"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)((?:api[_-]?key|apikey|token|secret|password|pat|x-api-key|x-goog-api-key)"
            r"\s*[:=]\s*['\"]?)[^\s&,;'\"]+"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)([?&](?:key|api_key|apikey|token|access_token)=)[^&\s'\"]+"),
        r"\1[REDACTED]",
    ),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{8,}\b"), "[REDACTED]"),
    (re.compile(r"\bnvapi-[0-9A-Za-z\-_]{8,}\b"), "[REDACTED]"),
    (re.compile(r"\bgh[pousr]_[0-9A-Za-z_]{8,}\b"), "[REDACTED]"),
    (re.compile(r"\bgithub_pat_[0-9A-Za-z_]{8,}\b"), "[REDACTED]"),
    (re.compile(r"\bsk-[0-9A-Za-z\-_]{8,}\b"), "[REDACTED]"),
)

_STATUS_RE = re.compile(
    r"(?:\bhttp\s+|\bstatus(?:[_\s:=]+)|\(|\bcode[=:\s]+)(4\d{2}|5\d{2})\b",
    re.IGNORECASE,
)
_RETRY_AFTER_RE = re.compile(r"retry[-_\s]?after\s*[:=]\s*(\d+(?:\.\d+)?)", re.IGNORECASE)

_PERMANENT_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bHTTP\s*40[134]\b", re.IGNORECASE),
    re.compile(r"\((?:401|403|404)\)"),
    re.compile(r"\bunauthorized\b", re.IGNORECASE),
    re.compile(r"\bforbidden\b", re.IGNORECASE),
    re.compile(r"\bbad credentials\b", re.IGNORECASE),
    re.compile(r"\bauthentication failed\b", re.IGNORECASE),
    re.compile(r"\binvalid[_\s-]+(?:api[_\s-]+)?key\b", re.IGNORECASE),
    re.compile(r"\bapi[_\s-]+key[_\s-]+(?:not\s+valid|invalid)\b", re.IGNORECASE),
    re.compile(r"\binvalid[_\s-]+token\b", re.IGNORECASE),
    re.compile(r"\binvalid[_\s-]+model\b", re.IGNORECASE),
    re.compile(r"\bmodel\s+not\s+found\b", re.IGNORECASE),
    re.compile(r"\bnot\s+configured\b", re.IGNORECASE),
    re.compile(r"\bpermission[_\s-]+denied\b", re.IGNORECASE),
)

_inside_healing: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "assistant_2026_inside_healing", default=False
)
_active_runtime: contextvars.ContextVar["HealingRuntime | None"] = contextvars.ContextVar(
    "assistant_2026_healing_runtime", default=None
)
_fallback_runtime: "HealingRuntime | None" = None


def in_healing_guard() -> bool:
    """Return True when inside a probe or diagnostic call to avoid recursion."""
    return _inside_healing.get()


@contextlib.contextmanager
def healing_guard():
    """Temporarily mark execution as inside a probe or diagnosis call."""
    token = _inside_healing.set(True)
    try:
        yield
    finally:
        _inside_healing.reset(token)


def get_active_runtime() -> "HealingRuntime | None":
    """Return the active session's ``HealingRuntime``, if one is set."""
    return _active_runtime.get() or _fallback_runtime


def set_active_runtime(runtime: "HealingRuntime | None") -> None:
    """Set the active ``HealingRuntime`` for tools and probes."""
    global _fallback_runtime
    _fallback_runtime = runtime
    _active_runtime.set(runtime)


def _known_env_secrets(extra_secrets: Sequence[str] = ()) -> list[str]:
    secrets: list[str] = []
    for val in extra_secrets:
        if isinstance(val, str) and len(val.strip()) >= 4:
            secrets.append(val.strip())
    for key, val in os.environ.items():
        if key.upper().endswith(_SENSITIVE_ENV_SUFFIXES):
            cleaned = val.strip()
            if (
                len(cleaned) >= 6
                and not cleaned.startswith("your_")
                and cleaned != "[REDACTED]"
            ):
                secrets.append(cleaned)
    # Longest first to avoid partial masking leaks
    return sorted(set(secrets), key=len, reverse=True)


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Mask known API keys, tokens, and Authorization values in *text*."""
    cleaned = str(text or "")
    for secret in _known_env_secrets(extra_secrets):
        if secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def redact_and_truncate(
    text: Any,
    *,
    limit: int = 200,
    extra_secrets: Sequence[str] = (),
) -> str:
    """Redact secrets, collapse whitespace, and cap length at *limit* characters."""
    safe = " ".join(redact_secrets(str(text or ""), extra_secrets).split())
    if limit <= 0:
        return ""
    if len(safe) <= limit:
        return safe
    if limit <= 3:
        return safe[:limit]
    return safe[: limit - 3].rstrip() + "..."


@dataclass
class Incident:
    """Structured record of an integration failure and its healing progress."""

    integration: str
    error_type: str
    message: str
    classification: Literal["permanent", "transient"]
    attempt: int = 1
    status: Optional[int] = None
    retry_after: Optional[float] = None
    chosen_action: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class IntegrationDown(RuntimeError):
    """Raised when an integration cannot recover within retry/time bounds."""

    def __init__(
        self,
        integration: str,
        reason: str,
        *,
        incident: Optional[Incident] = None,
    ) -> None:
        self.integration = integration
        self.reason = redact_and_truncate(reason, limit=200)
        self.incident = incident
        super().__init__(f"{integration} integration down: {self.reason}")


def _extract_status(exc: BaseException) -> Optional[int]:
    for attr in ("status", "status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    match = _STATUS_RE.search(str(exc))
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def extract_retry_after(exc: BaseException) -> Optional[float]:
    """Parse ``Retry-After`` seconds (numeric or HTTP-date) when present."""
    direct = getattr(exc, "retry_after", None)
    if isinstance(direct, (int, float)) and direct >= 0:
        return float(direct)

    headers = getattr(exc, "headers", None)
    if headers and hasattr(headers, "items"):
        for k, v in headers.items():
            if str(k).lower() == "retry-after":
                parsed = _parse_retry_after_value(str(v))
                if parsed is not None:
                    return parsed

    match = _RETRY_AFTER_RE.search(str(exc))
    if match:
        try:
            return max(0.0, float(match.group(1)))
        except ValueError:
            return None
    return None


def _parse_retry_after_value(raw: str) -> Optional[float]:
    val = raw.strip()
    if not val:
        return None
    try:
        return max(0.0, float(val))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


def classify(exc: BaseException) -> Literal["permanent", "transient"]:
    """Classify *exc* as ``'permanent'`` or ``'transient'``."""
    status = _extract_status(exc)
    if status in PERMANENT_HTTP_STATUSES:
        return "permanent"

    text = str(exc)
    for pattern in _PERMANENT_TEXT_PATTERNS:
        if pattern.search(text):
            return "permanent"

    if status in TRANSIENT_HTTP_STATUSES or (status is not None and 500 <= status < 600):
        return "transient"

    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError, OSError)):
        return "transient"

    return "transient"


async def _invoke(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


async def _run_probe(probe: Callable[[], Awaitable[bool] | bool]) -> bool:
    try:
        with healing_guard():
            return bool(await _invoke(probe))
    except Exception as exc:
        logger.warning("Health probe failed: %s", redact_and_truncate(exc, limit=200))
        return False


class HealingRuntime:
    """In-memory runtime state, remediation handlers, and reporting for a session."""

    def __init__(
        self,
        *,
        session: Any = None,
        memory: Any = None,
        room: Any = None,
        reconnect_callback: Optional[Callable[[], Any]] = None,
        pause_cooldown_s: float = 30.0,
        console_stream: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.session = session
        self.memory = memory
        self.room = room
        self.reconnect_callback = reconnect_callback
        self.pause_cooldown_s = max(1.0, float(pause_cooldown_s))
        self.console_stream = console_stream
        self.http_session: Optional[aiohttp.ClientSession] = None
        self.fallback_models: dict[str, bool] = {}
        self.paused_until: dict[str, float] = {}
        self.integration_down: dict[str, bool] = {}

    def get_http_session(self, timeout: float = 20.0) -> aiohttp.ClientSession:
        """Return a reusable ``aiohttp.ClientSession``, creating one if closed/unset."""
        if self.http_session is None or self.http_session.closed:
            self.http_session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=timeout)
            )
        return self.http_session

    async def close(self) -> None:
        """Close any managed HTTP session safely."""
        if self.http_session is not None and not self.http_session.closed:
            try:
                await self.http_session.close()
            except Exception:
                pass
        self.http_session = None

    def is_paused(self, name: str) -> bool:
        until = self.paused_until.get(name, 0.0)
        return until > time.monotonic()

    def _emit_console(self, line: str) -> None:
        safe = redact_and_truncate(line, limit=200)
        logger.warning("[healing-console] %s", safe)
        if self.console_stream is not None:
            self.console_stream(safe)

    async def report(self, event: str, incident: Incident, message: str) -> None:
        """Report incident/recovery via logging, memory failure log, and Gemini voice."""
        safe_msg = redact_and_truncate(message, limit=200)
        safe_reason = redact_and_truncate(incident.message, limit=200)

        if event == "incident":
            self.integration_down[incident.integration] = True
            logger.warning(
                "Integration incident [%s] (%s): %s",
                incident.integration,
                incident.classification,
                safe_reason,
            )
            if self.memory is not None:
                try:
                    await self.memory.record_failure(
                        user_message=f"integration:{incident.integration}",
                        tool=incident.integration,
                        reason=safe_reason,
                        args={
                            "classification": incident.classification,
                            "status": incident.status,
                            "attempt": incident.attempt,
                        },
                    )
                except Exception as mem_exc:
                    logger.warning(
                        "Failed to record failure in memory: %s",
                        redact_and_truncate(mem_exc, limit=200),
                    )
        elif event == "recovered":
            self.integration_down[incident.integration] = False
            self.paused_until.pop(incident.integration, None)
            logger.info("Integration recovered [%s]: %s", incident.integration, safe_msg)
        else:
            logger.warning("Integration notice [%s/%s]: %s", incident.integration, event, safe_msg)

        gemini_down = (
            incident.integration == "gemini"
            or self.integration_down.get("gemini", False)
        )
        if self.session is None or gemini_down:
            self._emit_console(safe_msg)
            return

        if event == "incident":
            prompt = (
                f"Briefly tell the user in one short sentence that the {incident.integration} "
                f"integration hit an issue ({safe_reason}) and you are working on recovering it."
            )
        elif event == "recovered":
            prompt = (
                f"Briefly confirm to the user in one short sentence that the {incident.integration} "
                "integration has recovered and is healthy again."
            )
        else:
            return

        try:
            await self.session.generate_reply(instructions=prompt)
        except Exception as speak_exc:
            if incident.integration == "gemini" or "gemini" in str(speak_exc).lower():
                self.integration_down["gemini"] = True
            self._emit_console(
                f"{safe_msg} (voice report unavailable: {redact_and_truncate(speak_exc, limit=100)})"
            )

    def build_actions(self) -> dict[str, Callable[[Incident], Awaitable[str]]]:
        """Build deterministic remediation actions bound to this runtime."""

        async def _retry_backoff(incident: Incident) -> str:
            return f"retry_backoff selected for {incident.integration}"

        async def _reload_env(incident: Incident) -> str:
            config.reload_env()
            return f"reloaded environment in memory for {incident.integration}"

        async def _reset_http_session(incident: Incident) -> str:
            await self.close()
            return f"reset HTTP session for {incident.integration}"

        async def _use_fallback_model(incident: Incident) -> str:
            self.fallback_models[incident.integration] = True
            return f"enabled fallback model flag for {incident.integration}"

        async def _reconnect_livekit(incident: Incident) -> str:
            if self.reconnect_callback is not None:
                await _invoke(self.reconnect_callback)
                return "triggered LiveKit reconnect callback"
            return "LiveKit reconnect requested (no callback registered)"

        async def _pause_integration(incident: Incident) -> str:
            self.paused_until[incident.integration] = time.monotonic() + self.pause_cooldown_s
            return f"paused {incident.integration} for {self.pause_cooldown_s:.0f}s"

        async def _escalate_to_user(incident: Incident) -> str:
            self.integration_down[incident.integration] = True
            logger.error(
                "Escalating integration failure [%s]: %s",
                incident.integration,
                redact_and_truncate(incident.message, limit=200),
            )
            return f"escalated {incident.integration} to user"

        return {
            "retry_backoff": _retry_backoff,
            "reload_env": _reload_env,
            "reset_http_session": _reset_http_session,
            "use_fallback_model": _use_fallback_model,
            "reconnect_livekit": _reconnect_livekit,
            "pause_integration": _pause_integration,
            "escalate_to_user": _escalate_to_user,
        }


_DEFAULT_RUNTIME = HealingRuntime()
DEFAULT_ACTIONS = _DEFAULT_RUNTIME.build_actions()


async def default_report(event: str, incident: Incident, message: str) -> None:
    """Report via active session runtime when present, or the fallback runtime."""
    runtime = get_active_runtime() or _DEFAULT_RUNTIME
    await runtime.report(event, incident, message)


async def _apply_action(
    actions: Mapping[str, Callable[[Incident], Any]],
    action_key: str,
    incident: Incident,
) -> None:
    safe_key = action_key if action_key in REMEDIATION_WHITELIST else "retry_backoff"
    handler = actions.get(safe_key) or actions.get("retry_backoff")
    if handler is None:
        return
    try:
        await _invoke(handler, incident)
    except Exception as exc:
        logger.warning(
            "Remediation action '%s' failed for %s: %s",
            safe_key,
            incident.integration,
            redact_and_truncate(exc, limit=200),
        )


async def diagnose_with_nvidia(
    incident: Incident,
    options: Sequence[str] = REMEDIATION_WHITELIST,
    *,
    client: Any = None,
    min_confidence: Optional[float] = None,
) -> str:
    """Ask NVIDIA SystemOne to select a whitelisted remediation action."""
    if incident.integration.strip().lower() == "nvidia":
        logger.debug("Skipping NVIDIA self-diagnosis to avoid circular dependency")
        return "retry_backoff"

    valid_options = [opt for opt in options if opt in REMEDIATION_WHITELIST]
    if not valid_options:
        valid_options = list(REMEDIATION_WHITELIST)

    if client is None:
        from .tools.nvidia import NvidiaClient

        client = NvidiaClient()

    if not getattr(client, "is_configured", True):
        return "retry_backoff"

    state = redact_and_truncate(
        (
            f"integration={incident.integration}; "
            f"classification={incident.classification}; "
            f"error_type={incident.error_type}; "
            f"status={incident.status}; "
            f"attempt={incident.attempt}; "
            f"message={incident.message}"
        ),
        limit=200,
    )
    question = (
        f"Integration '{incident.integration}' failed with a {incident.classification} "
        "error. Which single remediation option is best next?"
    )

    try:
        with healing_guard():
            result = await client.query(
                state=state,
                question=question,
                options=valid_options,
                timeout=8.0,
            )
    except Exception as exc:
        logger.warning(
            "NVIDIA diagnosis call raised (%s); defaulting to retry_backoff",
            redact_and_truncate(exc, limit=200),
        )
        return "retry_backoff"

    if not isinstance(result, dict) or "error" in result:
        return "retry_backoff"

    threshold = (
        config.NVIDIA_MIN_CONFIDENCE
        if min_confidence is None
        else float(min_confidence)
    )
    try:
        confidence = float(result.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    if confidence < threshold:
        logger.info(
            "NVIDIA confidence %.2f < %.2f; defaulting to retry_backoff",
            confidence,
            threshold,
        )
        return "retry_backoff"

    verdict = str(result.get("verdict") or "").strip()
    if verdict not in REMEDIATION_WHITELIST or verdict not in valid_options:
        logger.warning(
            "Unknown NVIDIA verdict '%s'; falling back to retry_backoff",
            redact_and_truncate(verdict, limit=60),
        )
        return "retry_backoff"

    return verdict


# ─────────────────────────────────────────────────────────────────────────────
# INTEGRATION HEALTH PROBES
# ─────────────────────────────────────────────────────────────────────────────


async def probe_gemini(
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    *,
    client: Any = None,
) -> bool:
    """Run a tiny Gemini generate_content health check."""
    key = (api_key if api_key is not None else config.GEMINI_API_KEY).strip()
    if not key or key.startswith("your_"):
        return False

    runtime = get_active_runtime()
    default_model = (
        config.GEMINI_FALLBACK_MODEL
        if runtime and runtime.fallback_models.get("gemini")
        else config.GEMINI_PROBE_MODEL
    )
    target_model = (model or default_model).strip()

    try:
        with healing_guard():
            if client is None:
                from google import genai
                from google.genai import types as gtypes

                client = genai.Client(api_key=key)
                resp = await client.aio.models.generate_content(
                    model=target_model,
                    contents="ping",
                    config=gtypes.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=4,
                    ),
                )
                return bool(resp is not None)
            resp = await client.aio.models.generate_content(
                model=target_model,
                contents="ping",
            )
            return bool(resp is not None)
    except Exception as exc:
        logger.warning("Gemini probe failed: %s", redact_and_truncate(exc, limit=200))
        return False


async def probe_nvidia(client: Any = None) -> bool:
    """Run a tiny NVIDIA SystemOne yes/no probe."""
    if client is None:
        from .tools.nvidia import NvidiaClient

        client = NvidiaClient()
    if not getattr(client, "is_configured", False):
        return False
    try:
        with healing_guard():
            res = await client.query(
                state="System health probe check.",
                question="Is the decision service healthy and ready?",
                timeout=5.0,
            )
        return isinstance(res, dict) and "error" not in res and res.get("verdict") in {"yes", "no"}
    except Exception as exc:
        logger.warning("NVIDIA probe failed: %s", redact_and_truncate(exc, limit=200))
        return False


async def probe_github(client: Any = None) -> bool:
    """Run a read-only ``GET /user`` probe against GitHub."""
    if client is None:
        from .tools.github import GitHubClient

        client = GitHubClient()
    try:
        with healing_guard():
            data = await client.request("GET", "/user")
        return isinstance(data, dict) and bool(data.get("login"))
    except Exception as exc:
        logger.warning("GitHub probe failed: %s", redact_and_truncate(exc, limit=200))
        return False


async def probe_memory(memory: Any = None) -> bool:
    """Run ``SELECT 1`` against the SQLite memory connection."""
    if memory is None:
        runtime = get_active_runtime()
        memory = runtime.memory if runtime is not None else None
    if memory is None or getattr(memory, "_closed", False) or getattr(memory, "db", None) is None:
        return False
    try:
        async with memory.db.execute("SELECT 1") as cur:
            row = await cur.fetchone()
        return row is not None and row[0] == 1
    except Exception as exc:
        logger.warning("Memory probe failed: %s", redact_and_truncate(exc, limit=200))
        return False


async def probe_livekit(room: Any = None) -> bool:
    """Inspect LiveKit room connection state."""
    if room is None:
        runtime = get_active_runtime()
        room = runtime.room if runtime is not None else None
    if room is None:
        return False
    try:
        state = getattr(room, "connection_state", None)
        if state is not None:
            state_name = getattr(state, "name", None)
            if isinstance(state_name, str):
                return state_name in {"CONN_CONNECTED", "CONNECTED"}
            if isinstance(state, bool):
                return state
            if isinstance(state, int):
                return state == 1
            if str(state).upper() in {"CONN_CONNECTED", "CONNECTED", "1"}:
                return True
            return False
        isconnected = getattr(room, "isconnected", None)
        if callable(isconnected):
            return bool(isconnected())
        return False
    except Exception as exc:
        logger.warning("LiveKit probe failed: %s", redact_and_truncate(exc, limit=200))
        return False


def build_default_probes(runtime: Optional[HealingRuntime] = None) -> dict[str, Callable[[], Awaitable[bool]]]:
    """Create default async probes for gemini, nvidia, github, memory, and livekit."""
    rt = runtime or get_active_runtime() or _DEFAULT_RUNTIME
    return {
        "gemini": probe_gemini,
        "nvidia": probe_nvidia,
        "github": probe_github,
        "memory": lambda: probe_memory(rt.memory),
        "livekit": lambda: probe_livekit(rt.room),
    }


# ─────────────────────────────────────────────────────────────────────────────
# HEALING LOOP & WATCHDOG
# ─────────────────────────────────────────────────────────────────────────────


async def heal(
    name: str,
    call: Callable[[], Awaitable[T]],
    probe: Optional[Callable[[], Awaitable[bool] | bool]] = None,
    *,
    report: Optional[Callable[..., Any]] = None,
    diagnose: Optional[Callable[[Incident, Sequence[str]], Any]] = None,
    actions: Optional[Mapping[str, Callable[[Incident], Any]]] = None,
    max_attempts: int = config.HEAL_MAX_ATTEMPTS,
    budget_s: float = config.HEAL_BUDGET_SECONDS,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
) -> T:
    """Execute *call* with bounded diagnose-remediate-retry-verify self-healing.

    Retries only when an error is transient and within *max_attempts* / *budget_s*.
    After recovering from any failure, *probe* must pass twice consecutively before
    recovery is confirmed once via *report*.
    """
    attempts_limit = max(1, int(max_attempts))
    budget_limit = max(0.0, float(budget_s))
    deadline = time.monotonic() + budget_limit

    reporter = report if report is not None else default_report
    diagnoser = diagnose if diagnose is not None else diagnose_with_nvidia
    if actions is not None:
        action_map = actions
    else:
        runtime = get_active_runtime()
        action_map = runtime.build_actions() if runtime is not None else DEFAULT_ACTIONS

    had_incident = False
    reported_incident = False
    confirmed_recovery = False
    last_incident: Optional[Incident] = None
    succeeded = False
    result: Any = None

    def _next_delay(attempt_num: int, retry_after: Optional[float]) -> float:
        base = min(30.0, 0.5 * (2 ** (attempt_num - 1)))
        jitter = random.uniform(0.0, base * 0.25)
        delay = base + jitter
        if retry_after is not None and retry_after > delay:
            delay = retry_after
        return max(0.0, delay)

    for attempt in range(1, attempts_limit + 1):
        if attempt > 1 and time.monotonic() >= deadline:
            reason = last_incident.message if last_incident else "retry budget exhausted"
            if last_incident is not None:
                await _apply_action(action_map, "escalate_to_user", last_incident)
            raise IntegrationDown(
                name,
                f"Exceeded time budget ({budget_limit:.0f}s): {reason}",
                incident=last_incident,
            )

        if not succeeded:
            try:
                result = await call()
                succeeded = True
            except Exception as exc:
                status = _extract_status(exc)
                retry_after = extract_retry_after(exc)
                classification = classify(exc)
                safe_msg = redact_and_truncate(
                    str(exc) or exc.__class__.__name__, limit=200
                )
                incident = Incident(
                    integration=name,
                    error_type=exc.__class__.__name__,
                    message=safe_msg,
                    classification=classification,
                    attempt=attempt,
                    status=status,
                    retry_after=retry_after,
                )
                had_incident = True
                last_incident = incident

                if not reported_incident:
                    reported_incident = True
                    await _invoke(
                        reporter,
                        "incident",
                        incident,
                        f"{name} integration failed ({classification}): {safe_msg}",
                    )

                if classification == "permanent":
                    await _apply_action(action_map, "escalate_to_user", incident)
                    raise IntegrationDown(name, safe_msg, incident=incident) from exc

                if attempt >= attempts_limit:
                    await _apply_action(action_map, "escalate_to_user", incident)
                    raise IntegrationDown(
                        name,
                        f"Failed after {attempts_limit} attempts: {safe_msg}",
                        incident=incident,
                    ) from exc

                with healing_guard():
                    chosen = await _invoke(
                        diagnoser, incident, list(REMEDIATION_WHITELIST)
                    )
                action_key = (
                    chosen
                    if isinstance(chosen, str) and chosen in REMEDIATION_WHITELIST
                    else "retry_backoff"
                )
                incident.chosen_action = action_key
                await _apply_action(action_map, action_key, incident)

                if action_key == "escalate_to_user":
                    raise IntegrationDown(
                        name,
                        f"Escalated after diagnosis: {safe_msg}",
                        incident=incident,
                    ) from exc

                delay = _next_delay(attempt, retry_after)
                remaining = deadline - time.monotonic()
                if remaining <= 0 or delay > remaining:
                    await _apply_action(action_map, "escalate_to_user", incident)
                    raise IntegrationDown(
                        name,
                        f"Exceeded time budget ({budget_limit:.0f}s): {safe_msg}",
                        incident=incident,
                    ) from exc
                await _invoke(sleep, delay)
                continue

        # call() succeeded cleanly
        if not had_incident:
            return result

        # Verify health with 2 consecutive probe passes before confirming recovery
        if probe is None:
            passed = True
        else:
            first_ok = await _run_probe(probe)
            second_ok = await _run_probe(probe) if first_ok else False
            passed = first_ok and second_ok

        if passed:
            if not confirmed_recovery and last_incident is not None:
                confirmed_recovery = True
                await _invoke(
                    reporter,
                    "recovered",
                    last_incident,
                    f"{name} integration recovered.",
                )
            return result

        probe_incident = Incident(
            integration=name,
            error_type="HealthProbeFailed",
            message=redact_and_truncate(
                f"{name} health probe failed after call succeeded", limit=200
            ),
            classification="transient",
            attempt=attempt,
        )
        last_incident = probe_incident

        if attempt >= attempts_limit:
            await _apply_action(action_map, "escalate_to_user", probe_incident)
            raise IntegrationDown(
                name,
                probe_incident.message,
                incident=probe_incident,
            )

        with healing_guard():
            chosen = await _invoke(
                diagnoser, probe_incident, list(REMEDIATION_WHITELIST)
            )
        action_key = (
            chosen
            if isinstance(chosen, str) and chosen in REMEDIATION_WHITELIST
            else "retry_backoff"
        )
        probe_incident.chosen_action = action_key
        await _apply_action(action_map, action_key, probe_incident)
        if action_key == "escalate_to_user":
            raise IntegrationDown(name, probe_incident.message, incident=probe_incident)

        delay = _next_delay(attempt, None)
        remaining = deadline - time.monotonic()
        if remaining <= 0 or delay > remaining:
            await _apply_action(action_map, "escalate_to_user", probe_incident)
            raise IntegrationDown(
                name,
                f"Exceeded time budget ({budget_limit:.0f}s): {probe_incident.message}",
                incident=probe_incident,
            )
        await _invoke(sleep, delay)

    raise IntegrationDown(
        name,
        last_incident.message if last_incident else "integration exhausted retries",
        incident=last_incident,
    )


async def watchdog(
    probes: Optional[Mapping[str, Callable[[], Awaitable[bool] | bool]]] = None,
    *,
    runtime: Optional[HealingRuntime] = None,
    interval_s: Optional[float] = None,
    diagnose: Optional[Callable[[Incident, Sequence[str]], Any]] = None,
    max_attempts: int = config.HEAL_MAX_ATTEMPTS,
    budget_s: float = config.HEAL_BUDGET_SECONDS,
    max_iterations: Optional[int] = None,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
) -> None:
    """Periodically probe integrations and trigger bounded self-healing when unhealthy."""
    rt = runtime or get_active_runtime() or _DEFAULT_RUNTIME
    probe_map = dict(probes) if probes is not None else build_default_probes(rt)
    wait_s = max(1.0, float(interval_s if interval_s is not None else config.HEAL_WATCHDOG_INTERVAL))
    actions = rt.build_actions()

    iteration = 0
    while max_iterations is None or iteration < max_iterations:
        await _invoke(sleep, wait_s)
        iteration += 1
        for name, probe_fn in probe_map.items():
            if rt.is_paused(name):
                continue
            ok = await _run_probe(probe_fn)
            if ok:
                if rt.integration_down.get(name):
                    second_ok = await _run_probe(probe_fn)
                    if second_ok:
                        await rt.report(
                            "recovered",
                            Incident(
                                integration=name,
                                error_type="Recovered",
                                message=f"{name} probe passed twice",
                                classification="transient",
                            ),
                            f"{name} integration recovered.",
                        )
                continue

            async def _failing_probe_call(_fn: Callable[[], Awaitable[bool] | bool] = probe_fn, _name: str = name) -> bool:
                if await _run_probe(_fn):
                    return True
                raise RuntimeError(f"{_name} health probe returned unhealthy")

            try:
                await heal(
                    name,
                    _failing_probe_call,
                    probe_fn,
                    report=rt.report,
                    diagnose=diagnose,
                    actions=actions,
                    max_attempts=max_attempts,
                    budget_s=budget_s,
                    sleep=sleep,
                )
            except IntegrationDown as exc:
                logger.warning(
                    "Watchdog integration %s remains down: %s",
                    name,
                    redact_and_truncate(exc.reason, limit=200),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Watchdog unexpected error probing %s: %s",
                    name,
                    redact_and_truncate(exc, limit=200),
                )
