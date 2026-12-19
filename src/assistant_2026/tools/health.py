"""Live on-demand system health check tool for 2026."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from livekit.agents import llm

from .. import config
from ..healing import (
    HealingRuntime,
    get_active_runtime,
    is_integration_configured,
    probe_fs,
    probe_gemini,
    probe_github,
    probe_livekit,
    probe_memory,
    probe_nvidia,
    probe_web,
    redact_and_truncate,
)
from ..logging_setup import log_command_output

logger = logging.getLogger("2026.tools.health")


async def run_system_health(
    *,
    runtime: Optional[HealingRuntime] = None,
    probes_override: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run live non-destructive health probes across configured integrations."""
    rt = runtime or get_active_runtime() or HealingRuntime()
    t0 = time.monotonic()

    probe_fns = probes_override or {
        "gemini": probe_gemini,
        "nvidia": probe_nvidia,
        "github": probe_github,
        "memory": lambda: probe_memory(rt.memory),
        "livekit": lambda: probe_livekit(rt.room),
        "fs": probe_fs,
        "web": probe_web,
    }

    results: dict[str, str] = {}
    for name, fn in probe_fns.items():
        if probes_override is None and not is_integration_configured(name, rt):
            results[name] = "skipped_unconfigured"
            continue
        try:
            ok = bool(await fn())
            results[name] = "ok" if ok else "unhealthy"
            if ok and rt.integration_down.get(name):
                rt.integration_down[name] = False
        except Exception as exc:
            logger.warning(
                "Health check probe %s failed: %s",
                name,
                redact_and_truncate(exc, limit=160),
            )
            results[name] = "unhealthy"

    down = sorted(k for k, v in rt.integration_down.items() if v)
    quarantined = sorted(rt.quarantined_plugins)
    duration_ms = (time.monotonic() - t0) * 1000.0
    all_ok = all(v in {"ok", "skipped_unconfigured"} for v in results.values()) and not down

    summary_line = ", ".join(f"{k}={v}" for k, v in results.items())
    log_command_output(
        "health",
        "system_health",
        ok=all_ok,
        exit_code=0 if all_ok else 1,
        duration_ms=duration_ms,
        output=summary_line,
        error=summary_line,
    )
    logging.getLogger("2026.healing").info("Live system_health: %s", summary_line)

    return {
        "ok": all_ok,
        "probes": results,
        "down": down,
        "quarantined_plugins": quarantined,
        "tool_builder_enabled": config.TOOL_BUILDER_ENABLED,
        "duration_ms": round(duration_ms, 1),
    }


@llm.function_tool(
    name="system_health",
    description=(
        "Run live real-time health checks across Gemini, NVIDIA SystemOne, GitHub, "
        "SQLite memory, repository filesystem, and LiveKit connection state. "
        "Always call this tool when asked whether integrations are healthy instead of guessing from past memory."
    ),
)
async def system_health() -> str:
    """Execute live health probes and return a plain, voice-friendly summary."""
    report = await run_system_health()
    parts = [f"{k}: {v}" for k, v in report["probes"].items()]
    down = ", ".join(report["down"]) if report["down"] else "none"
    quar = (
        ", ".join(report["quarantined_plugins"])
        if report["quarantined_plugins"]
        else "none"
    )
    overall = "all checked integrations healthy" if report["ok"] else "issues detected"
    return (
        f"Live health status ({overall}, {report['duration_ms']}ms): "
        f"{'; '.join(parts)}. Currently down: {down}. Quarantined plugins: {quar}."
    )
