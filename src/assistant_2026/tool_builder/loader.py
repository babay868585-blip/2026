"""Startup plugin loader with SHA-256 verification and sandboxed health probes."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from livekit.agents import llm

from .. import config
from ..healing import redact_and_truncate
from .jobs import JobStore, ToolJob
from .notify import ToolNotifier
from .registry import compute_plugin_hash, read_plugin_files
from .sandbox import run_plugin_call_in_sandbox, run_plugin_probe
from .templates import execute_http_get_json

logger = logging.getLogger("2026.tool_builder.loader")


@dataclass
class LoadedPlugin:
    """Verified plugin tool ready to register on ``Agent2026`` and probe in watchdog."""

    job: ToolJob
    name: str
    tool: Any
    probe: Callable[[], Awaitable[bool]]


def _build_plugin_function_tool(job: ToolJob, files: dict[str, str], kind: str) -> Any:
    name = str(job.spec.get("name") or job.job_id)
    description = str(job.spec.get("description") or f"User-approved plugin {name}.")
    spec_dict = dict(job.spec)

    async def _execute_plugin(params_json: str = "{}") -> str:
        try:
            args = json.loads(params_json) if params_json and params_json.strip() else {}
            if not isinstance(args, dict):
                return f"Plugin {name} error: params_json must decode to a JSON object."
        except Exception as exc:
            return f"Plugin {name} error: invalid JSON args ({redact_and_truncate(exc, limit=120)})"

        try:
            if kind == "http_get_json":
                out = await execute_http_get_json(spec_dict, args)
            else:
                out = await run_plugin_call_in_sandbox(files, args)
            return json.dumps(out, ensure_ascii=False, default=str)[:4000]
        except Exception as exc:
            return f"Plugin {name} error: {redact_and_truncate(exc, limit=200)}"

    _execute_plugin.__name__ = name
    _execute_plugin.__doc__ = (
        f"{description}\n\nArgs:\n    params_json: JSON object string matching the plugin input schema."
    )
    return llm.function_tool(name=name, description=description)(_execute_plugin)


async def load_approved_plugins(
    *,
    job_store: Optional[JobStore] = None,
    plugins_dir: Optional[Path] = None,
    notifier: Optional[ToolNotifier] = None,
    run_startup_probes: bool = True,
    probe_runner: Optional[Callable[[dict[str, str], bool], Awaitable[bool]]] = None,
) -> tuple[list[LoadedPlugin], list[ToolJob]]:
    """Verify SHA-256 hashes & startup health checks for approved/active plugins.

    Any hash mismatch or failing startup check (2 consecutive probes) marks the
    plugin ``quarantined`` and excludes it from the active tool list.
    """
    store = job_store or JobStore()
    base_dir = (Path(plugins_dir) if plugins_dir is not None else config.PLUGINS_DIR).resolve()
    noti = notifier or ToolNotifier(job_store=store)

    loaded: list[LoadedPlugin] = []
    quarantined: list[ToolJob] = []

    for job in store.list_jobs():
        if job.state not in {"installed_pending_restart", "active"}:
            continue

        tool_name = str(job.spec.get("name") or "")
        pdir = (Path(job.plugin_dir) if job.plugin_dir else (base_dir / tool_name)).resolve()
        if not pdir.is_relative_to(base_dir) or not pdir.exists():
            job.set_state("quarantined", error="Plugin directory missing or escaped plugins root.")
            job.add_log("Quarantined at startup: missing/invalid directory.")
            store.save(job)
            await noti.notify(job)
            quarantined.append(job)
            continue

        try:
            current_hash = compute_plugin_hash(pdir)
        except Exception as exc:
            msg = redact_and_truncate(exc, limit=200)
            job.set_state("quarantined", error=f"Hash verification error: {msg}")
            store.save(job)
            await noti.notify(job)
            quarantined.append(job)
            continue

        if not job.approved_hash or current_hash != job.approved_hash:
            job.set_state(
                "quarantined",
                error="Plugin hash mismatch against approved sha256; quarantined.",
            )
            job.add_log("Quarantined at startup: approved SHA-256 mismatch.")
            store.save(job)
            await noti.notify(job)
            quarantined.append(job)
            continue

        files = read_plugin_files(pdir)
        kind = str(job.spec.get("kind") or "http_get_json")
        include_src = (kind == "http_get_json")

        async def _probe(
            _files: dict[str, str] = files,
            _inc: bool = include_src,
        ) -> bool:
            if probe_runner is not None:
                return bool(await probe_runner(_files, _inc))
            return await run_plugin_probe(_files, include_src_path=_inc)

        if run_startup_probes:
            p1 = await _probe()
            p2 = await _probe() if p1 else False
            if not (p1 and p2):
                job.set_state(
                    "quarantined",
                    error="Plugin failed startup sandbox health check twice.",
                )
                job.add_log("Quarantined at startup: failed two consecutive health checks.")
                store.save(job)
                await noti.notify(job)
                quarantined.append(job)
                continue

        if job.state == "installed_pending_restart":
            job.set_state("active")
            job.add_log("Verified and activated at startup.")
            store.save(job)
            await noti.notify(job)

        tool_fn = _build_plugin_function_tool(job, files, kind)
        loaded.append(LoadedPlugin(job=job, name=tool_name, tool=tool_fn, probe=_probe))

    return loaded, quarantined


def quarantine_plugin_job(
    plugin_name: str,
    reason: str = "Quarantined after repeated probe failures",
    *,
    job_store: Optional[JobStore] = None,
) -> Optional[ToolJob]:
    """Mark an active plugin job ``quarantined`` (state update only; deletes nothing)."""
    store = job_store or JobStore()
    for job in store.list_jobs():
        if job.spec.get("name") == plugin_name and job.state in {
            "active",
            "installed_pending_restart",
        }:
            job.set_state("quarantined", error=reason)
            job.add_log(f"Quarantined by healing policy: {reason}")
            store.save(job)
            return job
    return None
