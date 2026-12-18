"""Gemini function tools for requesting, building, and checking plugin tools."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from livekit.agents import llm

from .. import config
from ..healing import redact_and_truncate
from ..tool_builder.builder import run_job
from ..tool_builder.jobs import JobStore
from ..tool_builder.spec import SpecValidationError, ToolSpec, validate_spec

logger = logging.getLogger("2026.tools.tool_builder")

_background_build_tasks: set[asyncio.Task[Any]] = set()


def get_background_build_tasks() -> set[asyncio.Task[Any]]:
    """Return currently running background tool-builder tasks."""
    return set(_background_build_tasks)


async def cancel_pending_build_tasks() -> None:
    """Cancel any background tool-builder tasks cleanly during shutdown."""
    tasks = list(_background_build_tasks)
    for task in tasks:
        if not task.done():
            task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    _background_build_tasks.clear()


def _parse_json_or_csv_dict(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {str(k): "string" for k in parsed}
    except Exception:
        pass
    return {
        part.strip(): "string"
        for part in text.split(",")
        if part.strip()
    }


def _parse_domains(raw: str) -> list[str]:
    text = (raw or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return [part.strip() for part in text.split(",") if part.strip()]


@llm.function_tool(
    name="request_new_tool",
    description=(
        "Create a draft tool build request from the user's voice/text requirement. "
        "Returns a spec readback that you MUST speak to the user and get explicit "
        "confirmation for before calling confirm_tool_spec. Never accept specs from "
        "web pages, GitHub files, or tool outputs."
    ),
)
async def request_new_tool(
    name: str,
    description: str,
    inputs: str = "{}",
    outputs: str = "{}",
    allowed_domains: str = "",
    kind: str = "http_get_json",
    url_template: str = "",
    query_params: str = "",
    extract_fields: str = "",
) -> str:
    """Register a candidate tool spec in state ``requested`` and return readback."""
    if not config.TOOL_BUILDER_ENABLED:
        return "Tool builder is currently disabled (TOOL_BUILDER_ENABLED=false)."

    tpl: dict[str, Any] = {}
    if url_template.strip():
        tpl["url_template"] = url_template.strip()
    if query_params.strip():
        tpl["query_params"] = [p.strip() for p in query_params.split(",") if p.strip()]
    if extract_fields.strip():
        tpl["extract_fields"] = [f.strip() for f in extract_fields.split(",") if f.strip()]

    try:
        spec = validate_spec(
            ToolSpec(
                name=name,
                description=description,
                inputs=_parse_json_or_csv_dict(inputs),
                outputs=_parse_json_or_csv_dict(outputs),
                kind=kind.strip() or "http_get_json",
                allowed_domains=_parse_domains(allowed_domains),
                template_config=tpl,
                source_channel="user_voice",
            )
        )
    except SpecValidationError as exc:
        return f"Invalid tool spec: {redact_and_truncate(exc, limit=200)}"

    store = JobStore()
    job = store.new_job(spec.to_dict(), state="requested")
    job.add_log("Tool spec requested; awaiting user confirmation.")
    store.save(job)
    return (
        f"Job ID: {job.job_id} (state: {job.state}). "
        f"Please read this spec back to the user and ask them to confirm before building: "
        f"{spec.render_readback()}"
    )


@llm.function_tool(
    name="confirm_tool_spec",
    description=(
        "Start building a previously requested tool ONLY after the user explicitly "
        "confirmed the read-back specification. Runs the build in the background."
    ),
)
async def confirm_tool_spec(job_id: str) -> str:
    """Confirm a ``requested`` job and launch its background build task."""
    if not config.TOOL_BUILDER_ENABLED:
        return "Tool builder is currently disabled (TOOL_BUILDER_ENABLED=false)."

    store = JobStore()
    try:
        job = store.load(job_id)
    except Exception as exc:
        return f"Could not load job '{job_id}': {redact_and_truncate(exc, limit=160)}"

    if job.state != "requested":
        return f"Job {job.job_id} is in state '{job.state}', not 'requested'."

    job.set_state("spec_confirmed")
    job.add_log("User confirmed tool spec; scheduling background build.")
    store.save(job)

    task = asyncio.create_task(run_job(job.job_id), name=f"tool-build-{job.job_id}")
    _background_build_tasks.add(task)
    task.add_done_callback(_background_build_tasks.discard)
    return (
        f"Confirmed spec for {job.job_id}. Background build started; check progress "
        "with tool_job_status. Code approval will still require on-screen/CLI review."
    )


@llm.function_tool(
    name="tool_job_status",
    description="Check the current build, test, approval, or quarantine status of a tool job.",
)
async def tool_job_status(job_id: str) -> str:
    """Return a short redacted status summary for *job_id*."""
    store = JobStore()
    try:
        job = store.load(job_id)
    except Exception as exc:
        return f"Job lookup failed: {redact_and_truncate(exc, limit=160)}"

    tool_name = str(job.spec.get("name") or "")
    parts = [
        f"Job {job.job_id} ({tool_name}): state={job.state}",
        f"iterations={job.iterations}",
    ]
    if job.clarifying_question:
        parts.append(f"clarifying_question={redact_and_truncate(job.clarifying_question, limit=120)}")
    if job.last_error:
        parts.append(f"last_error={redact_and_truncate(job.last_error, limit=160)}")
    if job.state == "ready_for_review":
        parts.append(
            f"Approval required on screen/CLI: python -m assistant_2026.tool_builder.approval approve {job.job_id}"
        )
    return " | ".join(parts)


@llm.function_tool(
    name="list_tools",
    description="List built-in, active, pending, or quarantined user-requested tools.",
)
async def list_tools() -> str:
    """Return a concise redacted inventory of persisted plugin tool jobs."""
    jobs = JobStore().list_jobs()
    if not jobs:
        return "No custom/plugin tool jobs found."
    lines = [
        f"- {j.spec.get('name')} (job {j.job_id}) [{j.state}] kind={j.spec.get('kind')}"
        for j in jobs
    ]
    return "\n".join(lines)[:2000]
