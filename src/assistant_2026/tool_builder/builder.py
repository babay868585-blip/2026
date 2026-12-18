"""Bounded generate -> scan -> sandbox test -> verify orchestrator."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

from .. import config
from ..healing import redact_and_truncate
from .codegen import CodeModelClient, CodeModelNotConfiguredError, NvidiaCodeModelClient
from .jobs import JobStore, ToolJob
from .notify import ToolNotifier
from .registry import write_plugin_bundle
from .sandbox import run_plugin_probe, run_sandbox_smoke, run_sandbox_tests
from .scanner import scan_source
from .spec import ToolSpec, validate_spec
from .templates import build_template_plugin_files
from .triage import triage_spec

logger = logging.getLogger("2026.tool_builder.builder")


async def run_job(
    job_id: str,
    *,
    job_store: Optional[JobStore] = None,
    plugins_dir: Optional[Path] = None,
    code_client: Optional[CodeModelClient] = None,
    triage_client: Any = None,
    notifier: Optional[ToolNotifier] = None,
    enabled: Optional[bool] = None,
    allow_custom_code: Optional[bool] = None,
    max_iterations: Optional[int] = None,
    budget_s: Optional[float] = None,
    sandbox_timeout_s: Optional[float] = None,
    max_model_calls: Optional[int] = None,
) -> ToolJob:
    """Execute triage, build, static scan, sandbox tests, and recovery probe checks."""
    store = job_store or JobStore()
    job = store.load(job_id)
    noti = notifier or ToolNotifier(job_store=store)

    is_enabled = config.TOOL_BUILDER_ENABLED if enabled is None else enabled
    if not is_enabled:
        job.set_state("rejected", error="Tool builder is disabled (TOOL_BUILDER_ENABLED=false).")
        job.add_log("Tool builder disabled; job rejected.")
        store.save(job)
        await noti.notify(job)
        return job

    iter_limit = max(1, int(max_iterations or config.TOOL_BUILDER_MAX_ITERATIONS))
    time_limit = max(1.0, float(budget_s or config.TOOL_BUILDER_BUDGET_SECONDS))
    call_limit = max(1, int(max_model_calls or (iter_limit + 2)))
    custom_allowed = (
        config.TOOL_BUILDER_ALLOW_CUSTOM_CODE
        if allow_custom_code is None
        else allow_custom_code
    )
    deadline = time.monotonic() + time_limit

    try:
        spec = validate_spec(ToolSpec.from_dict(job.spec))
    except Exception as exc:
        msg = redact_and_truncate(exc, limit=200)
        job.set_state("rejected", error=msg)
        job.add_log(f"Spec validation failed: {msg}")
        store.save(job)
        await noti.notify(job)
        return job

    # 1. Triage with NVIDIA decision model
    triage_res = await triage_spec(
        spec,
        client=triage_client,
        allow_custom_code=custom_allowed,
    )
    job.triage = triage_res.to_dict()

    if triage_res.needs_clarification:
        job.clarifying_question = redact_and_truncate(triage_res.clarifying_question, limit=200)
        job.set_state("requested")
        job.add_log(f"Needs clarification: {job.clarifying_question}")
        store.save(job)
        await noti.notify(job, job.clarifying_question)
        return job

    if triage_res.decision == "reject":
        job.set_state("rejected", error=triage_res.rejected_reason)
        job.add_log(f"Rejected in triage: {triage_res.rejected_reason}")
        store.save(job)
        await noti.notify(job)
        return job

    use_custom = (triage_res.decision == "needs_custom_code" or spec.kind == "custom_python")
    if use_custom and not custom_allowed:
        job.set_state(
            "rejected",
            error="Custom Python generation is disabled (TOOL_BUILDER_ALLOW_CUSTOM_CODE=false).",
        )
        job.add_log("Custom Python requested while TOOL_BUILDER_ALLOW_CUSTOM_CODE=false.")
        store.save(job)
        await noti.notify(job)
        return job

    job.set_state("triaged")
    store.save(job)

    target_plugins_dir = Path(plugins_dir) if plugins_dir is not None else config.PLUGINS_DIR

    # Path A: declarative http_get_json template (no LLM code execution)
    if not use_custom:
        job.set_state("building")
        job.iterations = 1
        files = build_template_plugin_files(spec)
        job.set_state("testing")
        store.save(job)

        test_res = await run_sandbox_tests(
            files, timeout_s=sandbox_timeout_s, include_src_path=True
        )
        if not test_res.ok:
            job.set_state("failed", error=test_res.error or "Path A sandbox tests failed")
            job.add_log(f"Path A tests failed: {job.last_error}")
            store.save(job)
            await noti.notify(job)
            return job

        smoke_res = await run_sandbox_smoke(
            files, timeout_s=sandbox_timeout_s, include_src_path=True
        )
        if not smoke_res.ok:
            job.set_state("failed", error=smoke_res.error or "Path A smoke test failed")
            job.add_log(f"Path A smoke failed: {job.last_error}")
            store.save(job)
            await noti.notify(job)
            return job

        p1 = await run_plugin_probe(files, timeout_s=sandbox_timeout_s, include_src_path=True)
        p2 = await run_plugin_probe(files, timeout_s=sandbox_timeout_s, include_src_path=True) if p1 else False
        if not (p1 and p2):
            job.set_state("failed", error="Plugin probe did not pass twice consecutively.")
            store.save(job)
            await noti.notify(job)
            return job

        pdir = write_plugin_bundle(spec.name, files, plugins_dir=target_plugins_dir)
        job.plugin_dir = str(pdir)
        job.scan_findings = []
        job.set_state("ready_for_review")
        job.add_log(f"Path A plugin verified and staged at {pdir.name}/")
        store.save(job)
        await noti.notify(job)
        return job

    # Path B: bounded generate -> AST scan -> sandbox test -> smoke -> probe loop
    codegen = code_client or NvidiaCodeModelClient()
    feedback = ""
    model_calls = 0

    for iteration in range(1, iter_limit + 1):
        if time.monotonic() >= deadline:
            job.set_state("failed", error=f"Build timed out after {time_limit:.0f}s budget.")
            job.add_log("Budget exceeded during Path B build.")
            store.save(job)
            await noti.notify(job)
            return job

        if model_calls >= call_limit:
            job.set_state("failed", error="Exceeded code model call budget.")
            store.save(job)
            await noti.notify(job)
            return job

        job.iterations = iteration
        job.set_state("building" if iteration == 1 else "fixing")
        store.save(job)

        try:
            model_calls += 1
            generated = await codegen.generate(spec, feedback=feedback)
        except CodeModelNotConfiguredError as exc:
            msg = redact_and_truncate(exc, limit=200)
            job.set_state("failed", error=msg)
            job.add_log(f"Code model unconfigured: {msg}")
            store.save(job)
            await noti.notify(job)
            return job
        except Exception as exc:
            feedback = redact_and_truncate(f"Code generation error: {exc}", limit=200)
            job.last_error = feedback
            job.add_log(f"Iter {iteration} codegen error: {feedback}")
            store.save(job)
            continue

        scan_tool = scan_source(generated.tool_source, allowed_domains=spec.allowed_domains)
        scan_tests = scan_source(generated.test_source, allowed_domains=spec.allowed_domains)
        all_findings = scan_tool.findings + scan_tests.findings
        job.scan_findings = [f.to_dict() for f in all_findings]
        if all_findings:
            summary = "; ".join(f"{f.rule}: {f.message}" for f in all_findings[:3])
            feedback = redact_and_truncate(f"AST security scan rejected code: {summary}", limit=200)
            job.last_error = feedback
            job.add_log(f"Iter {iteration} scan rejected: {feedback}")
            store.save(job)
            continue

        files = {
            "spec.json": json.dumps(spec.to_dict(), indent=2, ensure_ascii=False) + "\n",
            "tool.py": generated.tool_source,
            "tests/test_tool.py": generated.test_source,
        }
        job.set_state("testing")
        store.save(job)

        test_res = await run_sandbox_tests(files, timeout_s=sandbox_timeout_s)
        if not test_res.ok:
            feedback = redact_and_truncate(f"Sandbox tests failed: {test_res.error}", limit=200)
            job.last_error = feedback
            job.add_log(f"Iter {iteration} tests failed: {feedback}")
            store.save(job)
            continue

        smoke_res = await run_sandbox_smoke(files, timeout_s=sandbox_timeout_s)
        if not smoke_res.ok:
            feedback = redact_and_truncate(f"Sandbox smoke failed: {smoke_res.error}", limit=200)
            job.last_error = feedback
            job.add_log(f"Iter {iteration} smoke failed: {feedback}")
            store.save(job)
            continue

        p1 = await run_plugin_probe(files, timeout_s=sandbox_timeout_s)
        p2 = await run_plugin_probe(files, timeout_s=sandbox_timeout_s) if p1 else False
        if not (p1 and p2):
            feedback = "Plugin health probe did not pass two consecutive checks."
            job.last_error = feedback
            job.add_log(f"Iter {iteration} probe failed.")
            store.save(job)
            continue

        # All gates passed! Persist strictly into plugins/<name>/ and await human approval.
        pdir = write_plugin_bundle(spec.name, files, plugins_dir=target_plugins_dir)
        job.plugin_dir = str(pdir)
        job.scan_findings = []
        job.last_error = ""
        job.set_state("ready_for_review")
        job.add_log(f"Path B plugin passed scan/tests/smoke/probes in {iteration} iteration(s).")
        store.save(job)
        await noti.notify(job)
        return job

    job.set_state(
        "failed",
        error=redact_and_truncate(
            f"Exceeded max iterations ({iter_limit}): {job.last_error}", limit=200
        ),
    )
    job.add_log(f"Exhausted {iter_limit} build iterations.")
    store.save(job)
    await noti.notify(job)
    return job
