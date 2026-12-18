"""Voice-requested plugin tool builder package (off by default)."""

from __future__ import annotations

from .approval import ApprovalError, approve_job, reject_job, render_review_bundle
from .builder import run_job
from .codegen import (
    CodeModelClient,
    CodeModelError,
    CodeModelNotConfiguredError,
    FakeCodeModelClient,
    GeneratedTool,
    NvidiaCodeModelClient,
)
from .jobs import JOB_STATES, JobStore, ToolJob
from .loader import LoadedPlugin, load_approved_plugins, quarantine_plugin_job
from .notify import ToolNotifier
from .registry import UnsafePathError, compute_plugin_hash, safe_write, write_plugin_bundle
from .sandbox import (
    SandboxResult,
    run_in_sandbox,
    run_plugin_call_in_sandbox,
    run_plugin_probe,
    run_sandbox_smoke,
    run_sandbox_tests,
)
from .scanner import ScanFinding, ScanResult, scan_source
from .spec import SpecValidationError, ToolSpec, validate_spec
from .templates import build_target_url, build_template_plugin_files, execute_http_get_json
from .triage import TriageResult, triage_spec

__all__ = [
    "ApprovalError",
    "CodeModelClient",
    "CodeModelError",
    "CodeModelNotConfiguredError",
    "FakeCodeModelClient",
    "GeneratedTool",
    "JOB_STATES",
    "JobStore",
    "LoadedPlugin",
    "NvidiaCodeModelClient",
    "SandboxResult",
    "ScanFinding",
    "ScanResult",
    "SpecValidationError",
    "ToolJob",
    "ToolNotifier",
    "ToolSpec",
    "TriageResult",
    "UnsafePathError",
    "approve_job",
    "build_target_url",
    "build_template_plugin_files",
    "compute_plugin_hash",
    "execute_http_get_json",
    "load_approved_plugins",
    "quarantine_plugin_job",
    "reject_job",
    "render_review_bundle",
    "run_in_sandbox",
    "run_job",
    "run_plugin_call_in_sandbox",
    "run_plugin_probe",
    "run_sandbox_smoke",
    "run_sandbox_tests",
    "safe_write",
    "scan_source",
    "triage_spec",
    "validate_spec",
    "write_plugin_bundle",
]
