"""Explicit on-screen/CLI approval channel for candidate plugins.

Voice confirmations alone NEVER approve executable plugins. A human must review
the generated code & static scan findings and explicitly approve via CLI or
this module's authenticated local channel.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .. import config
from .jobs import JobStore, ToolJob
from .registry import compute_plugin_hash, prepare_local_tool_branch, read_plugin_files


class ApprovalError(RuntimeError):
    """Raised when a tool job cannot be approved or fails pre-approval checks."""


def render_review_bundle(
    job_id: str,
    *,
    job_store: Optional[JobStore] = None,
    plugins_dir: Optional[Path] = None,
) -> str:
    """Return a human-readable code + scan report summary for on-screen review."""
    store = job_store or JobStore()
    job = store.load(job_id)
    pdir = (
        Path(job.plugin_dir)
        if job.plugin_dir
        else (Path(plugins_dir or config.PLUGINS_DIR) / str(job.spec.get("name")))
    )
    files = read_plugin_files(pdir)
    lines = [
        f"Job: {job.job_id} | State: {job.state} | Kind: {job.spec.get('kind')}",
        f"Scan findings: {len(job.scan_findings)}",
    ]
    for rel, text in files.items():
        lines.append(f"--- {rel} ---\n{text}")
    return "\n".join(lines)


def approve_job(
    job_id: str,
    *,
    channel: str = "cli",
    job_store: Optional[JobStore] = None,
    plugins_dir: Optional[Path] = None,
    create_branch: bool = False,
) -> ToolJob:
    """Approve a ``ready_for_review`` job from an explicit non-voice channel."""
    clean_channel = (channel or "").strip().lower()
    if clean_channel not in {"cli", "screen", "local_file"}:
        raise ApprovalError(
            f"Refusing approval from channel '{channel}': human on-screen/CLI approval is required."
        )

    store = job_store or JobStore()
    job = store.load(job_id)
    if job.state != "ready_for_review":
        raise ApprovalError(
            f"Job '{job.job_id}' is in state '{job.state}', expected 'ready_for_review'."
        )
    if job.scan_findings:
        raise ApprovalError(
            f"Job '{job.job_id}' has unresolved scan findings and cannot be approved."
        )

    tool_name = str(job.spec.get("name") or "")
    base_dir = Path(plugins_dir) if plugins_dir is not None else config.PLUGINS_DIR
    pdir = (Path(job.plugin_dir) if job.plugin_dir else (base_dir / tool_name)).resolve()
    if not pdir.is_relative_to(base_dir.resolve()):
        raise ApprovalError("Plugin directory lies outside configured plugins root.")

    digest = compute_plugin_hash(pdir)
    job.approved_hash = digest
    job.set_state("installed_pending_restart")
    job.add_log(f"Approved via {clean_channel}; sha256={digest[:12]}")
    if create_branch and tool_name:
        if prepare_local_tool_branch(tool_name):
            job.add_log(f"Created local git branch tool/{tool_name}")
    store.save(job)
    return job


def reject_job(
    job_id: str,
    reason: str = "Rejected by reviewer",
    *,
    job_store: Optional[JobStore] = None,
) -> ToolJob:
    store = job_store or JobStore()
    job = store.load(job_id)
    job.set_state("rejected", error=reason)
    job.add_log(f"Rejected: {reason}")
    store.save(job)
    return job


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Review and approve built 2026 plugins.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_show = sub.add_parser("show", help="Show generated code and scan report.")
    p_show.add_argument("job_id")

    p_app = sub.add_parser("approve", help="Approve ready_for_review plugin.")
    p_app.add_argument("job_id")
    p_app.add_argument("--branch", action="store_true", help="Switch to local tool/<name> branch.")

    p_rej = sub.add_parser("reject", help="Reject plugin job.")
    p_rej.add_argument("job_id")
    p_rej.add_argument("--reason", default="Rejected by user")

    args = parser.parse_args(argv)
    if args.cmd == "show":
        print(render_review_bundle(args.job_id))
        return 0
    if args.cmd == "approve":
        job = approve_job(args.job_id, channel="cli", create_branch=args.branch)
        print(f"Approved {job.job_id} -> {job.state} (restart app to load).")
        return 0
    if args.cmd == "reject":
        job = reject_job(args.job_id, reason=args.reason)
        print(f"Rejected {job.job_id} -> {job.state}.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
