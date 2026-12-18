"""Persistent JSON job tracking for voice-requested tool builds."""

from __future__ import annotations

import datetime
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .. import config
from ..healing import redact_and_truncate

JOB_STATES: tuple[str, ...] = (
    "requested",
    "spec_confirmed",
    "triaged",
    "building",
    "testing",
    "fixing",
    "ready_for_review",
    "approved",
    "installed_pending_restart",
    "active",
    "rejected",
    "failed",
    "quarantined",
)

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def validate_job_id(job_id: str) -> str:
    clean = str(job_id or "").strip()
    if not _JOB_ID_RE.match(clean):
        raise ValueError(f"Invalid job_id '{job_id}'.")
    return clean


@dataclass
class ToolJob:
    """State and audit record for a built or pending plugin tool."""

    job_id: str
    spec: dict[str, Any]
    state: str = "requested"
    iterations: int = 0
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    logs: list[str] = field(default_factory=list)
    last_error: str = ""
    triage: dict[str, Any] = field(default_factory=dict)
    scan_findings: list[dict[str, Any]] = field(default_factory=list)
    plugin_dir: str = ""
    approved_hash: str = ""
    notified_states: list[str] = field(default_factory=list)
    clarifying_question: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "spec": self.spec,
            "state": self.state,
            "iterations": self.iterations,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "logs": list(self.logs),
            "last_error": self.last_error,
            "triage": dict(self.triage),
            "scan_findings": list(self.scan_findings),
            "plugin_dir": self.plugin_dir,
            "approved_hash": self.approved_hash,
            "notified_states": list(self.notified_states),
            "clarifying_question": self.clarifying_question,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolJob":
        return cls(
            job_id=validate_job_id(str(data["job_id"])),
            spec=dict(data.get("spec") or {}),
            state=str(data.get("state") or "requested"),
            iterations=int(data.get("iterations") or 0),
            created_at=str(data.get("created_at") or _utc_now()),
            updated_at=str(data.get("updated_at") or _utc_now()),
            logs=list(data.get("logs") or []),
            last_error=str(data.get("last_error") or ""),
            triage=dict(data.get("triage") or {}),
            scan_findings=list(data.get("scan_findings") or []),
            plugin_dir=str(data.get("plugin_dir") or ""),
            approved_hash=str(data.get("approved_hash") or ""),
            notified_states=list(data.get("notified_states") or []),
            clarifying_question=str(data.get("clarifying_question") or ""),
        )

    def add_log(self, entry: str) -> None:
        safe = redact_and_truncate(entry, limit=200)
        if safe:
            self.logs.append(f"[{_utc_now()}] {safe}")
            if len(self.logs) > 100:
                self.logs = self.logs[-100:]
        self.updated_at = _utc_now()

    def set_state(self, state: str, error: str = "") -> None:
        if state not in JOB_STATES:
            raise ValueError(f"Unsupported job state '{state}'.")
        self.state = state
        if error:
            self.last_error = redact_and_truncate(error, limit=200)
        self.updated_at = _utc_now()


class JobStore:
    """Atomic JSON persistence under ``data/tool_jobs/<job_id>.json``."""

    def __init__(self, jobs_dir: Optional[Path] = None) -> None:
        self.jobs_dir = Path(jobs_dir) if jobs_dir is not None else config.TOOL_JOBS_DIR

    def _path_for(self, job_id: str) -> Path:
        clean_id = validate_job_id(job_id)
        return self.jobs_dir / f"{clean_id}.json"

    def new_job(self, spec_dict: dict[str, Any], *, state: str = "requested") -> ToolJob:
        name = str(spec_dict.get("name") or "tool")
        short_id = uuid.uuid4().hex[:10]
        job_id = f"{name}_{short_id}"
        job = ToolJob(job_id=job_id, spec=dict(spec_dict), state=state)
        self.save(job)
        return job

    def save(self, job: ToolJob) -> Path:
        """Atomically persist *job* (write temp file + fsync + os.replace)."""
        if job.state not in JOB_STATES:
            raise ValueError(f"Invalid job state '{job.state}'.")
        job.updated_at = _utc_now()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        target = self._path_for(job.job_id)
        payload = json.dumps(job.to_dict(), indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{job.job_id}-", suffix=".tmp", dir=str(self.jobs_dir)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
        return target

    def load(self, job_id: str) -> ToolJob:
        target = self._path_for(job_id)
        if not target.exists():
            raise FileNotFoundError(f"Tool job '{job_id}' does not exist.")
        raw = json.loads(target.read_text(encoding="utf-8"))
        return ToolJob.from_dict(raw)

    def list_jobs(self) -> list[ToolJob]:
        if not self.jobs_dir.exists():
            return []
        jobs: list[ToolJob] = []
        for path in sorted(self.jobs_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                jobs.append(ToolJob.from_dict(raw))
            except Exception:
                continue
        return jobs
