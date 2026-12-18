"""Deduplicated build status notifications (live voice or startup JSONL queue)."""

from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
from typing import Any, Optional

from .. import config
from ..healing import Incident, get_active_runtime, redact_and_truncate
from .jobs import ToolJob, JobStore

logger = logging.getLogger("2026.tool_builder.notify")

_SPEAKABLE_STATES = frozenset(
    {"ready_for_review", "failed", "rejected", "active", "quarantined"}
)


class ToolNotifier:
    """Emit at most one notification per ``(job_id, state)`` transition."""

    def __init__(
        self,
        *,
        notifications_path: Optional[Path] = None,
        job_store: Optional[JobStore] = None,
    ) -> None:
        self.notifications_path = (
            Path(notifications_path)
            if notifications_path is not None
            else config.TOOL_NOTIFICATIONS_PATH
        )
        self.job_store = job_store

    async def notify(
        self,
        job: ToolJob,
        message: Optional[str] = None,
        *,
        runtime: Any = None,
    ) -> bool:
        """Send/queue notification once per ``(job.job_id, job.state)``.

        Returns True if a new notification was emitted, False if deduplicated.
        """
        event_state = job.state
        if event_state in job.notified_states:
            return False

        tool_name = str(job.spec.get("name") or job.job_id)
        default_text = {
            "ready_for_review": (
                f"Tool '{tool_name}' (job {job.job_id}) is tested and ready for your "
                "on-screen review and approval."
            ),
            "failed": f"Tool build '{tool_name}' failed: {job.last_error or 'build error'}.",
            "rejected": f"Tool request '{tool_name}' was rejected by safety triage.",
            "active": f"Plugin tool '{tool_name}' is verified and active.",
            "quarantined": (
                f"Plugin tool '{tool_name}' failed checks and was quarantined safely."
            ),
        }.get(event_state, f"Tool '{tool_name}' moved to state '{event_state}'.")

        safe_text = redact_and_truncate(message or default_text, limit=200)
        job.notified_states.append(event_state)
        if self.job_store is not None:
            self.job_store.save(job)

        rt = runtime or get_active_runtime()
        has_live_session = bool(
            rt is not None
            and rt.session is not None
            and not rt.integration_down.get("gemini", False)
        )

        if has_live_session and event_state in _SPEAKABLE_STATES:
            inc = Incident(
                integration=f"tool_builder:{job.job_id}",
                error_type=event_state,
                message=safe_text,
                classification="transient",
            )
            try:
                await rt.session.generate_reply(
                    instructions=(
                        f"Tell the user briefly in one short sentence: {safe_text}"
                    )
                )
                return True
            except Exception as exc:
                logger.warning(
                    "Voice tool notification fallback to queue: %s",
                    redact_and_truncate(exc, limit=160),
                )
                if rt is not None:
                    await rt.report("notice", inc, safe_text)

        self._append_jsonl(
            {
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "job_id": job.job_id,
                "tool": tool_name,
                "state": event_state,
                "message": safe_text,
            }
        )
        return True

    def _append_jsonl(self, entry: dict[str, Any]) -> None:
        self.notifications_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.notifications_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def pop_pending_notifications(self) -> list[dict[str, Any]]:
        """Read and clear queued offline tool notifications for next-session startup."""
        if not self.notifications_path.exists():
            return []
        lines = self.notifications_path.read_text(encoding="utf-8").splitlines()
        self.notifications_path.unlink(missing_ok=True)
        items: list[dict[str, Any]] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    items.append(obj)
            except Exception:
                continue
        return items
