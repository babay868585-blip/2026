"""Offline tests for separate rotating file logging and the `files(action='logs')` viewer."""

from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path

from assistant_2026.fs import RepoFS
from assistant_2026.logging_setup import (
    LOG_FILES,
    close_logging,
    configure_logging,
    log_command_output,
)
from assistant_2026.tools.files import FilesToolExecutor


class RotatingLoggingTests(unittest.IsolatedAsyncioTestCase):
    def tearDown(self) -> None:
        close_logging()

    async def test_four_separate_logs_route_events_without_secrets(self) -> None:
        secret_tok = "ghp_TopSecretLogMaskTest123456"
        secret_api = "AIzaSySecretGeminiKey987654"

        with tempfile.TemporaryDirectory(prefix="2026-logs-") as tmp:
            root = Path(tmp)
            log_dir = root / "data" / "logs"
            paths = configure_logging(log_dir, max_bytes=50_000, backup_count=2, enabled=True)
            self.assertEqual(set(paths.keys()), set(LOG_FILES))

            # Repeated configure_logging must not duplicate handlers
            configure_logging(log_dir, max_bytes=50_000, backup_count=2, enabled=True)
            root_logger = logging.getLogger("2026")
            self.assertEqual(len(root_logger.handlers), 4)

            logging.getLogger("2026").info("Session started cleanly")
            logging.getLogger("2026.healing").info("Watchdog probe ok")
            log_command_output(
                "py_compile",
                "python -m py_compile tool.py",
                ok=True,
                exit_code=0,
                duration_ms=12.3,
                output="Compiled cleanly",
            )
            logging.getLogger("2026.tools.github").warning(
                "GitHub auth error Bearer %s GITHUB_TOKEN=%s",
                secret_tok,
                secret_api,
            )

            close_logging()

            session_txt = (log_dir / "session.log").read_text(encoding="utf-8")
            healing_txt = (log_dir / "healing.log").read_text(encoding="utf-8")
            outputs_txt = (log_dir / "outputs.log").read_text(encoding="utf-8")
            errors_txt = (log_dir / "errors.log").read_text(encoding="utf-8")

            self.assertIn("Session started cleanly", session_txt)
            self.assertNotIn("Session started cleanly", errors_txt)
            self.assertNotIn("Session started cleanly", healing_txt)

            self.assertIn("Watchdog probe ok", healing_txt)
            self.assertNotIn("Watchdog probe ok", errors_txt)

            self.assertIn("[py_compile]", outputs_txt)
            self.assertIn("rc=0", outputs_txt)

            self.assertIn("GitHub auth error", errors_txt)
            self.assertIn("GitHub auth error", outputs_txt)
            for content in (errors_txt, outputs_txt):
                self.assertNotIn(secret_tok, content)
                self.assertNotIn(secret_api, content)
                self.assertIn("[REDACTED]", content)

    async def test_log_rotation_and_files_logs_action(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-log-rot-") as tmp:
            root = Path(tmp)
            log_dir = root / "data" / "logs"
            configure_logging(log_dir, max_bytes=1200, backup_count=2, enabled=True)

            out_logger = logging.getLogger("2026.outputs")
            for idx in range(40):
                out_logger.info("Command batch execution #%d payload=%s", idx, "X" * 60)

            rotated = log_dir / "outputs.log.1"
            self.assertTrue(rotated.exists())

            executor = FilesToolExecutor(fs=RepoFS(root), log_dir=log_dir)
            overview = await executor.execute(action="logs", path=".")
            self.assertIn("errors.log", overview)
            self.assertIn("outputs.log", overview)
            self.assertNotIn("```", overview)

            tail = await executor.execute(action="logs", path="outputs.log", limit=5)
            self.assertIn("Last 5 lines of outputs.log", tail)
            self.assertIn("Command batch execution #39", tail)

            bad = await executor.execute(action="logs", path="../.env.local")
            self.assertIn("Unknown log file", bad)

            close_logging()


if __name__ == "__main__":
    unittest.main()
