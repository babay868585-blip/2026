"""Hermetic tests for 2026's persistent memory system."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from assistant_2026.memory import MemoryManager, TranscriptHook, permanent
from assistant_2026.prompt_budget import compose_instructions


class _FakeSession:
    def __init__(self) -> None:
        self._handlers: dict[str, list] = {}

    def on(self, event_name: str):
        def _decorator(fn):
            self._handlers.setdefault(event_name, []).append(fn)
            return fn

        return _decorator

    def emit(self, event_name: str, payload) -> None:
        for fn in self._handlers.get(event_name, []):
            fn(payload)


class MemoryLifecycleAndConsolidationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="2026-memory-")
        self.addCleanup(self._tmp.cleanup)
        self.db_path = str(Path(self._tmp.name) / "memory_2026.db")

    async def test_empty_session_removes_session_index_row(self) -> None:
        async with MemoryManager(self.db_path, "sess-empty") as mem:
            await mem.consolidate_session()
            cursor = await mem.db.execute(
                "SELECT COUNT(*) AS n FROM session_index WHERE session_id = ?",
                ("sess-empty",),
            )
            row = await cursor.fetchone()
        self.assertEqual(row["n"], 0)

    async def test_capture_dedup_and_local_consolidation_across_sessions(self) -> None:
        async with MemoryManager(self.db_path, "sess-1") as mem:
            await mem.capture_turn("user", "My name is Arjun and I love coffee.")
            await mem.capture_turn("user", "My name is Arjun and I love coffee.")
            await mem.capture_turn("2026", "Arre Arjun, coffee toh best hai yaar!")
            await mem.capture_turn("user", "I live in Delhi and I'm 24 years old.")
            self.assertEqual(len(mem._captured_turns), 3)

            with mock.patch.object(mem, "_call_consolidation_llm", return_value=None):
                await mem.consolidate_session()

            cursor = await mem.db.execute(
                "SELECT consolidated FROM episodic_memory WHERE session_id = ?",
                ("sess-1",),
            )
            rows = await cursor.fetchall()
            self.assertTrue(all(r["consolidated"] == 1 for r in rows))

        async with MemoryManager(self.db_path, "sess-2") as mem2:
            ctx = await mem2.retrieve_context()
            self.assertEqual(len(ctx["session_summaries"]), 1)
            self.assertEqual(len(ctx["recent_turns"]), 3)
            fact_texts = [f["text"] for f in ctx["facts"]]
            self.assertIn("User's name is Arjun", fact_texts)
            self.assertIn("User likes coffee", fact_texts)
            self.assertIn("User is from Delhi", fact_texts)
            self.assertIn("User is 24 years old", fact_texts)

            block = mem2.build_memory_block(ctx)
            self.assertIn("2026'S PERSISTENT MEMORY", block)
            self.assertIn("User's name is Arjun", block)
            self.assertIn("WHERE WE LEFT OFF", block)

    async def test_fuzzy_dedup_procedures_preferences_and_failures(self) -> None:
        llm_payload = {
            "summary": "Discussed morning routine and voice pacing.",
            "mood": "happy",
            "topics": ["routine", "pacing"],
            "facts": [
                {"text": "User's name is Arjun", "category": "person", "importance": 10},
                {"text": "User's name is arjun!", "category": "person", "importance": 6},
            ],
            "procedures": [
                {
                    "name": "morning check",
                    "trigger_phrase": "good morning",
                    "steps": "Check schedule, then greet in Hinglish",
                }
            ],
            "preferences": [
                {"rule": "Keep late-night replies extra short", "importance": 9}
            ],
        }

        async with MemoryManager(self.db_path, "sess-a") as mem:
            await mem.capture_turn("user", "Good morning! Keep late-night replies extra short.")
            await mem.record_failure(
                "Send reminder", "reminder_tool", "not configured", {"x": 1}
            )
            with mock.patch.object(mem, "_call_consolidation_llm", return_value=llm_payload):
                await mem.consolidate_session()

        async with MemoryManager(self.db_path, "sess-b") as mem2:
            ctx = await mem2.retrieve_context()
            self.assertEqual(len(ctx["facts"]), 1)
            self.assertEqual(ctx["facts"][0]["importance"], 10)
            self.assertEqual(len(ctx["procedures"]), 1)
            self.assertEqual(ctx["procedures"][0]["name"], "morning check")
            self.assertEqual(len(ctx["preferences"]), 1)
            self.assertEqual(len(ctx["failures"]), 1)

            block = mem2.build_memory_block(ctx)
            self.assertIn("THE USER'S RULES FOR HOW I SHOULD BEHAVE", block)
            self.assertIn("LEARNED WORKFLOWS", block)
            self.assertIn("PAST MISTAKES", block)


class TranscriptHookTests(unittest.IsolatedAsyncioTestCase):
    async def test_hook_captures_audio_and_text_events(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-hook-") as tmp:
            db_path = str(Path(tmp) / "memory_2026.db")
            async with MemoryManager(db_path, "sess-hook") as mem:
                session = _FakeSession()
                hook = TranscriptHook(session, mem)  # type: ignore[arg-type]
                hook.attach()

                # Non-final user transcription should be ignored
                session.emit(
                    "user_input_transcribed",
                    SimpleNamespace(is_final=False, transcript="partial"),
                )
                # Final user transcription should be captured
                session.emit(
                    "user_input_transcribed",
                    SimpleNamespace(is_final=True, transcript="Hello 2026"),
                )
                # Text-mode user item (same text) should deduplicate cleanly
                session.emit(
                    "conversation_item_added",
                    SimpleNamespace(
                        item=SimpleNamespace(role="user", text_content="Hello 2026")
                    ),
                )
                # Assistant reply item
                session.emit(
                    "conversation_item_added",
                    SimpleNamespace(
                        item=SimpleNamespace(
                            role="assistant",
                            content=[SimpleNamespace(text="Haan bol yaar!")],
                        )
                    ),
                )

                await mem.drain_pending()
                self.assertEqual(
                    mem._captured_turns,
                    [("user", "Hello 2026"), ("2026", "Haan bol yaar!")],
                )


class PermanentAndBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_permanent_empty_by_default_and_seeded_when_configured(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(permanent.PERMANENT_ROOT_ENV_VAR, None)
            self.assertEqual(permanent.permanent_facts(), ())
            self.assertEqual(permanent.render_block(), "")

        with tempfile.TemporaryDirectory(prefix="2026-perm-") as tmp:
            root = Path(tmp) / "notes"
            root.mkdir()
            (root / "todo.txt").write_text("hi\n", encoding="utf-8")
            with mock.patch.dict(
                os.environ, {permanent.PERMANENT_ROOT_ENV_VAR: str(root)}
            ):
                db_path = str(Path(tmp) / "m.db")
                async with MemoryManager(db_path, "sess-p1") as mem:
                    ctx = await mem.retrieve_context()
                    self.assertEqual(ctx["facts"], [])
                    block = mem.build_memory_block(ctx)
                    self.assertTrue(block.startswith(">> PERMANENT"))
                    self.assertIn("todo.txt", block)

    def test_prompt_budget_trims_memory_only(self) -> None:
        policy = "CORE POLICY RULES"
        long_mem = "line\n" * 200
        composed = compose_instructions(
            policy, long_mem, max_instructions=200, max_memory_chars=150
        )
        self.assertLessEqual(len(composed), 200)
        self.assertTrue(composed.endswith(policy))

        with self.assertRaises(RuntimeError):
            compose_instructions(
                "X" * 100, "", max_instructions=50, max_memory_chars=20
            )


if __name__ == "__main__":
    unittest.main()
