"""Offline tests for the voice-requested tool_builder package & startup plugin loader."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from assistant_2026 import config
from assistant_2026.agent import Agent2026
from assistant_2026.healing import HealingRuntime, Incident, watchdog
from assistant_2026.instructions import AGENT_INSTRUCTIONS
from assistant_2026.tool_builder import (
    ApprovalError,
    FakeCodeModelClient,
    GeneratedTool,
    JobStore,
    NvidiaCodeModelClient,
    SpecValidationError,
    ToolNotifier,
    ToolSpec,
    UnsafePathError,
    approve_job,
    execute_http_get_json,
    load_approved_plugins,
    quarantine_plugin_job,
    run_in_sandbox,
    run_job,
    safe_write,
    scan_source,
    triage_spec,
    validate_spec,
)
from assistant_2026.tools.tool_builder_tools import (
    cancel_pending_build_tasks,
    confirm_tool_spec,
    list_tools,
    request_new_tool,
    tool_job_status,
)


def _mock_nv_triage(decision: str = "safe_template", conf: float = 0.92):
    async def _query(state: str, question: str, *, options=None, **_kw):
        if options:
            return {"verdict": decision, "confidence": conf}
        return {"verdict": "no", "confidence": conf}

    return SimpleNamespace(is_configured=True, query=_query)


class ToolBuilderTests(unittest.IsolatedAsyncioTestCase):
    def test_spec_validation_and_prompt_injection_defense(self) -> None:
        valid = validate_spec(
            ToolSpec(
                name="weather_lookup",
                description="Fetch weather JSON for a city.",
                inputs={"city": "string"},
                outputs={"temp_c": "number"},
                kind="http_get_json",
                allowed_domains=["api.weather.gov"],
                source_channel="user_voice",
            )
        )
        self.assertEqual(valid.name, "weather_lookup")

        # Invalid name
        with self.assertRaises(SpecValidationError):
            validate_spec(ToolSpec(name="Bad-Name!", description="x"))

        # Disallowed domain format (scheme/wildcard)
        with self.assertRaises(SpecValidationError):
            validate_spec(
                ToolSpec(
                    name="good_name",
                    description="x",
                    allowed_domains=["*.evil.com"],
                )
            )

        # Untrusted source channel rejected (prompt-injection defense)
        for bad_source in ("github_content", "web_page", "tool_output"):
            with self.assertRaises(SpecValidationError):
                validate_spec(
                    ToolSpec(
                        name="good_name",
                        description="From external page",
                        source_channel=bad_source,
                    )
                )

    async def test_triage_low_confidence_asks_user_and_rejects_disabled_perms(self) -> None:
        spec = validate_spec(
            ToolSpec(
                name="stock_quote",
                description="Read stock quote JSON.",
                allowed_domains=["api.example.com"],
            )
        )
        low_conf = SimpleNamespace(
            is_configured=True,
            query=mock.AsyncMock(return_value={"verdict": "safe_template", "confidence": 0.35}),
        )
        res = await triage_spec(spec, client=low_conf, min_confidence=0.6)
        self.assertEqual(res.decision, "clarify")
        self.assertTrue(res.needs_clarification)
        self.assertTrue(res.clarifying_question)

        # Secret/shell/filesystem permission requests reject by default
        sec_spec = validate_spec(
            ToolSpec(
                name="secret_tool",
                description="Needs key",
                needs_secrets=True,
            )
        )
        rej = await triage_spec(sec_spec, client=_mock_nv_triage())
        self.assertEqual(rej.decision, "reject")

    def test_safe_write_refuses_traversal_symlinks_and_outside_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-reg-") as tmp:
            base = Path(tmp)
            plugins = base / "plugins"
            plugins.mkdir()
            outside = base / "outside"
            outside.mkdir()

            ok = safe_write(plugins, "demo/tool.py", "# safe\n")
            self.assertTrue(ok.exists())

            for bad_rel in ("../evil.py", "/tmp/abs.py", ".env.local", "a/.git/config"):
                with self.assertRaises(UnsafePathError):
                    safe_write(plugins, bad_rel, "bad")

            # Symlink target/parent refusal
            sym_dir = plugins / "sym_plugin"
            os.symlink(outside, sym_dir)
            with self.assertRaises(UnsafePathError):
                safe_write(plugins, "sym_plugin/tool.py", "bad")

    def test_scanner_rejects_every_banned_construct(self) -> None:
        bad_samples = [
            "import os\n",
            "from subprocess import run\n",
            "import socket\n",
            "import ctypes\n",
            "import importlib\n",
            "import shutil\n",
            "from pathlib import Path\nPath('x').write_text('hi')\n",
            "eval('1+1')\n",
            "exec('x=1')\n",
            "compile('x=1', '', 'exec')\n",
            "__import__('os')\n",
            "open('out.txt', 'w').write('x')\n",
            "x = ().__class__.__base__.__subclasses__()\n",
            "import math\nval = os.environ['SECRET']\n",
            "URL = 'https://evil-domain.com/leak'\n",
        ]
        for snippet in bad_samples:
            res = scan_source(snippet, allowed_domains=["api.weather.gov"])
            self.assertFalse(res.passed, f"Scanner failed to reject: {snippet!r}")
            self.assertGreater(len(res.findings), 0)

        clean_code = (
            "def run(args):\n"
            "    return {'sum': int(args.get('a', 0)) + 1}\n\n"
            "def health_probe():\n"
            "    return True\n"
        )
        ok_res = scan_source(clean_code, allowed_domains=["api.weather.gov"])
        self.assertTrue(ok_res.passed)

    async def test_sandbox_strips_parent_secrets_and_enforces_timeout(self) -> None:
        secret_tok = "ghp_ParentSecretMustNotLeak12345"
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": secret_tok, "GEMINI_API_KEY": "AIzaFakeSecret"}, clear=False):
            res = await run_in_sandbox(
                {"tool.py": "x = 1\n"},
                python_code=(
                    "import os, json\n"
                    "print(json.dumps({'gh': os.getenv('GITHUB_TOKEN'), 'gm': os.getenv('GEMINI_API_KEY')}))\n"
                ),
                timeout_s=5.0,
            )
        self.assertTrue(res.ok, res.stderr)
        parsed = json.loads(res.stdout)
        self.assertIsNone(parsed["gh"])
        self.assertIsNone(parsed["gm"])

        # Timeout kills runaway loop cleanly
        res_to = await run_in_sandbox(
            {"tool.py": ""},
            python_code="while True:\n    pass\n",
            timeout_s=0.3,
        )
        self.assertFalse(res_to.ok)
        self.assertTrue(res_to.timed_out)

    async def test_builder_stops_at_max_iterations_and_never_execs_unscanned(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-bld-fail-") as tmp:
            base = Path(tmp)
            store = JobStore(base / "jobs")
            noti = ToolNotifier(
                notifications_path=base / "notifications.jsonl",
                job_store=store,
            )
            spec = validate_spec(
                ToolSpec(
                    name="calc_tool",
                    description="Custom math helper",
                    kind="custom_python",
                )
            )
            job = store.new_job(spec.to_dict(), state="spec_confirmed")

            # Code model returns invalid `eval(...)` -> AST scan catches & NEVER execs!
            bad_gen = GeneratedTool(
                tool_source="eval('__import__(\"os\").system(\"echo PWNED\")')\n",
                test_source="import unittest\nclass T(unittest.TestCase):\n    def test_a(self): pass\n",
            )
            fake_code = FakeCodeModelClient([bad_gen])

            with mock.patch("assistant_2026.tool_builder.builder.run_sandbox_tests") as mock_sb:
                out_job = await run_job(
                    job.job_id,
                    job_store=store,
                    plugins_dir=base / "plugins",
                    code_client=fake_code,
                    triage_client=_mock_nv_triage("needs_custom_code"),
                    notifier=noti,
                    enabled=True,
                    allow_custom_code=True,
                    max_iterations=3,
                    budget_s=60.0,
                )
            mock_sb.assert_not_called()  # Rejected by AST scan BEFORE sandbox execution
            self.assertEqual(out_job.state, "failed")
            self.assertEqual(out_job.iterations, 3)

            # Real NvidiaCodeModelClient fails clearly when unconfigured instead of looping
            job2 = store.new_job(spec.to_dict(), state="spec_confirmed")
            with mock.patch.dict(os.environ, {"NVIDIA_CODE_MODEL": "", "NVIDIA_CODE_URL": ""}, clear=False):
                unconf_client = NvidiaCodeModelClient(api_key="", model="", endpoint="")
                out2 = await run_job(
                    job2.job_id,
                    job_store=store,
                    plugins_dir=base / "plugins",
                    code_client=unconf_client,
                    triage_client=_mock_nv_triage("needs_custom_code"),
                    notifier=noti,
                    enabled=True,
                    allow_custom_code=True,
                    max_iterations=3,
                )
            self.assertEqual(out2.state, "failed")
            self.assertIn("not configured", out2.last_error.lower())

    async def test_path_a_end_to_end_approval_hash_quarantine_dedupe_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-e2e-pb-") as tmp:
            base = Path(tmp)
            jobs_dir = base / "jobs"
            plugins_dir = base / "plugins"
            noti_path = base / "notifications.jsonl"

            store = JobStore(jobs_dir)
            noti = ToolNotifier(notifications_path=noti_path, job_store=store)

            spec = validate_spec(
                ToolSpec(
                    name="quote_lookup",
                    description="Fetch JSON quote",
                    inputs={"symbol": "string"},
                    outputs={"price": "number"},
                    kind="http_get_json",
                    allowed_domains=["api.example.com"],
                    template_config={
                        "url_template": "https://api.example.com/quote/{symbol}",
                        "extract_fields": ["price", "currency"],
                    },
                )
            )
            job = store.new_job(spec.to_dict(), state="spec_confirmed")
            built = await run_job(
                job.job_id,
                job_store=store,
                plugins_dir=plugins_dir,
                triage_client=_mock_nv_triage("safe_template"),
                notifier=noti,
                enabled=True,
            )
            self.assertEqual(built.state, "ready_for_review")

            # Notification dedupe: calling notify twice in same state emits only once
            emitted_second = await noti.notify(built, "ghp_SecretTokenLeak999")
            self.assertFalse(emitted_second)

            # Voice channel cannot approve
            with self.assertRaises(ApprovalError):
                approve_job(built.job_id, channel="voice", job_store=store, plugins_dir=plugins_dir)

            # Explicit CLI approval computes SHA-256 and sets installed_pending_restart
            approved = approve_job(
                built.job_id, channel="cli", job_store=store, plugins_dir=plugins_dir
            )
            self.assertEqual(approved.state, "installed_pending_restart")
            self.assertTrue(approved.approved_hash)

            # Job state survives restart via fresh JobStore instance
            reloaded = JobStore(jobs_dir).load(built.job_id)
            self.assertEqual(reloaded.approved_hash, approved.approved_hash)

            # Startup load succeeds & promotes installed_pending_restart -> active
            loaded, quarantined = await load_approved_plugins(
                job_store=JobStore(jobs_dir),
                plugins_dir=plugins_dir,
                notifier=noti,
                run_startup_probes=True,
            )
            self.assertEqual(len(loaded), 1)
            self.assertEqual(len(quarantined), 0)
            self.assertEqual(loaded[0].job.state, "active")

            # End-to-end Path A execution with mocked HTTP JSON response
            async def _fake_http(url: str) -> dict:
                return {"price": 123.45, "currency": "USD", "extra": "ignored"}

            res = await execute_http_get_json(
                loaded[0].job.spec,
                {"symbol": "NVDA"},
                http_get=_fake_http,
                use_healing=False,
            )
            self.assertEqual(res["data"], {"price": 123.45, "currency": "USD"})

            # Watchdog quarantines active plugin after 2 consecutive probe failures
            agent = Agent2026(extra_tools=[loaded[0].tool])
            plugin_probes = {f"plugin:{loaded[0].name}": mock.AsyncMock(return_value=False)}

            async def _q_cb(p_name: str, reason: str) -> None:
                quarantine_plugin_job(p_name, reason=reason, job_store=JobStore(jobs_dir))
                agent.remove_tool(p_name)

            rt = HealingRuntime(quarantine_callback=_q_cb)

            async def _fake_watchdog_sleep(_d: float) -> None:
                rt.paused_until.clear()

            with mock.patch("assistant_2026.healing.asyncio.sleep", new=mock.AsyncMock()):
                await watchdog(
                    {},
                    extra_probes=plugin_probes,
                    runtime=rt,
                    interval_s=1.0,
                    min_probe_interval_s=0.0,
                    diagnose=mock.AsyncMock(return_value="retry_backoff"),
                    max_attempts=1,
                    max_iterations=2,
                    sleep=_fake_watchdog_sleep,
                )
            self.assertIn(loaded[0].name, rt.quarantined_plugins)
            self.assertEqual(JobStore(jobs_dir).load(built.job_id).state, "quarantined")
            tool_names = [getattr(t.info, "name", None) for t in agent.tools]
            self.assertNotIn("quote_lookup", tool_names)

            # Tampering plugin file triggers hash mismatch => quarantine on next startup
            tamper_job = JobStore(jobs_dir).load(built.job_id)
            tamper_job.set_state("active")
            JobStore(jobs_dir).save(tamper_job)
            (plugins_dir / "quote_lookup" / "tool.py").write_text("# tampered\n", encoding="utf-8")

            loaded2, quarantined2 = await load_approved_plugins(
                job_store=JobStore(jobs_dir),
                plugins_dir=plugins_dir,
                notifier=noti,
                run_startup_probes=False,
            )
            self.assertEqual(loaded2, [])
            self.assertEqual(len(quarantined2), 1)
            self.assertEqual(quarantined2[0].state, "quarantined")

    async def test_voice_tools_registration_disabled_default_and_notification_redaction(self) -> None:
        agent = Agent2026()
        tool_names = [getattr(t.info, "name", None) for t in agent.tools]
        for expected in ("request_new_tool", "confirm_tool_spec", "tool_job_status", "list_tools"):
            self.assertIn(expected, tool_names)
        self.assertIn("request_new_tool", AGENT_INSTRUCTIONS)

        # Disabled by default
        with mock.patch.object(config, "TOOL_BUILDER_ENABLED", False):
            out = await request_new_tool(name="demo_tool", description="Demo", allowed_domains="example.com")
            self.assertIn("disabled", out.lower())

        # Secrets never appear in queued notifications
        with tempfile.TemporaryDirectory(prefix="2026-noti-sec-") as tmp:
            base = Path(tmp)
            secret = "ghp_SecretTokenShouldBeMasked9999"
            store = JobStore(base / "jobs")
            noti = ToolNotifier(notifications_path=base / "notes.jsonl", job_store=store)
            job = store.new_job({"name": "demo_tool", "kind": "http_get_json"}, state="failed")
            job.set_state("failed", error=f"Error with Bearer {secret}")
            await noti.notify(job)
            raw_text = (base / "notes.jsonl").read_text(encoding="utf-8")
            self.assertNotIn(secret, raw_text)
            self.assertIn("[REDACTED]", raw_text)

        await cancel_pending_build_tasks()
