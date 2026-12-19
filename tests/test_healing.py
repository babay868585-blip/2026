"""Offline unit tests for the self-healing integration loop."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from assistant_2026 import config
from assistant_2026.healing import (
    REMEDIATION_WHITELIST,
    HealingRuntime,
    Incident,
    IntegrationDown,
    build_default_probes,
    classify,
    diagnose_with_nvidia,
    heal,
    is_integration_configured,
    probe_gemini,
    probe_github,
    probe_livekit,
    probe_memory,
    probe_nvidia,
    redact_and_truncate,
    set_active_runtime,
    watchdog,
)
from assistant_2026.memory import MemoryManager
from assistant_2026.tools.github import GitHubClient, GitHubConfig, GitHubError
from assistant_2026.tools.nvidia import NvidiaClient


class _TransientHttpError(RuntimeError):
    def __init__(self, message: str, *, status: int, headers: dict | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.headers = headers or {}


class _FakeHttpResponse:
    def __init__(self, status: int, body: str = "", headers: dict | None = None) -> None:
        self.status = status
        self._body = body
        self.headers = headers or {}

    async def text(self) -> str:
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


class _FakeHttpSession:
    def __init__(self, responses: list[_FakeHttpResponse], calls: list[tuple[str, str]]) -> None:
        self._responses = responses
        self._calls = calls

    def request(self, method: str, url: str, **_kwargs):
        self._calls.append((method, url))
        resp = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        return resp

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


class HealingLoopTests(unittest.IsolatedAsyncioTestCase):
    def _noop_actions(self, recorded: list[str] | None = None) -> dict:
        async def _make(action_name: str, incident: Incident) -> None:
            if recorded is not None:
                recorded.append(action_name)

        return {
            key: (lambda inc, _k=key: _make(_k, inc))
            for key in REMEDIATION_WHITELIST
        }

    # (a) fails twice then succeeds -> stops, reports once, confirms recovery once
    async def test_fails_twice_then_succeeds_reports_once_confirms_once(self) -> None:
        attempts = 0
        probe_calls = 0
        reports: list[tuple[str, Incident, str]] = []
        applied_actions: list[str] = []
        sleeps: list[float] = []

        async def flaky_call() -> str:
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise _TransientHttpError("HTTP 503 upstream busy", status=503)
            return "recovered-payload"

        async def healthy_probe() -> bool:
            nonlocal probe_calls
            probe_calls += 1
            return True

        async def report(event: str, incident: Incident, message: str) -> None:
            reports.append((event, incident, message))

        async def diagnose(incident: Incident, options) -> str:
            return "reset_http_session"

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        result = await heal(
            "github",
            flaky_call,
            healthy_probe,
            report=report,
            diagnose=diagnose,
            actions=self._noop_actions(applied_actions),
            max_attempts=5,
            budget_s=120,
            sleep=fake_sleep,
        )

        self.assertEqual(result, "recovered-payload")
        self.assertEqual(attempts, 3)
        self.assertEqual(probe_calls, 2)  # 2 consecutive probe passes required
        self.assertEqual([ev for ev, _, _ in reports], ["incident", "recovered"])
        self.assertEqual(applied_actions, ["reset_http_session", "reset_http_session"])
        self.assertEqual(len(sleeps), 2)

    # (b) always fails -> IntegrationDown after max_attempts
    async def test_always_fails_raises_integration_down_after_max_attempts(self) -> None:
        attempts = 0
        reports: list[tuple[str, Incident, str]] = []
        applied: list[str] = []

        async def always_fail() -> str:
            nonlocal attempts
            attempts += 1
            raise _TransientHttpError("timeout connecting", status=504)

        async def report(event: str, incident: Incident, message: str) -> None:
            reports.append((event, incident, message))

        async def diagnose(incident: Incident, options) -> str:
            return "retry_backoff"

        async def fake_sleep(_delay: float) -> None:
            return None

        with self.assertRaises(IntegrationDown) as ctx:
            await heal(
                "memory",
                always_fail,
                mock.AsyncMock(return_value=True),
                report=report,
                diagnose=diagnose,
                actions=self._noop_actions(applied),
                max_attempts=5,
                budget_s=120,
                sleep=fake_sleep,
            )

        self.assertEqual(ctx.exception.integration, "memory")
        self.assertEqual(attempts, 5)
        self.assertEqual([ev for ev, _, _ in reports], ["incident"])
        self.assertEqual(applied[-1], "escalate_to_user")

    # (c) 401 error -> no retry, immediate escalation
    async def test_401_error_escalates_immediately_without_retry(self) -> None:
        attempts = 0
        diagnose_called = False
        reports: list[tuple[str, Incident, str]] = []
        applied: list[str] = []
        sleeps: list[float] = []

        async def auth_fail() -> str:
            nonlocal attempts
            attempts += 1
            raise _TransientHttpError("HTTP 401 Unauthorized", status=401)

        async def report(event: str, incident: Incident, message: str) -> None:
            reports.append((event, incident, message))

        async def diagnose(incident: Incident, options) -> str:
            nonlocal diagnose_called
            diagnose_called = True
            return "retry_backoff"

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        with self.assertRaises(IntegrationDown) as ctx:
            await heal(
                "github",
                auth_fail,
                mock.AsyncMock(return_value=True),
                report=report,
                diagnose=diagnose,
                actions=self._noop_actions(applied),
                max_attempts=5,
                budget_s=120,
                sleep=fake_sleep,
            )

        self.assertEqual(classify(_TransientHttpError("HTTP 401", status=401)), "permanent")
        self.assertEqual(attempts, 1)
        self.assertFalse(diagnose_called)
        self.assertEqual(sleeps, [])
        self.assertEqual([ev for ev, _, _ in reports], ["incident"])
        self.assertEqual(applied, ["escalate_to_user"])
        self.assertEqual(ctx.exception.incident.classification, "permanent")

    # (d) NVIDIA error or low confidence -> retry_backoff used
    async def test_nvidia_error_or_low_confidence_defaults_to_retry_backoff(self) -> None:
        incident = Incident(
            integration="github",
            error_type="GitHubError",
            message="503 Service Unavailable",
            classification="transient",
        )

        error_client = SimpleNamespace(
            is_configured=True,
            query=mock.AsyncMock(return_value={"error": "timeout"}),
        )
        verdict_err = await diagnose_with_nvidia(
            incident, REMEDIATION_WHITELIST, client=error_client
        )
        self.assertEqual(verdict_err, "retry_backoff")

        low_conf_client = SimpleNamespace(
            is_configured=True,
            query=mock.AsyncMock(
                return_value={"verdict": "reload_env", "confidence": 0.42}
            ),
        )
        verdict_low = await diagnose_with_nvidia(
            incident,
            REMEDIATION_WHITELIST,
            client=low_conf_client,
            min_confidence=0.6,
        )
        self.assertEqual(verdict_low, "retry_backoff")

    # (e) probe fails after a successful call -> not treated as recovered
    async def test_probe_failure_after_successful_call_not_recovered(self) -> None:
        call = mock.AsyncMock(side_effect=[_TransientHttpError("HTTP 502", status=502), "ok"])
        probe = mock.AsyncMock(side_effect=[True, False, False, False, False])
        reports: list[tuple[str, Incident, str]] = []
        applied: list[str] = []

        async def report(event: str, incident: Incident, message: str) -> None:
            reports.append((event, incident, message))

        async def diagnose(incident: Incident, options) -> str:
            return "retry_backoff"

        with self.assertRaises(IntegrationDown):
            await heal(
                "github",
                call,
                probe,
                report=report,
                diagnose=diagnose,
                actions=self._noop_actions(applied),
                max_attempts=3,
                budget_s=120,
                sleep=mock.AsyncMock(return_value=None),
            )

        self.assertNotIn("recovered", [ev for ev, _, _ in reports])
        self.assertEqual([ev for ev, _, _ in reports], ["incident"])
        self.assertEqual(applied[-1], "escalate_to_user")

    # (f) unknown NVIDIA verdict -> falls back to retry_backoff
    async def test_unknown_nvidia_verdict_falls_back_to_retry_backoff(self) -> None:
        incident = Incident(
            integration="memory",
            error_type="OperationalError",
            message="database locked",
            classification="transient",
        )
        weird_client = SimpleNamespace(
            is_configured=True,
            query=mock.AsyncMock(
                return_value={"verdict": "rm -rf /", "confidence": 0.99}
            ),
        )
        verdict_diag = await diagnose_with_nvidia(
            incident, REMEDIATION_WHITELIST, client=weird_client
        )
        self.assertEqual(verdict_diag, "retry_backoff")

        # Also verify heal() itself ignores non-whitelist verdicts from any diagnoser
        attempts = 0
        applied: list[str] = []

        async def once_flaky() -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise _TransientHttpError("HTTP 503", status=503)
            return "ok"

        out = await heal(
            "memory",
            once_flaky,
            mock.AsyncMock(return_value=True),
            report=mock.AsyncMock(),
            diagnose=mock.AsyncMock(return_value="run_shell_command"),
            actions=self._noop_actions(applied),
            max_attempts=3,
            budget_s=120,
            sleep=mock.AsyncMock(return_value=None),
        )
        self.assertEqual(out, "ok")
        self.assertEqual(applied, ["retry_backoff"])

    # (g) secrets are redacted from reports and logs
    async def test_secrets_redacted_and_truncated_in_reports_and_logs(self) -> None:
        secret_gh = "ghp_1234567890ABCDEFGHIJKLMNOP"
        secret_gem = "AIzaSySecretKey1234567890ABCD"
        secret_nv = "nvapi-SecretNvidiaToken987654"
        long_suffix = "X" * 250

        with tempfile.TemporaryDirectory(prefix="2026-heal-mem-") as tmp:
            mem = MemoryManager(
                str(Path(tmp) / "mem.db"), "sess-redact", enable_graph=False
            )
            await mem.initialize()
            try:
                fake_session = SimpleNamespace(
                    generate_reply=mock.AsyncMock(return_value=None)
                )
                runtime = HealingRuntime(session=fake_session, memory=mem)

                async def fail_with_secrets() -> str:
                    raise _TransientHttpError(
                        f"Authorization: Bearer {secret_gh} key={secret_gem} {secret_nv} {long_suffix}",
                        status=401,
                    )

                with self.assertLogs("2026.healing", level=logging.WARNING) as logs:
                    with self.assertRaises(IntegrationDown) as ctx:
                        await heal(
                            "github",
                            fail_with_secrets,
                            mock.AsyncMock(return_value=True),
                            report=runtime.report,
                            actions=runtime.build_actions(),
                            max_attempts=5,
                            budget_s=120,
                        )

                joined_logs = "\n".join(logs.output)
                self.assertNotIn(secret_gh, joined_logs)
                self.assertNotIn(secret_gem, joined_logs)
                self.assertNotIn(secret_nv, joined_logs)
                self.assertNotIn(secret_gh, ctx.exception.reason)
                self.assertNotIn(secret_gem, ctx.exception.reason)
                self.assertNotIn(secret_nv, ctx.exception.reason)
                self.assertLessEqual(len(ctx.exception.incident.message), 200)

                spoken_prompt = fake_session.generate_reply.call_args.kwargs["instructions"]
                self.assertNotIn(secret_gh, spoken_prompt)
                self.assertNotIn(secret_gem, spoken_prompt)
                self.assertNotIn(secret_nv, spoken_prompt)

                cur = await mem.db.execute("SELECT reason FROM failure_log")
                row = await cur.fetchone()
                self.assertIsNotNone(row)
                self.assertNotIn(secret_gh, row["reason"])
                self.assertNotIn(secret_gem, row["reason"])
                self.assertNotIn(secret_nv, row["reason"])
                self.assertLessEqual(len(row["reason"]), 200)
            finally:
                await mem.close()

    async def test_retry_after_header_respected_on_429(self) -> None:
        attempts = 0
        sleeps: list[float] = []

        async def rate_limited() -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise _TransientHttpError(
                    "Too Many Requests",
                    status=429,
                    headers={"Retry-After": "4"},
                )
            return "ok"

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        out = await heal(
            "github",
            rate_limited,
            mock.AsyncMock(return_value=True),
            report=mock.AsyncMock(),
            diagnose=mock.AsyncMock(return_value="retry_backoff"),
            actions=self._noop_actions(),
            max_attempts=3,
            budget_s=120,
            sleep=fake_sleep,
        )
        self.assertEqual(out, "ok")
        self.assertEqual(len(sleeps), 1)
        self.assertGreaterEqual(sleeps[0], 4.0)

    async def test_nvidia_never_diagnoses_itself(self) -> None:
        nv_incident = Incident(
            integration="nvidia",
            error_type="RuntimeError",
            message="HTTP 503",
            classification="transient",
        )
        mock_client = SimpleNamespace(
            is_configured=True,
            query=mock.AsyncMock(),
        )
        choice = await diagnose_with_nvidia(
            nv_incident, REMEDIATION_WHITELIST, client=mock_client
        )
        self.assertEqual(choice, "retry_backoff")
        mock_client.query.assert_not_called()

    async def test_gemini_down_falls_back_to_console_logging(self) -> None:
        console_lines: list[str] = []
        fake_session = SimpleNamespace(generate_reply=mock.AsyncMock())
        runtime = HealingRuntime(
            session=fake_session,
            console_stream=console_lines.append,
        )
        incident = Incident(
            integration="gemini",
            error_type="TimeoutError",
            message="Gemini websocket timeout",
            classification="transient",
        )
        await runtime.report("incident", incident, "gemini down: timeout")
        fake_session.generate_reply.assert_not_called()
        self.assertEqual(len(console_lines), 1)
        self.assertIn("gemini down", console_lines[0])

    async def test_github_never_auto_retries_post_but_heals_get(self) -> None:
        cfg = GitHubConfig(token="ghp_TestSecretToken123456", owner="alice", repo="2026")
        client = GitHubClient(cfg)

        post_calls: list[tuple[str, str]] = []
        post_session = _FakeHttpSession(
            [_FakeHttpResponse(503, '{"message": "Service Unavailable"}')],
            post_calls,
        )
        with mock.patch("assistant_2026.tools.github.aiohttp.ClientSession", return_value=post_session):
            with self.assertRaises(GitHubError):
                await client.request("POST", "/repos/alice/2026/issues", json_body={"title": "x"})
        self.assertEqual(len(post_calls), 1)  # Never auto-retried POST

        get_calls: list[tuple[str, str]] = []
        get_session = _FakeHttpSession(
            [
                _FakeHttpResponse(503, '{"message": "Temporary error"}'),
                _FakeHttpResponse(200, '{"login": "alice"}'),
                _FakeHttpResponse(200, '{"login": "alice"}'),
                _FakeHttpResponse(200, '{"login": "alice"}'),
            ],
            get_calls,
        )
        with (
            mock.patch("assistant_2026.tools.github.aiohttp.ClientSession", return_value=get_session),
            mock.patch("assistant_2026.healing.asyncio.sleep", new=mock.AsyncMock(return_value=None)),
            mock.patch("assistant_2026.healing.diagnose_with_nvidia", new=mock.AsyncMock(return_value="retry_backoff")),
        ):
            data = await client.request("GET", "/user")
        self.assertEqual(data["login"], "alice")
        self.assertGreaterEqual(len(get_calls), 2)  # GET retried + probed

    async def test_probes_and_watchdog_cancellation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-probe-mem-") as tmp:
            mem = MemoryManager(str(Path(tmp) / "m.db"), "s-1", enable_graph=False)
            await mem.initialize()
            self.assertTrue(await probe_memory(mem))
            await mem.close()
            self.assertFalse(await probe_memory(mem))

        room_ok = SimpleNamespace(connection_state=1)
        room_down = SimpleNamespace(connection_state=0)
        self.assertTrue(await probe_livekit(room_ok))
        self.assertFalse(await probe_livekit(room_down))

        fake_genai_client = SimpleNamespace(
            aio=SimpleNamespace(
                models=SimpleNamespace(
                    generate_content=mock.AsyncMock(return_value=SimpleNamespace(text="pong"))
                )
            )
        )
        self.assertTrue(await probe_gemini(api_key="test-key", client=fake_genai_client))

        fake_nv = SimpleNamespace(
            is_configured=True,
            query=mock.AsyncMock(return_value={"verdict": "yes", "confidence": 0.99}),
        )
        self.assertTrue(await probe_nvidia(client=fake_nv))

        fake_gh = SimpleNamespace(
            request=mock.AsyncMock(return_value={"login": "alice"}),
        )
        self.assertTrue(await probe_github(client=fake_gh))

        # Watchdog runs probes and cancels cleanly
        seen: list[str] = []

        async def _probe_a() -> bool:
            seen.append("a")
            return True

        task = asyncio.create_task(
            watchdog(
                {"a": _probe_a},
                interval_s=30.0,
                sleep=mock.AsyncMock(side_effect=[None, asyncio.CancelledError()]),
            )
        )
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(seen, ["a"])

    def test_redact_and_truncate_enforces_200_char_cap(self) -> None:
        raw = "Authorization: Bearer super_secret_token_9999 " + ("z" * 300)
        safe = redact_and_truncate(raw, limit=200)
        self.assertLessEqual(len(safe), 200)
        self.assertNotIn("super_secret_token_9999", safe)
        self.assertIn("[REDACTED]", safe)

    # ── Part 0 regression tests ───────────────────────────────────────────────

    async def test_watchdog_one_announcement_per_incident_across_cycles(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-dedupe-") as tmp:
            mem = MemoryManager(str(Path(tmp) / "m.db"), "sess-dedupe", enable_graph=False)
            await mem.initialize()
            try:
                fake_session = SimpleNamespace(generate_reply=mock.AsyncMock(return_value=None))
                rt = HealingRuntime(session=fake_session, memory=mem, pause_cooldown_s=1.0)
                # Cycles 1..3 fail; cycles 4..5 succeed (recovery requires 2 consecutive passes)
                probe_results = iter([False] * 10 + [True, True])

                async def flaky_probe() -> bool:
                    return next(probe_results, True)

                sleeps = [None, None, None, asyncio.CancelledError()]

                async def _fast_sleep(_d: float) -> None:
                    # Also clear pause_cooldown quickly so cycle 2 & 3 still test dedupe
                    rt.paused_until.clear()
                    if len(sleeps) > 0:
                        val = sleeps.pop(0)
                        if isinstance(val, BaseException):
                            raise val

                # Wait: heal sleep uses _fast_sleep too, so separate watchdog sleep from heal sleep
                wd_sleeps: list = [None, None, None, asyncio.CancelledError()]

                async def _wd_sleep(_d: float) -> None:
                    rt.paused_until.clear()
                    val = wd_sleeps.pop(0)
                    if isinstance(val, BaseException):
                        raise val

                # Override pause_integration / retry wait inside heal by patching asyncio.sleep
                with mock.patch("assistant_2026.healing.asyncio.sleep", new=mock.AsyncMock()):
                    task = asyncio.create_task(
                        watchdog(
                            {"github": flaky_probe},
                            runtime=rt,
                            interval_s=30.0,
                            min_probe_interval_s=0.0,
                            diagnose=mock.AsyncMock(return_value="retry_backoff"),
                            max_attempts=2,
                            budget_s=60.0,
                            sleep=_wd_sleep,
                        )
                    )
                    with self.assertRaises(asyncio.CancelledError):
                        await task

                # Exactly 1 incident speech during 3 failing cycles, and 0 or 1 recovery
                # Wait: cycle 4 recovered on 1 pass + 1 confirmation -> 1 incident + 1 recovery max!
                self.assertGreaterEqual(fake_session.generate_reply.call_count, 1)
                self.assertLessEqual(fake_session.generate_reply.call_count, 2)
                cur = await mem.db.execute("SELECT COUNT(*) FROM failure_log")
                count = (await cur.fetchone())[0]
                self.assertEqual(count, 1)
            finally:
                await mem.close()

    async def test_unconfigured_optional_integrations_are_skipped(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "GITHUB_TOKEN": "",
                "GH_TOKEN": "",
                "NVIDIA_API_KEY": "your_nvidia_api_key_here",
                "GEMINI_API_KEY": "",
                "GOOGLE_API_KEY": "",
            },
            clear=False,
        ):
            with mock.patch.object(config, "GITHUB_TOKEN", ""), mock.patch.object(
                config, "GEMINI_API_KEY", ""
            ), mock.patch.object(config, "FS_ENABLED", False), mock.patch.object(
                config, "WEB_ENABLED", False
            ):
                self.assertFalse(is_integration_configured("github"))
                self.assertFalse(is_integration_configured("nvidia"))
                self.assertFalse(is_integration_configured("fs"))
                self.assertFalse(is_integration_configured("web"))
                probes = build_default_probes(HealingRuntime())
                self.assertEqual(probes, {})

    async def test_ordinary_github_404_403_422_does_not_mark_github_down(self) -> None:
        cfg = GitHubConfig(token="ghp_TestSecret123456", owner="alice", repo="2026")
        client = GitHubClient(cfg)
        rt = HealingRuntime(session=SimpleNamespace(generate_reply=mock.AsyncMock()))
        set_active_runtime(rt)
        try:
            for code in (404, 403, 422):
                sess = _FakeHttpSession(
                    [_FakeHttpResponse(code, '{"message": "Not Found"}')], []
                )
                with mock.patch(
                    "assistant_2026.tools.github.aiohttp.ClientSession",
                    return_value=sess,
                ):
                    with self.assertRaises(GitHubError) as ctx:
                        await client.request("GET", "/repos/alice/2026/contents/missing.txt")
                self.assertEqual(ctx.exception.status, code)
                self.assertFalse(rt.integration_down.get("github", False))
            rt.session.generate_reply.assert_not_called()
        finally:
            set_active_runtime(None)
            await rt.close()

    async def test_real_remediation_actions_and_probe_throttling(self) -> None:
        reconnect_cb = mock.AsyncMock()
        rt = HealingRuntime(reconnect_callback=reconnect_cb)
        actions = rt.build_actions()
        inc = Incident("nvidia", "RuntimeError", "503", "transient")

        # reconnect_livekit invokes registered callback
        await actions["reconnect_livekit"](inc)
        reconnect_cb.assert_awaited_once()

        # reset_http_session closes & replaces cached session
        s1 = rt.get_http_session("nvidia", timeout=5.0)
        self.assertFalse(s1.closed)
        await actions["reset_http_session"](inc)
        self.assertTrue(s1.closed)
        s2 = rt.get_http_session("nvidia", timeout=5.0)
        self.assertIsNot(s1, s2)
        await rt.close()

        # use_fallback_model switches NvidiaClient model when fallback configured
        await actions["use_fallback_model"](inc)
        set_active_runtime(rt)
        try:
            with (
                mock.patch.object(config, "NVIDIA_FALLBACK_MODEL", "nvidia/fallback-test"),
                mock.patch("assistant_2026.tools.nvidia.aiohttp.ClientSession") as mock_sess,
            ):
                captured: list[dict] = []

                class _CapSess:
                    def post(self, url, json, headers, **_kw):
                        captured.append(json)

                        class _R:
                            status = 200
                            headers = {}

                            async def json(self):
                                return {
                                    "answers": {
                                        "decision": {
                                            "type": "noul",
                                            "probabilities": {"yes": 0.9, "no": 0.1},
                                            "confidence": 0.9,
                                        }
                                    }
                                }

                            async def __aenter__(self):
                                return self

                            async def __aexit__(self, *_):
                                return None

                        return _R()

                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, *_):
                        return None

                mock_sess.return_value = _CapSess()
                nv = NvidiaClient(api_key="nvapi-test")
                await nv.query("state", "question")
                self.assertEqual(captured[0]["model"], "nvidia/fallback-test")
        finally:
            set_active_runtime(None)

        # min_probe_interval_s prevents back-to-back probing in consecutive fast cycles
        probe_calls = 0

        async def _count_probe() -> bool:
            nonlocal probe_calls
            probe_calls += 1
            return True

        await watchdog(
            {"memory": _count_probe},
            runtime=rt,
            interval_s=1.0,
            min_probe_interval_s=60.0,
            max_iterations=3,
            sleep=mock.AsyncMock(),
        )
        self.assertEqual(probe_calls, 1)

    async def test_watchdog_logs_cycle_status_and_system_health_tool(self) -> None:
        from assistant_2026.agent import Agent2026
        from assistant_2026.tools.health import run_system_health, system_health

        agent = Agent2026()
        tool_names = [getattr(t.info, "name", None) for t in agent.tools]
        self.assertIn("system_health", tool_names)

        rt = HealingRuntime()
        with self.assertLogs("2026.healing", level=logging.INFO) as logs:
            await watchdog(
                {"nvidia": mock.AsyncMock(return_value=True)},
                runtime=rt,
                interval_s=1.0,
                min_probe_interval_s=0.0,
                max_iterations=1,
                sleep=mock.AsyncMock(),
            )
        joined = "\n".join(logs.output)
        self.assertIn("Watchdog cycle 1: nvidia=ok", joined)

        rep = await run_system_health(
            runtime=rt,
            probes_override={
                "gemini": mock.AsyncMock(return_value=True),
                "nvidia": mock.AsyncMock(return_value=True),
            },
        )
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["probes"], {"gemini": "ok", "nvidia": "ok"})

        with mock.patch(
            "assistant_2026.tools.health.run_system_health",
            new=mock.AsyncMock(
                return_value={
                    "ok": True,
                    "probes": {"gemini": "ok", "nvidia": "ok"},
                    "down": [],
                    "quarantined_plugins": [],
                    "tool_builder_enabled": False,
                    "duration_ms": 12.0,
                }
            ),
        ):
            spoken = await system_health()
        self.assertIn("gemini: ok", spoken)
        self.assertIn("nvidia: ok", spoken)
        self.assertNotIn("```", spoken)


if __name__ == "__main__":
    unittest.main()
