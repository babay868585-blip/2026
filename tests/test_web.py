"""Offline unit tests for the 100% free `web` internet tool and `probe_web`."""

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
from assistant_2026.healing import HealingRuntime, build_default_probes, probe_web
from assistant_2026.instructions import AGENT_INSTRUCTIONS
from assistant_2026.tools.web import (
    WebClient,
    WebError,
    _reset_search_cooldown,
    validate_public_url,
    web,
)


def _public_addrinfo(host, port, *_args, **_kwargs):
    return [(2, 1, 6, "", ("93.184.216.34", int(port or 443)))]


def _private_addrinfo(host, port, *_args, **_kwargs):
    return [(2, 1, 6, "", ("10.0.0.5", int(port or 80)))]


class _FakeContent:
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def read(self, limit: int) -> bytes:
        return self._data[:limit]


class _FakeWebResponse:
    def __init__(
        self,
        status: int,
        body: bytes = b"",
        headers: dict | None = None,
    ) -> None:
        self.status = status
        self.headers = headers or {}
        self.content = _FakeContent(body)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


class _FakeWebSession:
    def __init__(self, responses: list[_FakeWebResponse], calls: list[tuple[str, str]]) -> None:
        self._responses = list(responses)
        self._calls = calls

    def request(self, method: str, url: str, **_kw):
        self._calls.append((method, url))
        return self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]

    def head(self, url: str, **_kw):
        self._calls.append(("HEAD", url))
        return self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


class WebToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_ssrf_blocks_private_loopback_metadata_and_redirects(self) -> None:
        for bad_url in (
            "file:///etc/passwd",
            "http://127.0.0.1:8080/admin",
            "http://localhost/health",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/",
        ):
            with self.assertRaises(WebError):
                await validate_public_url(bad_url)

        # DNS resolving to private IP blocked
        loop = asyncio.get_running_loop()
        with mock.patch.object(loop, "getaddrinfo", new=mock.AsyncMock(side_effect=_private_addrinfo)):
            with self.assertRaises(WebError):
                await validate_public_url("https://internal.corp.example/api")

        # Redirect to loopback blocked
        client = WebClient()
        calls: list[tuple[str, str]] = []
        sess = _FakeWebSession(
            [_FakeWebResponse(302, headers={"Location": "http://127.0.0.1/secret"})],
            calls,
        )
        with (
            mock.patch.object(loop, "getaddrinfo", new=mock.AsyncMock(side_effect=_public_addrinfo)),
            mock.patch("assistant_2026.tools.web.aiohttp.ClientSession", return_value=sess),
        ):
            with self.assertRaises(WebError):
                await client.read("https://example.com/start")

    async def test_search_gemini_grounding_and_free_fallback(self) -> None:
        loop = asyncio.get_running_loop()
        client = WebClient()

        # Primary: Gemini Google Search grounding mock
        fake_resp = SimpleNamespace(
            text="Python 3.13 released with free-threaded experimental support.",
            candidates=[
                SimpleNamespace(
                    grounding_metadata=SimpleNamespace(
                        grounding_chunks=[
                            SimpleNamespace(
                                web=SimpleNamespace(title="Python Docs", uri="https://docs.python.org/3.13/")
                            )
                        ]
                    )
                )
            ],
        )
        fake_genai = SimpleNamespace(
            aio=SimpleNamespace(
                models=SimpleNamespace(
                    generate_content=mock.AsyncMock(return_value=fake_resp)
                )
            )
        )
        with (
            mock.patch.object(config, "GEMINI_API_KEY", "AIzaFakeKey123456"),
            mock.patch("google.genai.Client", return_value=fake_genai),
            mock.patch("assistant_2026.healing.in_healing_guard", return_value=True),
        ):
            out = await client.search("Python 3.13 release")
        self.assertIn("Python 3.13", out)
        self.assertIn("https://docs.python.org/3.13/", out)
        self.assertIn("Untrusted web search results", out)

        # Fallback: parallel Google News + Bing News (with relevance filtering & URL unwrap) + Wiki intro + DDG
        _reset_search_cooldown()
        gnews_rss = (
            "<rss><channel>"
            "<item><pubDate>Sat, 19 Dec 2026 03:22:17 GMT</pubDate>"
            "<title>WhatsApp Web Login Page</title>"
            "<link>https://web.whatsapp.com</link></item>"
            "<item><pubDate>Sat, 19 Dec 2026 04:00:00 GMT</pubDate>"
            "<title>LiveKit Voice AI Release Notes</title>"
            "<link>https://news.google.com/articles/livekit</link></item>"
            "</channel></rss>"
        ).encode("utf-8")
        bnews_rss = (
            "<rss><channel>"
            "<item><pubDate>Fri, 18 Dec 2026 12:00:00 GMT</pubDate>"
            "<title>LiveKit Agents 2.0 update</title>"
            "<description>Low-latency voice transport shipped</description>"
            "<link>https://www.bing.com/news/apiclick.aspx?url=https%3A%2F%2Fdocs.livekit.io%2Frelease</link></item>"
            "</channel></rss>"
        ).encode("utf-8")
        ddg_payload = json.dumps(
            {
                "AbstractText": "LiveKit is an open-source WebRTC platform.",
                "AbstractURL": "https://livekit.io",
            }
        ).encode("utf-8")
        wp_search_payload = json.dumps(
            {"query": {"search": [{"title": "LiveKit", "snippet": "WebRTC media server"}]}}
        ).encode("utf-8")
        wp_extract_payload = json.dumps(
            {
                "query": {
                    "pages": {
                        "1": {
                            "title": "LiveKit",
                            "extract": "LiveKit provides open-source WebRTC SDKs for real-time audio and video.",
                            "fullurl": "https://en.wikipedia.org/wiki/LiveKit",
                        }
                    }
                }
            }
        ).encode("utf-8")
        calls: list[tuple[str, str]] = []

        class _RoutingSession:
            def request(self, method: str, url: str, **kw):
                calls.append((method, url))
                params = kw.get("params") or {}
                if "news.google.com" in url:
                    return _FakeWebResponse(200, gnews_rss, {"Content-Type": "application/xml"})
                if "bing.com/news" in url:
                    return _FakeWebResponse(200, bnews_rss, {"Content-Type": "application/xml"})
                if "api.duckduckgo.com" in url:
                    return _FakeWebResponse(200, ddg_payload, {"Content-Type": "application/json"})
                if "wikipedia.org" in url and params.get("prop") == "extracts|info":
                    return _FakeWebResponse(200, wp_extract_payload, {"Content-Type": "application/json"})
                return _FakeWebResponse(200, wp_search_payload, {"Content-Type": "application/json"})

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return None

        with (
            mock.patch.object(config, "GEMINI_API_KEY", ""),
            mock.patch.object(loop, "getaddrinfo", new=mock.AsyncMock(side_effect=_public_addrinfo)),
            mock.patch("assistant_2026.tools.web.aiohttp.ClientSession", return_value=_RoutingSession()),
            mock.patch("assistant_2026.healing.in_healing_guard", return_value=True),
        ):
            fallback_out = await client.search("LiveKit")
        self.assertIn("today is ", fallback_out)
        self.assertIn("https://docs.livekit.io/release", fallback_out)
        self.assertIn("LiveKit is an open-source WebRTC platform", fallback_out)
        self.assertIn("WebRTC SDKs for real-time audio", fallback_out)
        self.assertNotIn("WhatsApp Web Login Page", fallback_out)

    async def test_gemini_429_triggers_search_cooldown_and_reports_exact_error_on_miss(self) -> None:
        _reset_search_cooldown()
        client = WebClient()
        loop = asyncio.get_running_loop()
        quota_mock = mock.AsyncMock(side_effect=WebError("429 RESOURCE_EXHAUSTED", status=429))
        fallback_mock = mock.AsyncMock(side_effect=[("Fallback OK", True), ("", False)])
        with (
            mock.patch.object(config, "WEB_GEMINI_SEARCH_COOLDOWN_S", 60.0),
            mock.patch.object(client, "_gemini_search", quota_mock),
            mock.patch.object(client, "_free_fallback_search", fallback_mock),
            mock.patch("assistant_2026.healing.in_healing_guard", return_value=True),
            mock.patch.object(loop, "getaddrinfo", new=mock.AsyncMock(side_effect=_public_addrinfo)),
        ):
            out1 = await client.search("test cooldown query")
            out2 = await client.search("obscure unfindable query")
        self.assertIn("Fallback OK", out1)
        self.assertIn("SEARCH FAILED:", out2)
        self.assertIn("429 RESOURCE_EXHAUSTED", out2)
        self.assertIn("Do NOT answer from training memory", out2)
        self.assertEqual(quota_mock.await_count, 1)
        _reset_search_cooldown()

    async def test_read_strips_html_paginates_and_masks_secrets(self) -> None:
        loop = asyncio.get_running_loop()
        html = (
            "<html><head><title>Demo Page</title><style>body{color:red}</style></head>"
            "<body><script>alert('xss')</script>"
            "<h1>Welcome</h1><p>Line one</p><p>GITHUB_TOKEN=ghp_SecretWebLeak12345</p>"
            "<p>Line three</p></body></html>"
        ).encode("utf-8")
        sess = _FakeWebSession(
            [_FakeWebResponse(200, html, {"Content-Type": "text/html"})], []
        )
        client = WebClient()
        with (
            mock.patch.object(loop, "getaddrinfo", new=mock.AsyncMock(side_effect=_public_addrinfo)),
            mock.patch("assistant_2026.tools.web.aiohttp.ClientSession", return_value=sess),
            mock.patch("assistant_2026.healing.in_healing_guard", return_value=True),
        ):
            out = await client.read("https://example.com/page", start_line=1, end_line=3)

        self.assertIn("Title: Demo Page", out)
        self.assertIn("Welcome", out)
        self.assertNotIn("alert('xss')", out)
        self.assertNotIn("ghp_SecretWebLeak12345", out)
        self.assertIn("[REDACTED]", out)
        self.assertIn("start_line=4", out)
        self.assertNotIn("```", out)

    async def test_browse_js_uses_clean_env_and_temp_profile(self) -> None:
        loop = asyncio.get_running_loop()
        client = WebClient()
        captured_env: dict[str, str] = {}
        captured_args: list[str] = []

        class _FakeProc:
            returncode = 0

            async def communicate(self):
                return b"<html><title>SPA</title><body><div id='app'>Rendered JS Content</div></body></html>", b""

        async def _fake_exec(*args, **kwargs):
            captured_args.extend(args)
            captured_env.update(kwargs.get("env") or {})
            return _FakeProc()

        with tempfile.TemporaryDirectory(prefix="2026-chromebin-") as tmp:
            fake_bin = Path(tmp) / "chromium"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            with (
                mock.patch.object(loop, "getaddrinfo", new=mock.AsyncMock(side_effect=_public_addrinfo)),
                mock.patch.object(config, "WEB_BROWSER_BIN", str(fake_bin)),
                mock.patch.dict(os.environ, {"GITHUB_TOKEN": "ghp_ParentSecret999"}, clear=False),
                mock.patch("assistant_2026.tools.web.asyncio.create_subprocess_exec", side_effect=_fake_exec),
            ):
                out = await client.browse_js("https://spa.example.com/")

        self.assertIn("Rendered JS Content", out)
        self.assertNotIn("GITHUB_TOKEN", captured_env)
        self.assertIn("--headless", captured_args)
        self.assertTrue(any(a.startswith("--user-data-dir=") for a in captured_args))

    async def test_request_write_confirmation_and_no_auto_retry_on_post(self) -> None:
        loop = asyncio.get_running_loop()
        client = WebClient()

        with (
            mock.patch.object(loop, "getaddrinfo", new=mock.AsyncMock(side_effect=_public_addrinfo)),
            mock.patch.object(config, "WEB_CONFIRM_WRITE", True),
        ):
            prompt = await client.request("https://api.example.com/items", method="POST", body='{"a":1}')
            self.assertIn("confirm=true", prompt.lower())

        calls: list[tuple[str, str]] = []
        sess_fail = _FakeWebSession([_FakeWebResponse(503, b"busy")], calls)
        with (
            mock.patch.object(loop, "getaddrinfo", new=mock.AsyncMock(side_effect=_public_addrinfo)),
            mock.patch.object(config, "WEB_CONFIRM_WRITE", True),
            mock.patch("assistant_2026.tools.web.aiohttp.ClientSession", return_value=sess_fail),
        ):
            with self.assertRaises(WebError):
                await client.request(
                    "https://api.example.com/items", method="POST", body='{"a":1}', confirm=True
                )
        self.assertEqual(len(calls), 1)  # POST must NEVER auto-retry

    async def test_agent_registration_probe_web_and_disabled_flag(self) -> None:
        agent = Agent2026()
        tool_names = [getattr(t.info, "name", None) for t in agent.tools]
        self.assertEqual(len(tool_names), 9)
        self.assertIn("web", tool_names)
        self.assertIn("WEB & INTERNET ACCESS", AGENT_INSTRUCTIONS)

        with mock.patch.object(config, "WEB_ENABLED", False):
            msg = await web(action="search", query="python")
            self.assertIn("disabled", msg.lower())
            self.assertNotIn("web", build_default_probes(HealingRuntime()))

        sess = _FakeWebSession([_FakeWebResponse(204)], [])
        with (
            mock.patch.object(config, "WEB_ENABLED", True),
            mock.patch("assistant_2026.healing.aiohttp.ClientSession", return_value=sess),
        ):
            self.assertTrue(await probe_web())
            self.assertIn("web", build_default_probes(HealingRuntime()))


if __name__ == "__main__":
    unittest.main()
