"""Hermetic tests for the on-demand NVIDIA consultation tool."""

from __future__ import annotations

import unittest
from unittest import mock

from assistant_2026.agent import Agent2026
from assistant_2026.instructions import AGENT_INSTRUCTIONS
from assistant_2026.tools.nvidia import (
    DEFAULT_NVIDIA_MODEL,
    DEFAULT_NVIDIA_URL,
    NvidiaClient,
    consult_nvidia,
    format_nvidia_result,
)


class _FakeHttpResponse:
    def __init__(self, status: int, payload: dict) -> None:
        self.status = status
        self._payload = payload

    async def json(self) -> dict:
        return self._payload

    async def text(self) -> str:
        return str(self._payload)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


class _FakeHttpSession:
    def __init__(self, status: int, payload: dict, captured: list) -> None:
        self._status = status
        self._payload = payload
        self._captured = captured

    def post(self, url: str, json: dict, headers: dict):
        self._captured.append({"url": url, "json": json, "headers": headers})
        return _FakeHttpResponse(self._status, self._payload)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


class NvidiaToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_unconfigured_client_returns_error(self) -> None:
        client = NvidiaClient(api_key="")
        self.assertFalse(client.is_configured)
        res = await client.query("some state", "is this safe?")
        self.assertIn("error", res)
        formatted = format_nvidia_result(res)
        self.assertIn("NVIDIA consultation unavailable", formatted)
        self.assertIn("English", formatted)

    async def test_binary_noul_query_parses_verdict(self) -> None:
        captured: list = []
        fake_raw = {
            "id": "decision-1",
            "model": DEFAULT_NVIDIA_MODEL,
            "answers": {
                "decision": {
                    "type": "noul",
                    "noul": 0.01,
                    "probabilities": {"yes": 0.01, "no": 0.99},
                    "confidence": 0.99,
                }
            },
        }
        client = NvidiaClient(api_key="nvapi-test")
        with mock.patch(
            "assistant_2026.tools.nvidia.aiohttp.ClientSession",
            return_value=_FakeHttpSession(200, fake_raw, captured),
        ):
            res = await client.query(
                "Overwrite approved file with no backup.",
                "Is it safe to overwrite without approval?",
            )

        self.assertEqual(captured[0]["url"], DEFAULT_NVIDIA_URL)
        self.assertEqual(captured[0]["json"]["model"], DEFAULT_NVIDIA_MODEL)
        self.assertEqual(captured[0]["json"]["questions"]["decision"]["type"], "noul")
        self.assertEqual(res["verdict"], "no")
        self.assertAlmostEqual(res["confidence"], 0.99)
        text = format_nvidia_result(res)
        self.assertIn("Recommended verdict: no", text)
        self.assertIn("English", text)

    async def test_choice_query_maps_option_labels(self) -> None:
        captured: list = []
        fake_raw = {
            "id": "decision-2",
            "model": DEFAULT_NVIDIA_MODEL,
            "answers": {
                "decision": {
                    "type": "choice",
                    "choice": "option_1",
                    "probabilities": {"option_1": 0.96, "option_2": 0.04},
                    "confidence": 0.96,
                }
            },
        }
        client = NvidiaClient(api_key="nvapi-test")
        with mock.patch(
            "assistant_2026.tools.nvidia.aiohttp.ClientSession",
            return_value=_FakeHttpSession(200, fake_raw, captured),
        ):
            res = await client.query(
                "Running DB migration in production.",
                "Which action should come first?",
                options=["Back up first", "Migrate immediately"],
            )

        self.assertEqual(captured[0]["json"]["questions"]["decision"]["type"], "choice")
        self.assertEqual(res["verdict"], "Back up first")
        self.assertIn("Back up first", res["probabilities"])

    async def test_agent_registers_consult_nvidia_tool(self) -> None:
        agent = Agent2026()
        tool_names = [getattr(t.info, "name", None) for t in agent.tools]
        self.assertIn("consult_nvidia", tool_names)
        self.assertIn("consult_nvidia", AGENT_INSTRUCTIONS)
        self.assertIn("English", AGENT_INSTRUCTIONS)

        with mock.patch(
            "assistant_2026.tools.nvidia.NvidiaClient.query",
            new=mock.AsyncMock(
                return_value={
                    "id": "d-3",
                    "model": DEFAULT_NVIDIA_MODEL,
                    "type": "noul",
                    "verdict": "yes",
                    "confidence": 0.95,
                    "probabilities": {"yes": 0.95, "no": 0.05},
                }
            ),
        ):
            out = await consult_nvidia(
                state="Test state",
                question="Should we proceed?",
            )
        self.assertIn("Recommended verdict: yes", out)
        self.assertIn("respond", out)
        self.assertIn("English", out)


if __name__ == "__main__":
    unittest.main()
