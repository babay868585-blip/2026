"""Code-generation model abstraction for Path B custom Python plugins."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import aiohttp

from .. import config
from ..healing import healing_guard, redact_and_truncate
from .spec import ToolSpec


class CodeModelNotConfiguredError(RuntimeError):
    """Raised when NVIDIA_CODE_MODEL / NVIDIA_CODE_URL / NVIDIA_API_KEY are missing."""


class CodeModelError(RuntimeError):
    """Raised when the code-generation API fails or returns unparseable output."""


@dataclass(frozen=True)
class GeneratedTool:
    """Raw unexecuted candidate files returned by a code model."""

    tool_source: str
    test_source: str
    summary: str = ""


class CodeModelClient(ABC):
    """Abstract interface returning candidate plugin code + unit tests."""

    @abstractmethod
    async def generate(self, spec: ToolSpec, feedback: str = "") -> GeneratedTool:
        """Generate candidate tool source and unit tests (pure DATA; never execute here)."""


class NvidiaCodeModelClient(CodeModelClient):
    """HTTP adapter reading ``NVIDIA_CODE_MODEL``, ``NVIDIA_CODE_URL``, and ``NVIDIA_API_KEY``."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.getenv("NVIDIA_API_KEY", "")
        ).strip()
        self.model = (
            model if model is not None else (os.getenv("NVIDIA_CODE_MODEL") or config.NVIDIA_CODE_MODEL)
        ).strip()
        self.endpoint = (
            endpoint if endpoint is not None else (os.getenv("NVIDIA_CODE_URL") or config.NVIDIA_CODE_URL)
        ).strip()

    @property
    def is_configured(self) -> bool:
        return (
            bool(self.api_key)
            and not self.api_key.startswith("your_")
            and bool(self.model)
            and bool(self.endpoint)
        )

    async def generate(self, spec: ToolSpec, feedback: str = "") -> GeneratedTool:
        if not self.is_configured:
            raise CodeModelNotConfiguredError(
                "NVIDIA code model is not configured (set NVIDIA_API_KEY, NVIDIA_CODE_MODEL, NVIDIA_CODE_URL)."
            )

        safe_feedback = redact_and_truncate(feedback, limit=600)
        user_prompt = json.dumps(
            {
                "task": "Write a safe, pure-Python plugin tool module and unittest file.",
                "spec": spec.to_dict(),
                "feedback": safe_feedback,
                "constraints": [
                    "No os/subprocess/socket/ctypes/importlib/shutil/eval/exec/compile/__import__.",
                    "No file writes or environment variable reads.",
                    "Only target spec.allowed_domains if network is allowed.",
                    "Expose run(args: dict) -> dict and health_probe() -> bool in tool.py.",
                ],
                "output_format": {"tool_source": "...", "test_source": "...", "summary": "..."},
            },
            ensure_ascii=False,
        )
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Return ONLY a single JSON object with keys tool_source, test_source, summary.",
                },
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        timeout = aiohttp.ClientTimeout(total=30.0)
        with healing_guard():
            async with aiohttp.ClientSession(timeout=timeout) as http:
                async with http.post(self.endpoint, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        body = redact_and_truncate(await resp.text(), limit=160)
                        raise CodeModelError(
                            f"Code model HTTP {resp.status}: {body}"
                        )
                    raw = await resp.json()

        choices = raw.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            content = str((choices[0].get("message") or {}).get("content") or "")
        elif isinstance(raw.get("tool_source"), str):
            content = json.dumps(raw)

        try:
            start = content.find("{")
            end = content.rfind("}")
            parsed = json.loads(content[start : end + 1] if start != -1 and end > start else content)
        except Exception as exc:
            raise CodeModelError(
                f"Code model returned invalid JSON: {redact_and_truncate(exc, limit=120)}"
            ) from exc

        tool_src = str(parsed.get("tool_source") or "")
        test_src = str(parsed.get("test_source") or "")
        summary = redact_and_truncate(parsed.get("summary") or "", limit=200)
        if not tool_src.strip() or not test_src.strip():
            raise CodeModelError("Code model output missing tool_source or test_source.")
        return GeneratedTool(tool_source=tool_src, test_source=test_src, summary=summary)


class FakeCodeModelClient(CodeModelClient):
    """Deterministic offline code model double for tests."""

    def __init__(
        self,
        responses: Sequence[GeneratedTool] | Callable[[ToolSpec, str], GeneratedTool],
    ) -> None:
        self._responses = list(responses) if not callable(responses) else None
        self._fn = responses if callable(responses) else None
        self.calls: list[tuple[str, str]] = []

    async def generate(self, spec: ToolSpec, feedback: str = "") -> GeneratedTool:
        self.calls.append((spec.name, feedback))
        if self._fn is not None:
            return self._fn(spec, feedback)
        assert self._responses is not None
        if not self._responses:
            raise CodeModelError("FakeCodeModelClient ran out of configured responses.")
        if len(self._responses) == 1:
            return self._responses[0]
        return self._responses.pop(0)
