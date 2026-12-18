"""Path A default: generic pre-written ``http_get_json`` plugin template & executor."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional
from urllib.parse import quote_plus, urlencode, urlparse

import aiohttp

from ..healing import BypassHealing, heal, redact_and_truncate
from .spec import SpecValidationError, ToolSpec, normalize_domain

MAX_RESPONSE_BYTES = 128_000


def _extract_dotted_field(payload: Any, path: str) -> Any:
    current = payload
    for part in path.split("."):
        if isinstance(current, dict):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, list):
            try:
                idx = int(part)
                current = current[idx]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return current


def build_target_url(spec_dict: dict[str, Any], args: dict[str, Any]) -> str:
    """Construct and strictly validate an HTTPS GET URL against ``allowed_domains``."""
    tpl = dict(spec_dict.get("template_config") or {})
    allowed = [normalize_domain(d) for d in (spec_dict.get("allowed_domains") or [])]
    if not allowed:
        raise SpecValidationError("http_get_json tool requires at least one allowed_domain.")

    raw_template = str(tpl.get("url_template") or "").strip()
    if not raw_template:
        raw_template = f"https://{allowed[0]}/"

    # Substitute any {param} placeholders safely using URL-encoding.
    url = raw_template
    for key, val in args.items():
        token = "{" + str(key) + "}"
        if token in url:
            url = url.replace(token, quote_plus(str(val)))

    parsed = urlparse(url)
    if parsed.scheme not in {"https", "http"}:
        raise ValueError(f"Unsupported URL scheme '{parsed.scheme}'.")
    host = (parsed.hostname or "").lower()
    if host not in allowed:
        raise ValueError(f"Domain '{host}' is not in allowed_domains {allowed}.")

    query_keys = list(tpl.get("query_params") or [])
    extra_qs = {k: str(args[k]) for k in query_keys if k in args and args[k] is not None}
    if extra_qs:
        sep = "&" if parsed.query else "?"
        url = f"{url}{sep}{urlencode(extra_qs)}"
    return url


async def execute_http_get_json(
    spec_dict: dict[str, Any],
    args: Optional[dict[str, Any]] = None,
    *,
    http_get: Optional[Callable[[str], Any]] = None,
    use_healing: bool = True,
) -> dict[str, Any]:
    """Execute a Path A ``http_get_json`` tool safely using generic code only."""
    safe_args = dict(args or {})
    url = build_target_url(spec_dict, safe_args)
    tpl = dict(spec_dict.get("template_config") or {})
    extract_fields = list(tpl.get("extract_fields") or [])

    async def _fetch_once() -> Any:
        if http_get is not None:
            res = http_get(url)
            if hasattr(res, "__await__"):
                res = await res
            return res
        timeout = aiohttp.ClientTimeout(total=15.0)
        async with aiohttp.ClientSession(timeout=timeout) as http:
            async with http.get(url, allow_redirects=False) as resp:
                if resp.status in {403, 404, 422}:
                    raise BypassHealing(
                        RuntimeError(f"HTTP {resp.status} for plugin request")
                    )
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status} for plugin request")
                raw_bytes = await resp.content.read(MAX_RESPONSE_BYTES)
                return json.loads(raw_bytes.decode("utf-8", errors="replace"))

    if use_healing and http_get is None:
        async def _probe() -> bool:
            try:
                await _fetch_once()
                return True
            except BypassHealing:
                return True
            except Exception:
                return False

        payload = await heal(f"plugin:{spec_dict.get('name', 'http_get')}", _fetch_once, _probe)
    else:
        payload = await _fetch_once()

    if not extract_fields:
        return {"url": url, "data": payload}

    extracted = {
        field_path: _extract_dotted_field(payload, field_path)
        for field_path in extract_fields
    }
    return {"url": url, "data": extracted}


def build_template_plugin_files(spec: ToolSpec) -> dict[str, str]:
    """Produce deterministic declarative ``spec.json``, ``tool.py``, and tests for Path A."""
    spec_json = json.dumps(spec.to_dict(), indent=2, ensure_ascii=False) + "\n"
    tool_py = f'''"""Auto-generated declarative Path A wrapper for '{spec.name}' (no custom logic)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from assistant_2026.tool_builder.templates import build_target_url, execute_http_get_json

SPEC_PATH = Path(__file__).with_name("spec.json")


def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


async def run(args: Optional[dict[str, Any]] = None, *, http_get=None) -> dict[str, Any]:
    spec_dict = load_spec()
    return await execute_http_get_json(
        spec_dict,
        args or {{}},
        http_get=http_get,
        use_healing=(http_get is None),
    )


def smoke_test() -> bool:
    spec_dict = load_spec()
    url = build_target_url(spec_dict, {{}})
    return url.startswith("http")
'''
    test_py = f'''"""Isolated offline tests for Path A plugin '{spec.name}'."""

from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path

from assistant_2026.tool_builder.templates import build_target_url, execute_http_get_json


class PluginPathATests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = json.loads(
            (Path(__file__).resolve().parents[1] / "spec.json").read_text(encoding="utf-8")
        )

    def test_url_matches_allowed_domain(self) -> None:
        url = build_target_url(self.spec, {{}})
        self.assertTrue(url.startswith("http"))

    def test_execute_extracts_payload(self) -> None:
        async def _fake_get(_url: str) -> dict:
            return {{"status": "ok", "value": 42}}

        out = asyncio.run(execute_http_get_json(self.spec, {{}}, http_get=_fake_get, use_healing=False))
        self.assertIn("data", out)
'''
    return {
        "spec.json": spec_json,
        "tool.py": tool_py,
        "tests/test_tool.py": test_py,
    }
