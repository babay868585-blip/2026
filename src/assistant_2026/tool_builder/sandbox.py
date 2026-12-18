"""Subprocess sandbox execution for untrusted/candidate plugin tools.

Note: Subprocess isolation with empty env, clean tempdir, closed file descriptors,
and POSIX rlimits is process isolation only — it is NOT a full container or VM
security boundary. Pass ``docker_runner`` / ``use_docker=True`` when container
isolation is required and available.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional

from .. import config
from ..healing import redact_and_truncate
from ..logging_setup import log_command_output

logger = logging.getLogger("2026.tool_builder.sandbox")

MAX_CAPTURE_BYTES = 32_768
MAX_LOG_CHARS = 200


@dataclass(frozen=True)
class SandboxResult:
    """Result of executing a candidate plugin test, smoke test, or probe."""

    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str = ""


def _posix_resource_limits() -> None:
    """Apply conservative POSIX CPU, address space, file-size, and FD limits."""
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    except Exception:
        pass


def _copy_plugin_files(target_dir: Path, files: Mapping[str, str]) -> None:
    for rel, content in files.items():
        clean_rel = Path(rel)
        if clean_rel.is_absolute() or ".." in clean_rel.parts:
            raise ValueError(f"Unsafe sandbox relative path: {rel}")
        dest = (target_dir / clean_rel).resolve()
        if not dest.is_relative_to(target_dir.resolve()):
            raise ValueError(f"Sandbox path escaped workspace: {rel}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


async def run_in_sandbox(
    files: Mapping[str, str],
    python_code: Optional[str] = None,
    *,
    unittest_discover: bool = False,
    timeout_s: Optional[float] = None,
    include_src_path: bool = False,
    use_docker: bool = False,
    docker_image: str = "python:3.11-slim",
    docker_runner: Optional[Callable[[list[str], Path, float], Awaitable[SandboxResult]]] = None,
) -> SandboxResult:
    """Run Python *python_code* or unittest discovery in an isolated subprocess."""
    limit_s = float(
        timeout_s if timeout_s is not None else config.TOOL_BUILDER_SANDBOX_TIMEOUT
    )

    with tempfile.TemporaryDirectory(prefix="2026-tool-sandbox-") as tmp:
        workdir = Path(tmp)
        _copy_plugin_files(workdir, files)

        if unittest_discover:
            args = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
        else:
            assert python_code is not None
            args = [sys.executable, "-c", python_code]

        if use_docker:
            if docker_runner is not None:
                return await docker_runner(args, workdir, limit_s)
            docker_bin = shutil.which("docker")
            if docker_bin:
                container_cmd = [
                    docker_bin,
                    "run",
                    "--rm",
                    "--network=none",
                    "--memory=256m",
                    "--cpus=1",
                    "-v",
                    f"{workdir}:/workspace:ro",
                    "-w",
                    "/workspace",
                    docker_image,
                    *args[1:],
                ]
                args = container_cmd

        # Strictly minimal environment: NEVER inherit API keys, tokens, or .env.
        clean_env: dict[str, str] = {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "ASSISTANT_2026_SKIP_DOTENV": "1",
        }
        if include_src_path:
            clean_env["PYTHONPATH"] = str(config.PROJECT_ROOT / "src")

        t0 = time.monotonic()
        preexec = _posix_resource_limits if (os.name == "posix" and not use_docker) else None
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(workdir),
            env=clean_env,
            close_fds=True,
            preexec_fn=preexec,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=limit_s)
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.communicate()
            except Exception:
                pass
            log_command_output(
                "sandbox",
                "unittest" if unittest_discover else "python -c",
                ok=False,
                exit_code=-1,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                error=f"Sandbox timed out after {limit_s:.1f}s",
            )
            return SandboxResult(
                ok=False,
                returncode=-1,
                stdout="",
                stderr="",
                timed_out=True,
                error=f"Sandbox timed out after {limit_s:.1f}s",
            )

        stdout = redact_and_truncate(
            out_b[:MAX_CAPTURE_BYTES].decode("utf-8", errors="replace"),
            limit=2000,
        )
        stderr = redact_and_truncate(
            err_b[:MAX_CAPTURE_BYTES].decode("utf-8", errors="replace"),
            limit=2000,
        )
        rc = proc.returncode if proc.returncode is not None else -1
        log_command_output(
            "sandbox",
            "unittest" if unittest_discover else "python -c",
            ok=(rc == 0),
            exit_code=rc,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            output=stdout or stderr,
            error=stderr or stdout,
        )
        return SandboxResult(
            ok=(rc == 0),
            returncode=rc,
            stdout=stdout,
            stderr=stderr,
            timed_out=False,
            error="" if rc == 0 else redact_and_truncate(stderr or stdout or f"exit {rc}", limit=MAX_LOG_CHARS),
        )


async def run_sandbox_tests(
    files: Mapping[str, str],
    *,
    timeout_s: Optional[float] = None,
    include_src_path: bool = False,
) -> SandboxResult:
    """Run ``tests/`` unittest suite inside the isolated sandbox."""
    return await run_in_sandbox(
        files,
        unittest_discover=True,
        timeout_s=timeout_s,
        include_src_path=include_src_path,
    )


async def run_sandbox_smoke(
    files: Mapping[str, str],
    *,
    timeout_s: Optional[float] = None,
    include_src_path: bool = False,
) -> SandboxResult:
    """Import ``tool`` in the isolated sandbox and execute a smoke check."""
    script = (
        "import inspect, asyncio, tool\n"
        "if hasattr(tool, 'smoke_test'):\n"
        "    res = tool.smoke_test()\n"
        "    if inspect.isawaitable(res): res = asyncio.run(res)\n"
        "    assert res, 'smoke_test() returned falsy'\n"
        "elif hasattr(tool, 'health_probe'):\n"
        "    res = tool.health_probe()\n"
        "    if inspect.isawaitable(res): res = asyncio.run(res)\n"
        "    assert res, 'health_probe() returned falsy'\n"
        "elif hasattr(tool, 'run'):\n"
        "    assert callable(tool.run)\n"
        "else:\n"
        "    raise RuntimeError('tool.py must define run/smoke_test/health_probe')\n"
        "print('SMOKE_OK')\n"
    )
    return await run_in_sandbox(
        files,
        python_code=script,
        timeout_s=timeout_s,
        include_src_path=include_src_path,
    )


async def run_plugin_probe(
    files: Mapping[str, str],
    *,
    timeout_s: Optional[float] = None,
    include_src_path: bool = False,
) -> bool:
    """Execute a lightweight health probe inside the sandbox."""
    res = await run_sandbox_smoke(
        files,
        timeout_s=timeout_s,
        include_src_path=include_src_path,
    )
    return res.ok


async def run_plugin_call_in_sandbox(
    files: Mapping[str, str],
    args: Optional[dict[str, Any]] = None,
    *,
    timeout_s: Optional[float] = None,
    include_src_path: bool = False,
) -> dict[str, Any]:
    """Execute ``tool.run(args)`` inside a clean subprocess sandbox."""
    encoded = json.dumps(args or {}, ensure_ascii=False)
    script = (
        "import asyncio, inspect, json, tool\n"
        f"args = json.loads({encoded!r})\n"
        "res = tool.run(args)\n"
        "if inspect.isawaitable(res): res = asyncio.run(res)\n"
        "print(json.dumps(res, ensure_ascii=False, default=str))\n"
    )
    res = await run_in_sandbox(
        files,
        python_code=script,
        timeout_s=timeout_s,
        include_src_path=include_src_path,
    )
    if not res.ok:
        raise RuntimeError(res.error or "Plugin sandbox execution failed")
    try:
        return json.loads(res.stdout)
    except Exception:
        return {"output": res.stdout}
