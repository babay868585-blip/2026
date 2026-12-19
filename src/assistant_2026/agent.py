"""LiveKit agent runtime for the 2026 voice assistant."""

from __future__ import annotations

import asyncio
from datetime import datetime
import logging
import uuid
from typing import Any, Sequence

from google.genai import types
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession
from livekit.plugins import google as google_plugin

from . import config
from .healing import (
    HealingRuntime,
    IntegrationDown,
    heal,
    probe_gemini,
    probe_memory,
    redact_and_truncate,
    set_active_runtime,
    watchdog,
)
from .fs.project_map import ProjectMap
from .instructions import AGENT_INSTRUCTIONS, compose_instructions
from .logging_setup import close_logging, configure_logging
from .memory import MemoryManager, TranscriptHook
from .tool_builder.loader import load_approved_plugins, quarantine_plugin_job
from .tool_builder.notify import ToolNotifier
from .tools import (
    confirm_tool_spec,
    consult_nvidia,
    files,
    github,
    list_tools,
    request_new_tool,
    system_health,
    tool_job_status,
    web,
)
from .tools.files import pop_pending_fs_notices, set_runtime_project_map
from .tools.tool_builder_tools import cancel_pending_build_tasks

logging.getLogger("aiosqlite").setLevel(logging.WARNING)
logger = logging.getLogger("2026")

context_window_compression = types.ContextWindowCompressionConfig(
    trigger_tokens=32000,
    sliding_window=types.SlidingWindow(target_tokens=16000),
)


class Agent2026(Agent):
    """Voice AI assistant with a warm, caring Hinglish best-friend persona."""

    def __init__(
        self,
        instructions: str = AGENT_INSTRUCTIONS,
        extra_tools: Sequence[Any] = (),
    ) -> None:
        base_tools = [
            consult_nvidia,
            github,
            files,
            web,
            system_health,
            request_new_tool,
            confirm_tool_spec,
            tool_job_status,
            list_tools,
        ]
        super().__init__(instructions=instructions, tools=[*base_tools, *extra_tools])

    def remove_tool(self, name: str) -> None:
        """Remove a quarantined plugin tool from the local agent tool registry."""
        tools_list = getattr(self, "_tools", None)
        if isinstance(tools_list, list):
            self._tools = [
                t
                for t in tools_list
                if getattr(getattr(t, "info", None), "name", None) != name
            ]


server = AgentServer()


@server.rtc_session()
async def session_2026(ctx: agents.JobContext) -> None:
    """Handle an incoming LiveKit RTC session using Gemini Live native audio."""
    configure_logging()
    await ctx.connect()

    session_id = str(uuid.uuid4())
    memory: MemoryManager | None = None
    memory_block = ""
    async def _reconnect_livekit() -> None:
        if getattr(ctx, "room", None) is not None and callable(
            getattr(ctx.room, "disconnect", None)
        ):
            try:
                await ctx.room.disconnect()
            except Exception:
                pass
        await ctx.connect()

    agent_ref: list[Agent2026] = []
    plugin_probes: dict[str, Any] = {}
    notifier = ToolNotifier()

    async def _on_quarantine_plugin(plugin_name: str, reason: str) -> None:
        job = quarantine_plugin_job(plugin_name, reason=reason)
        plugin_probes.pop(f"plugin:{plugin_name}", None)
        if agent_ref:
            agent_ref[0].remove_tool(plugin_name)
        if job is not None:
            await notifier.notify(job, runtime=healing_runtime)

    healing_runtime = HealingRuntime(
        room=ctx.room,
        reconnect_callback=_reconnect_livekit,
        quarantine_callback=_on_quarantine_plugin,
    )
    set_active_runtime(healing_runtime)
    watchdog_task: asyncio.Task[None] | None = None

    try:
        memory = MemoryManager(str(config.DB_PATH), session_id)
        await memory.initialize()
        healing_runtime.memory = memory
        context = await heal(
            "memory",
            memory.retrieve_context,
            lambda: probe_memory(memory),
            report=healing_runtime.report,
            actions=healing_runtime.build_actions(),
            max_attempts=config.HEAL_MAX_ATTEMPTS,
            budget_s=config.HEAL_BUDGET_SECONDS,
        )
        memory_block = memory.build_memory_block(context)
        graph_stats = context.get("graph_stats") or {}
        logger.info(
            "Memory loaded: %d facts, %d previous sessions, %d graph nodes / %d edges",
            len(context.get("facts", [])),
            len(context.get("session_summaries", [])),
            graph_stats.get("nodes", 0),
            graph_stats.get("edges", 0),
        )
    except Exception as e:
        logger.warning(
            "Memory unavailable — running without it: %s",
            redact_and_truncate(e, limit=200),
        )
        if memory is not None:
            await memory.close()
        memory = None
        healing_runtime.memory = None
        memory_block = ""

    map_block = ""
    if config.FS_ENABLED:
        try:
            pmap = ProjectMap().rebuild()
            set_runtime_project_map(pmap)
            map_block = pmap.render_compact_prompt_block()
        except Exception as e:
            logger.warning(
                "Project map rebuild failed: %s",
                redact_and_truncate(e, limit=200),
            )

    instructions = compose_instructions(memory_block, map_block=map_block)
    now_local = datetime.now().astimezone().strftime("%A, %Y-%m-%d %H:%M %Z")
    instructions = f"Current local date and time: {now_local}.\n\n{instructions}"

    # Note: a live Gemini Realtime session cannot rotate its API key mid-session without restarting.
    session = AgentSession(
        llm=google_plugin.realtime.RealtimeModel(
            model="gemini-3.1-flash-live-preview",
            api_key=config.GEMINI_API_KEY,
            voice="Kore",
            temperature=0.9,
            thinking_config=types.ThinkingConfig(include_thoughts=False),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            context_window_compression=context_window_compression,
        ),
    )
    healing_runtime.session = session

    if memory is not None:
        TranscriptHook(session, memory).attach()

    async def _on_shutdown(reason: str) -> None:
        if watchdog_task is not None and not watchdog_task.done():
            watchdog_task.cancel()
            try:
                await watchdog_task
            except asyncio.CancelledError:
                pass
        await cancel_pending_build_tasks()
        set_active_runtime(None)
        await healing_runtime.close()

        try:
            if memory is None:
                return
            logger.info(
                "Session %s ended (%s) — consolidating memory", session_id[:8], reason
            )
            try:
                await memory.drain_pending()
                await memory.consolidate_session()
            except Exception as e:
                logger.warning(
                    "Memory consolidation failed: %s",
                    redact_and_truncate(e, limit=200),
                )
            finally:
                await memory.close()
        finally:
            close_logging()

    ctx.add_shutdown_callback(_on_shutdown)

    plugin_tools: list[Any] = []
    if config.TOOL_BUILDER_ENABLED:
        loaded_plugins, quarantined_plugins = await load_approved_plugins(
            notifier=notifier
        )
        plugin_tools = [p.tool for p in loaded_plugins]
        for p in loaded_plugins:
            plugin_probes[f"plugin:{p.name}"] = p.probe
        if quarantined_plugins:
            logger.warning(
                "Quarantined %d plugin(s) during startup checks.",
                len(quarantined_plugins),
            )

    agent = Agent2026(instructions=instructions, extra_tools=plugin_tools)
    agent_ref.append(agent)

    await session.start(
        room=ctx.room,
        agent=agent,
    )

    watchdog_task = asyncio.create_task(
        watchdog(
            extra_probes=plugin_probes,
            runtime=healing_runtime,
            interval_s=config.HEAL_WATCHDOG_INTERVAL,
        ),
        name="2026-healing-watchdog",
    )

    pending_notes = notifier.pop_pending_notifications() if config.TOOL_BUILDER_ENABLED else []
    fs_notices = pop_pending_fs_notices() if config.FS_ENABLED else []
    note_hint = ""
    combined_notices = pending_notes[-3:] + fs_notices[-3:]
    if combined_notices:
        summary_lines = "; ".join(
            redact_and_truncate(item.get("message") or "", limit=100)
            for item in combined_notices
        )
        note_hint = f" Also briefly mention these recent updates: {summary_lines}."

    try:
        await heal(
            "gemini",
            lambda: session.generate_reply(
                instructions=(
                    "Give a warm, casual greeting in Hinglish like a best friend picking up a call, "
                    "and ask how they are doing today." + note_hint
                )
            ),
            probe_gemini,
            report=healing_runtime.report,
            actions=healing_runtime.build_actions(),
            max_attempts=config.HEAL_MAX_ATTEMPTS,
            budget_s=config.HEAL_BUDGET_SECONDS,
        )
    except IntegrationDown as e:
        logger.warning("Initial Gemini greeting failed: %s", redact_and_truncate(e, limit=200))


def main() -> None:
    """Run the LiveKit agent CLI."""
    configure_logging()
    agents.cli.run_app(server)


if __name__ == "__main__":
    main()
