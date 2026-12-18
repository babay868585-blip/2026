"""LiveKit agent runtime for the 2026 voice assistant."""

from __future__ import annotations

import logging
import uuid

from google.genai import types
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession
from livekit.plugins import google as google_plugin

from .config import DB_PATH, GEMINI_API_KEY
from .instructions import AGENT_INSTRUCTIONS, compose_instructions
from .memory import MemoryManager, TranscriptHook
from .tools import consult_nvidia, github

logging.getLogger("aiosqlite").setLevel(logging.WARNING)
logger = logging.getLogger("2026")

context_window_compression = types.ContextWindowCompressionConfig(
    trigger_tokens=32000,
    sliding_window=types.SlidingWindow(target_tokens=16000),
)


class Agent2026(Agent):
    """Voice AI assistant with a warm, caring Hinglish best-friend persona."""

    def __init__(self, instructions: str = AGENT_INSTRUCTIONS) -> None:
        super().__init__(instructions=instructions, tools=[consult_nvidia, github])


server = AgentServer()


@server.rtc_session()
async def session_2026(ctx: agents.JobContext) -> None:
    """Handle an incoming LiveKit RTC session using Gemini Live native audio."""
    await ctx.connect()

    session_id = str(uuid.uuid4())
    memory: MemoryManager | None = None
    memory_block = ""

    try:
        memory = MemoryManager(str(DB_PATH), session_id)
        await memory.initialize()
        context = await memory.retrieve_context()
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
        logger.warning("Memory unavailable — running without it: %s", e)
        if memory is not None:
            await memory.close()
        memory = None
        memory_block = ""

    instructions = compose_instructions(memory_block)

    session = AgentSession(
        llm=google_plugin.realtime.RealtimeModel(
            model="gemini-3.1-flash-live-preview",
            api_key=GEMINI_API_KEY,
            voice="Kore",
            temperature=0.9,
            thinking_config=types.ThinkingConfig(include_thoughts=False),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            context_window_compression=context_window_compression,
        ),
    )

    if memory is not None:
        TranscriptHook(session, memory).attach()

    async def _on_shutdown(reason: str) -> None:
        if memory is None:
            return
        logger.info(
            "Session %s ended (%s) — consolidating memory", session_id[:8], reason
        )
        try:
            await memory.drain_pending()
            await memory.consolidate_session()
        except Exception as e:
            logger.warning("Memory consolidation failed: %s", e)
        finally:
            await memory.close()

    ctx.add_shutdown_callback(_on_shutdown)

    await session.start(
        room=ctx.room,
        agent=Agent2026(instructions=instructions),
    )

    await session.generate_reply(
        instructions=(
            "Give a warm, casual greeting in Hinglish like a best friend picking up a call, "
            "and ask how they are doing today."
        )
    )


def main() -> None:
    """Run the LiveKit agent CLI."""
    agents.cli.run_app(server)


if __name__ == "__main__":
    main()
