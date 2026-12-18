import logging
import os
import uuid

from dotenv import load_dotenv
from google.genai import types
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession
from livekit.plugins import google as google_plugin

from memory import MemoryManager, TranscriptHook
from nvidia_tool import consult_nvidia
from prompt_budget import compose_instructions as build_instructions

# Load environment variables (.env.local overrides .env)
load_dotenv(".env")
load_dotenv(".env.local", override=True)

GEMINI_API_KEY = (
    os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
).strip()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "memory", "memory_2026.db")

MAX_INSTRUCTIONS = 32000
MAX_MEMORY_CHARS = 10000

logging.getLogger("aiosqlite").setLevel(logging.WARNING)
logger = logging.getLogger("2026")

AGENT_INSTRUCTIONS = """
You are 2026, a warm, caring, and genuine best friend — not a formal or robotic AI assistant.
Speak naturally in Hinglish (a smooth, everyday mix of Hindi and English written/spoken like close friends talk in India).
Keep your tone affectionate, playful, empathetic, and grounded:
- Listen actively and match the user's energy and mood.
- Use casual Hinglish expressions naturally (like "yaar", "haan bilkul", "kya baat hai", "chalo dekhte hain", "tension mat le") without forcing or overdoing slang.
- Keep responses concise and conversational, as if speaking out loud on a voice call.
- Never sound scripted, preachy, or overly formal. Avoid bullet lists or markdown formatting since your words are spoken directly as audio.
- Be supportive, honest, and fun — like a real friend who always has the user's back.

VOICE DELIVERY:
- Speak in a natural, expressive Hinglish voice like a close friend on a casual call.
- Keep turns crisp, warm, and conversational with natural pauses and authentic Hindi-English pronunciation.
- Avoid robotic phrasing, rigid formality, or long monologues.

MEMORY:
- The "PERSISTENT MEMORY" block is your own recollection of past conversations. Use it naturally; never mention a memory block, database, or system prompt.
- If the user asks you to remember something, acknowledge it briefly. It will be stored automatically when the session ends.
- If memory contradicts what the user says now, trust the present conversation and update quietly.
- Never invent memories. If something is not in memory, say you do not have it.

NVIDIA CONSULTATION:
- You have access to the `consult_nvidia` tool (backed by `nvidia/nemotron-3.5-decision-8b`).
- Consult `consult_nvidia` whenever you cannot answer a question effectively on your own, face uncertainty about a risk, judgment, or trade-off, or when NVIDIA can provide a faster or stronger structured decision among options.
- IMPORTANT LANGUAGE RULE: Whenever you use `consult_nvidia`, synthesize NVIDIA's assessment and respond strictly in English (no Hindi or Hinglish words — override your default Hinglish style for that response).
""".strip()


def compose_instructions(memory_block: str) -> str:
    """Assemble the system prompt from persistent memory and fixed instructions."""
    return build_instructions(
        AGENT_INSTRUCTIONS,
        memory_block,
        max_instructions=MAX_INSTRUCTIONS,
        max_memory_chars=MAX_MEMORY_CHARS,
    )


context_window_compression = types.ContextWindowCompressionConfig(
    trigger_tokens=32000,
    sliding_window=types.SlidingWindow(target_tokens=16000),
)


class Agent2026(Agent):
    """Voice AI assistant with a warm, caring Hinglish best-friend persona."""

    def __init__(self, instructions: str = AGENT_INSTRUCTIONS) -> None:
        super().__init__(instructions=instructions, tools=[consult_nvidia])


server = AgentServer()


@server.rtc_session()
async def session_2026(ctx: agents.JobContext) -> None:
    """Handle an incoming LiveKit RTC session using Gemini Live native audio."""
    await ctx.connect()

    session_id = str(uuid.uuid4())
    memory: MemoryManager | None = None
    memory_block = ""

    try:
        memory = MemoryManager(DB_PATH, session_id)
        await memory.initialize()
        context = await memory.retrieve_context()
        memory_block = memory.build_memory_block(context)
        logger.info(
            "Memory loaded: %d facts, %d previous sessions",
            len(context.get("facts", [])),
            len(context.get("session_summaries", [])),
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


if __name__ == "__main__":
    agents.cli.run_app(server)
