"""System-prompt budgeting.

The core personality and rules are fixed and must never be truncated. Persistent
memory is optional context, so when the prompt is too large the memory block is
trimmed instead. Keeping this pure (no logging setup, no dotenv) makes it safe
to import from tests.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("2026.memory")


def _trim_block(block: str, max_chars: int, label: str) -> str:
    if not block or len(block) <= max_chars:
        return block
    if max_chars <= 0:
        return ""
    trimmed = block[:max_chars].rsplit("\n", 1)[0]
    if not trimmed:
        trimmed = block[:max_chars]
    result = f"{trimmed}\n[...{label} trimmed to fit the prompt budget]"
    logger.warning("%s block trimmed to %d chars", label.capitalize(), len(result))
    return result


def compose_instructions(
    policy: str,
    memory_block: str,
    *,
    max_instructions: int,
    max_memory_chars: int,
    map_block: str = "",
    max_map_chars: int = 4000,
) -> str:
    """Return ``memory + map + policy`` within ``max_instructions``.

    Raises ``RuntimeError`` if the policy alone does not fit, rather than
    silently deleting rules.
    """
    mem = _trim_block(memory_block, max_memory_chars, "memory") if memory_block else ""
    pmap = _trim_block(map_block, max_map_chars, "project map") if map_block else ""

    def _assemble(m: str, p: str) -> str:
        parts = [part for part in (m, p, policy) if part]
        return "\n\n".join(parts)

    instructions = _assemble(mem, pmap)

    if len(instructions) > max_instructions:
        # Last resort: trim optional context blocks (map first, then memory), never policy.
        overflow = len(instructions) - max_instructions
        if pmap:
            keep_map = max(0, len(pmap) - overflow - 48)
            pmap = (
                pmap[:keep_map].rsplit("\n", 1)[0] + "\n[...map trimmed]"
                if keep_map > 32
                else ""
            )
            instructions = _assemble(mem, pmap)

        if len(instructions) > max_instructions and mem:
            overflow = len(instructions) - max_instructions
            keep_mem = max(0, len(mem) - overflow - 48)
            mem = (
                mem[:keep_mem].rsplit("\n", 1)[0] + "\n[...memory trimmed]"
                if keep_mem > 32
                else ""
            )
            instructions = _assemble(mem, pmap)
            logger.warning(
                "Instructions trimmed by memory only (%d chars)", len(instructions)
            )

        if len(instructions) > max_instructions:
            raise RuntimeError(
                "The system policy alone exceeds the prompt budget; "
                "raise the cap instead of truncating policy."
            )

    return instructions
