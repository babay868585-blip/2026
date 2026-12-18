"""On-demand NVIDIA SystemOne decision tool for Gemini (2026)."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import aiohttp
from livekit.agents import llm

logger = logging.getLogger("2026.nvidia")

DEFAULT_NVIDIA_URL = "https://integrate.api.nvidia.com/v1/systemone"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-decision-8b"


class NvidiaClient:
    """Async client for NVIDIA SystemOne (nvidia/nemotron-3.5-decision-8b)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.getenv("NVIDIA_API_KEY", "")
        ).strip()
        self.model = (
            model
            if model is not None
            else (os.getenv("NVIDIA_MODEL") or DEFAULT_NVIDIA_MODEL)
        ).strip()
        self.endpoint = (
            endpoint
            if endpoint is not None
            else (os.getenv("NVIDIA_SYSTEMONE_URL") or DEFAULT_NVIDIA_URL)
        ).strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key) and not self.api_key.startswith("your_")

    async def query(
        self,
        state: str,
        question: str,
        *,
        options: Optional[list[str]] = None,
        true_criteria: str = "",
        false_criteria: str = "",
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        """Query NVIDIA SystemOne with a binary (`noul`) or multi-option (`choice`) question."""
        if not self.is_configured:
            return {"error": "NVIDIA_API_KEY is not configured."}

        clean_options = [opt.strip() for opt in (options or []) if opt and opt.strip()]
        option_map: dict[str, str] = {}

        if len(clean_options) >= 2:
            criteria = {}
            for idx, opt in enumerate(clean_options, start=1):
                key = f"option_{idx}"
                option_map[key] = opt
                criteria[key] = opt
            q_spec: dict[str, Any] = {
                "type": "choice",
                "instructions": question.strip(),
                "criteria": criteria,
            }
        else:
            q_spec = {
                "type": "noul",
                "instructions": question.strip(),
            }
            if true_criteria.strip() or false_criteria.strip():
                q_spec["criteria"] = {
                    "true": true_criteria.strip()
                    or "Yes, true, safe, or recommended given the state.",
                    "false": false_criteria.strip()
                    or "No, false, unsafe, or not recommended given the state.",
                }

        payload = {
            "model": self.model,
            "state": state.strip(),
            "questions": {"decision": q_spec},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            client_timeout = aiohttp.ClientTimeout(total=timeout)
            async with aiohttp.ClientSession(timeout=client_timeout) as http:
                async with http.post(
                    self.endpoint, json=payload, headers=headers
                ) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        logger.warning(
                            "NVIDIA SystemOne returned HTTP %d: %s",
                            resp.status,
                            body[:200],
                        )
                        return {
                            "error": f"NVIDIA API returned HTTP {resp.status}: {body[:160]}"
                        }
                    raw = await resp.json()
        except Exception as e:
            logger.warning("NVIDIA SystemOne request failed: %s", e)
            return {"error": f"NVIDIA API request failed: {e}"}

        answer = (raw.get("answers") or {}).get("decision") or {}
        probs = answer.get("probabilities") or {}
        q_type = answer.get("type", q_spec["type"])

        if q_type == "choice":
            raw_choice = answer.get("choice", "")
            verdict = option_map.get(raw_choice, raw_choice)
            mapped_probs = {
                option_map.get(k, k): round(float(v), 4) for k, v in probs.items()
            }
        else:
            yes_p = float(probs.get("yes", answer.get("noul", 0.0)))
            no_p = float(probs.get("no", 1.0 - yes_p))
            verdict = "yes" if yes_p >= no_p else "no"
            mapped_probs = {"yes": round(yes_p, 4), "no": round(no_p, 4)}

        confidence = float(answer.get("confidence", max(mapped_probs.values(), default=0.0)))
        return {
            "id": raw.get("id", ""),
            "model": raw.get("model", self.model),
            "type": q_type,
            "verdict": verdict,
            "confidence": round(confidence, 4),
            "probabilities": mapped_probs,
        }


def format_nvidia_result(result: dict[str, Any]) -> str:
    """Format an NVIDIA decision result cleanly for Gemini synthesis."""
    if "error" in result:
        return (
            f"NVIDIA consultation unavailable ({result['error']}). "
            "Answer the user directly using your best judgment in English."
        )

    probs_str = ", ".join(
        f"{label}: {prob:.1%}" for label, prob in result.get("probabilities", {}).items()
    )
    return (
        f"NVIDIA ({result.get('model', DEFAULT_NVIDIA_MODEL)}) assessment:\n"
        f"- Decision type: {result.get('type')}\n"
        f"- Recommended verdict: {result.get('verdict')} "
        f"(confidence: {result.get('confidence', 0.0):.1%})\n"
        f"- Probabilities: {probs_str}\n"
        "IMPORTANT: Synthesize this NVIDIA result with the user's context and respond "
        "strictly in English (do not use Hindi or Hinglish in this response)."
    )


@llm.function_tool(
    name="consult_nvidia",
    description=(
        "Consult NVIDIA's fast decision model (nvidia/nemotron-3.5-decision-8b) when you "
        "cannot answer a question effectively on your own, are uncertain about a judgment, "
        "risk, or trade-off, or when comparing options where NVIDIA can give a faster or "
        "better structured verdict. After calling this tool, synthesize the result and "
        "respond to the user in English."
    ),
)
async def consult_nvidia(
    state: str,
    question: str,
    options: Optional[list[str]] = None,
    true_criteria: str = "",
    false_criteria: str = "",
) -> str:
    """Consult NVIDIA SystemOne on demand for structured decisions or option ranking.

    Args:
        state: Relevant context, facts, or the user's question/scenario to evaluate.
        question: Specific yes/no decision or choice question for NVIDIA to evaluate.
        options: Optional list of 2 or more candidate options to choose between. Leave empty for yes/no evaluation.
        true_criteria: Optional description of when the answer should be yes/true (for yes/no questions).
        false_criteria: Optional description of when the answer should be no/false (for yes/no questions).
    """
    client = NvidiaClient()
    result = await client.query(
        state=state,
        question=question,
        options=options,
        true_criteria=true_criteria,
        false_criteria=false_criteria,
    )
    logger.info(
        "NVIDIA tool consulted: verdict=%s confidence=%s",
        result.get("verdict", result.get("error")),
        result.get("confidence"),
    )
    return format_nvidia_result(result)
