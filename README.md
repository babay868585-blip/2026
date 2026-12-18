# 2026 Voice AI Assistant

A personal AI assistant and "best friend" built with LiveKit Agents and Google's Gemini Multimodal Live API. It supports real-time, direct audio-to-audio conversations with built-in Voice Activity Detection (VAD), interruption support, persistent memory, and a warm, caring Hinglish (Hindi-English mix) personality.

## Project layout

```text
2026/
├── main.py                       # Development entry point (python main.py ...)
├── pyproject.toml                # Package metadata and dependencies
├── requirements.txt              # Editable install shim for pip workflows
├── data/                         # Runtime SQLite DB and model weights (gitignored)
├── src/
│   └── assistant_2026/
│       ├── __main__.py           # python -m assistant_2026
│       ├── agent.py              # LiveKit session, agent, and CLI entry point
│       ├── config.py             # Environment loading and runtime paths
│       ├── instructions.py       # Persona and system-prompt composition
│       ├── prompt_budget.py      # Prompt trimming logic
│       ├── memory/
│       │   ├── manager.py        # Capture, consolidation, retrieval
│       │   ├── graph_gnn.py      # MixHop + N-GCN relational memory engine
│       │   ├── permanent.py      # Code-backed permanent memory
│       │   └── transcript_hook.py
│       └── tools/
│           ├── github.py         # Full GitHub account & project-push tool
│           └── nvidia.py         # NVIDIA SystemOne decision tool
└── tests/
    ├── test_memory.py
    ├── test_mixhop_memory.py
    └── test_nvidia_tool.py
```

## Setup

1. **Create and activate a virtual environment** (Python >= 3.10):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install the project in editable mode**:
   ```bash
   pip install -r requirements.txt
   ```
   `requirements.txt` installs the project from `pyproject.toml`, so the package is available to `python -m assistant_2026` and the test suite.

3. **Configure API keys**:
   Create `.env.local` from the template (it overrides `.env` and is gitignored):
   ```bash
   cp .env.example .env.local
   ```
   Then fill in:
   - `GEMINI_API_KEY`: From [Google AI Studio](https://aistudio.google.com/)
   - `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`: From [LiveKit Cloud](https://cloud.livekit.io/)
   - `NVIDIA_API_KEY`: From [NVIDIA](https://build.nvidia.com/) for the optional decision tool
   - `GITHUB_TOKEN`: GitHub Personal Access Token for the `github` tool (account management & `push_project`)

   **Alternative Setup (LiveKit CLI):**
   You can authenticate and populate `.env.local` using the LiveKit CLI (`lk cloud auth` and `lk app env`).

4. **Start the agent**:
   - **Console mode** (local terminal audio):
     ```bash
     python main.py console
     ```
     or, after installation:
     ```bash
     python -m assistant_2026 console
     ```
   - **Dev mode** (connects to LiveKit Cloud for testing):
     ```bash
     python main.py dev
     ```

## Testing

Run the hermetic unit tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

To test the live voice flow, run `python main.py dev`, open the [LiveKit Agents Playground](https://agents-playground.livekit.io/), connect to your LiveKit Cloud project, and start speaking in English, Hindi, or Hinglish.

## Model Notes

Currently configured with `gemini-3.1-flash-live-preview` (voice `"Kore"`) for live audio-to-audio conversation, with on-demand access to NVIDIA's `nvidia/nemotron-3.5-decision-8b` (`/v1/systemone`) via the `consult_nvidia` function tool when Gemini needs structured decision support or option evaluation, synthesizing the result in English.

## Persistent Memory

Conversation turns are captured live during each session via `TranscriptHook` into SQLite (`data/memory_2026.db`, gitignored) and consolidated on session shutdown into semantic facts, session summaries, learned workflows, preference rules, and a relational knowledge graph (`memory_nodes` / `memory_edges`) using Gemini Flash (with local regex fallback when offline). On subsequent sessions, `MemoryManager` runs an inductive PyTorch / PyG **MixHop + N-GCN** engine (`src/assistant_2026/memory/graph_gnn.py`) over the relational graph to score multi-hop facts and associative insights within the system prompt budget (`prompt_budget.py`).

Runtime paths can be overridden with `MEMORY_DATA_DIR` or `MEMORY_DB_PATH`.

## Self-healing loop

Idempotent integration calls (`gemini`, `nvidia`, `github` read-only `GET`, `memory` reads) and background `livekit` / service health checks run through `src/assistant_2026/healing.py`:

1. **Report**: First failure logs the redacted error (max 200 chars), writes to `MemoryManager.record_failure`, and briefly notifies the user once via Gemini (falling back to console logs if Gemini itself is down).
2. **Diagnose**: NVIDIA SystemOne selects one deterministic remediation key from the safe whitelist (`retry_backoff`, `reload_env`, `reset_http_session`, `use_fallback_model`, `reconnect_livekit`, `pause_integration`, `escalate_to_user`). Errors, low confidence (`< NVIDIA_MIN_CONFIDENCE`), unknown verdicts, or NVIDIA self-failures default to `retry_backoff`.
3. **Remediate & Retry**: Permanent errors (`401`/`403`/`404`, invalid key/model) escalate immediately without retry. Transient errors (`429` respecting `Retry-After`, timeouts, `5xx`) retry with exponential backoff and jitter up to `HEAL_MAX_ATTEMPTS` (default `5`) and `HEAL_BUDGET_SECONDS` (default `120`), then raise `IntegrationDown`.
4. **Verify**: On success, the integration probe must pass twice consecutively before recovery is confirmed once. A background `watchdog` task probes integrations every `HEAL_WATCHDOG_INTERVAL` seconds (default `45`) during `session_2026` and is cancelled on shutdown.
