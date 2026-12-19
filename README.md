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

## Logging

2026 writes four separate rotating log files under `data/logs/` (gitignored, redacted of API keys/tokens, configured via `LOG_FILE_ENABLED`, `LOG_DIR`, `LOG_MAX_BYTES`, and `LOG_BACKUP_COUNT`):

- `data/logs/errors.log` — all `WARNING+` errors across `2026.*` modules.
- `data/logs/outputs.log` — tool executions (`files`, `github`, `nvidia`) and subprocess command outputs/exit codes (`git`, `py_compile`, unit tests, sandbox runs).
- `data/logs/healing.log` — watchdog probe checks, incidents, NVIDIA triage choices, and recoveries.
- `data/logs/session.log` — session startup/shutdown, LiveKit events, memory operations, and tool-builder lifecycle.

You or 2026 can inspect any log directly using `files(action="logs", path="errors.log")` or `files(action="read", path="data/logs/outputs.log")`.

## Free Internet Access (`web` tool)

`src/assistant_2026/tools/web.py` provides 100% free internet access with no paid search API keys:

- **`search`**: Uses Gemini Google Search grounding (`WEB_SEARCH_MODEL`, reusing `GEMINI_API_KEY`) with free DuckDuckGo Instant Answer and Wikipedia OpenSearch fallbacks.
- **`read`**: SSRF-safe HTTP `GET` (blocks private/loopback/link-local IPs and unsafe redirects) with stdlib HTML-to-text extraction and line pagination.
- **`browse_js`**: Isolated headless Chromium render (`WEB_BROWSER_BIN=/usr/bin/chromium`, empty env, ephemeral temp profile) for JavaScript-heavy pages.
- **`request`**: REST client supporting `GET`/`HEAD`/`POST`/`PUT`/`PATCH`/`DELETE`; idempotent `GET`/`HEAD` enter `heal("web")`, while writes require `confirm=true` when `WEB_CONFIRM_WRITE=true` and are never auto-retried.
- **`browser_task`**: Optional isolated `.venv-browser` hook for `browser-use` multi-step interactive workflows (passing only `GEMINI_API_KEY` when installed).

## Self-healing loop

Idempotent integration calls (`gemini`, `nvidia`, `github` read-only `GET`, `memory` reads) and background `livekit` / service health checks run through `src/assistant_2026/healing.py`:

1. **Report**: First failure logs the redacted error (max 200 chars), writes to `MemoryManager.record_failure`, and briefly notifies the user once via Gemini (falling back to console logs if Gemini itself is down). Subsequent watchdog cycles while still down deduplicate voice/DB announcements and skip unconfigured optional integrations (`github`, `nvidia`). Ordinary GitHub `403`/`404`/`422` errors pass through without marking `github` down.
2. **Diagnose**: NVIDIA SystemOne selects one deterministic remediation key from the safe whitelist (`retry_backoff`, `reload_env`, `reset_http_session`, `use_fallback_model`, `reconnect_livekit`, `pause_integration`, `escalate_to_user`). Errors, low confidence (`< NVIDIA_MIN_CONFIDENCE`), unknown verdicts, or NVIDIA self-failures default to `retry_backoff`.
3. **Remediate & Retry**: Permanent errors (`401` invalid key/model) escalate immediately without retry. Transient errors (`429` respecting `Retry-After`, timeouts, `5xx`) retry with exponential backoff and jitter up to `HEAL_MAX_ATTEMPTS` (default `5`) and `HEAL_BUDGET_SECONDS` (default `120`), then raise `IntegrationDown`. Actions wire real session resets, env reload (`config.*`), LiveKit reconnect callback, and fallback models (note: an active Gemini Live WebSocket cannot change its key mid-session without reconnecting).
4. **Verify**: On success, the integration probe must pass twice consecutively before recovery is confirmed once. `probe_gemini` pings a unary text endpoint (`GEMINI_PROBE_MODEL`, configurable via env; not the Realtime Live WebSocket model). A background `watchdog` enforces per-integration minimum probe intervals (`HEAL_PROBE_MIN_INTERVAL`, default `30s`) inside `HEAL_WATCHDOG_INTERVAL` (`45s`) cycles and is cancelled on shutdown.

## Tool builder

The voice-requested plugin builder (`src/assistant_2026/tool_builder/`) is **disabled by default** (`TOOL_BUILDER_ENABLED=false`).

### Flow & State Machine
`requested` → `spec_confirmed` → `triaged` → `building` → `testing` (`fixing` on retry) → `ready_for_review` → `installed_pending_restart` (via on-screen/CLI approval) → `active` (after restart + startup probe pass). Invalid, disallowed, exhausted, or tampered plugins transition to `rejected`, `failed`, or `quarantined`.

1. **Request & Spec Readback**: Gemini calls `request_new_tool`, reads back the strictly validated `ToolSpec`, and waits for explicit confirmation before calling `confirm_tool_spec` (non-blocking background task).
2. **Triage**: NVIDIA SystemOne classifies the request (`safe_template` / `needs_custom_code` / `reject`) and asks capability safety checks under `healing_guard()`. Low confidence triggers a clarifying question; secrets/filesystem/shell requests reject unless explicitly enabled.
3. **Build, Scan & Sandbox**:
   - **Path A (default)**: `http_get_json` declarative JSON specs run through a single pre-written executor (no LLM-generated executable code).
   - **Path B (opt-in, `TOOL_BUILDER_ALLOW_CUSTOM_CODE=false` by default)**: `NvidiaCodeModelClient` generates candidate code/tests, which must pass AST static scanning (`scanner.py`), isolated subprocess tests/smoke tests (empty env with zero inherited secrets, temp dir, POSIX resource limits, hard wall-clock timeout), and two consecutive plugin probes within `TOOL_BUILDER_MAX_ITERATIONS` (`5`) and `TOOL_BUILDER_BUDGET_SECONDS` (`600`).
4. **Human Approval & Startup Loading**: Code approval happens only via CLI (`python -m assistant_2026.tool_builder.approval approve <job_id>`) — never by voice. At startup, `load_approved_plugins()` verifies the stored SHA-256 hash and runs two consecutive sandbox probes; mismatches or double failures quarantine the plugin without affecting the rest of the assistant (`quarantine_plugin` remediation action applies only to failing plugins).

### Explicit Unverified Items
- Live `NVIDIA_CODE_MODEL` / `NVIDIA_CODE_URL` code generation against a real NVIDIA endpoint is not verified offline (unconfigured fails safely to `failed`).
- Live `gemini-3.1-flash-live-preview` Audio/Live WebSocket behavior and hot tool reload on an active LiveKit session are not verified offline (new tools require restart).
- Default subprocess isolation (`sandbox.py`) provides process isolation only, not a full VM/container security boundary unless Docker mode (`use_docker=True`) is supplied and available.
