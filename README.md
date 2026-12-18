# 2026 Voice AI Assistant

A personal AI assistant and "best friend" built with LiveKit Agents and Google's Gemini Multimodal Live API. It enables real-time, direct audio-to-audio conversations with built-in Voice Activity Detection (VAD), interruption support, and a warm, caring Hinglish (Hindi-English mix) personality.

## Setup

1. **Create and activate a virtual environment** (Python >= 3.10):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure API keys**:
   Create `.env.local` from the template (it overrides `.env` and is gitignored):
   ```bash
   cp .env.example .env.local
   ```
   Then fill in:
   - `GEMINI_API_KEY`: From [Google AI Studio](https://aistudio.google.com/)
   - `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`: From [LiveKit Cloud](https://cloud.livekit.io/)

   **Alternative Setup (LiveKit CLI):**
   You can authenticate and populate `.env.local` using the LiveKit CLI (`lk cloud auth` and `lk app env`).

4. **Start the agent**:
   - **Console mode** (local terminal audio):
     ```bash
     python main.py console
     ```
   - **Dev mode** (connects to LiveKit Cloud for testing):
     ```bash
     python main.py dev
     ```

## Neural Lab (browser, real backprop)

`web/` contains a dependency-free neural network that runs and trains in the
browser, rendered as a live 3D scene:

```bash
# open directly, or serve the folder
python3 -m http.server 8080 --directory web
# http://localhost:8080/neural_network.html
```

It is a real MLP (forward pass, backpropagation, SGD/momentum/Adam, finite-
difference gradient checks), not a visual simulation. Dataset, architecture,
activation, optimizer, learning rate, batch size, decision surface, neuron
inspector, and JSON weight export/import are all live. Tests:

```bash
node --test web/nn.test.cjs
```

See [`web/README.md`](web/README.md) for details.

## Testing

Run `python main.py dev`, then open the [LiveKit Agents Playground](https://agents-playground.livekit.io/), connect to your LiveKit Cloud project, and start speaking in English, Hindi, or Hinglish.

## Model Notes

Currently configured with `gemini-3.1-flash-live-preview` (voice `"Kore"`) for live audio-to-audio conversation, with on-demand access to NVIDIA's `nvidia/nemotron-3.5-decision-8b` (`/v1/systemone`) via the `consult_nvidia` function tool when Gemini needs structured decision support or option evaluation, synthesizing the result in English.

## Persistent Memory

Conversation turns are captured live during each session via `TranscriptHook` into SQLite (`memory/memory_2026.db`, gitignored) and consolidated on session shutdown into semantic facts, session summaries, learned workflows, and preference rules using Gemini Flash (with local regex fallback when offline). On subsequent sessions, `MemoryManager` retrieves prior context and injects it safely within the system prompt budget (`prompt_budget.py`).
