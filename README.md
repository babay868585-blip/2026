# 2026 Voice AI Assistant

A personal voice AI assistant built with LiveKit Agents and Google's Gemini Multimodal Live API. It supports real-time audio-to-audio conversations with Voice Activity Detection (VAD), interruption support, persistent memory, and a warm Hinglish personality.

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
   ```bash
   cp .env.example .env.local
   ```
   Fill in your keys in `.env.local`:
   - `GEMINI_API_KEY`
   - `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`
   - `NVIDIA_API_KEY` (optional)
   - `GITHUB_TOKEN` (optional)

4. **Run**:
   ```bash
   python main.py console
   # or
   python main.py dev
   ```

## Testing

```bash
python -m unittest discover -s tests -v
```
