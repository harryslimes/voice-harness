# voice-harness

A hands-free voice layer for any agent: you talk, it decides when you have
finished (not just "went quiet"), sends the turn to an agent, and speaks the
reply; you can keep talking or cut in.

- Turn detection with VAD + SmartTurn, continuation until audio actually plays,
  whole-turn re-transcription, and barge-in that holds back an interrupted
  partial reply until a transcript confirms it.
- An explicit turn state machine with a debug kit: JSONL trace, replay harness,
  live terminal view.
- Agents are black boxes behind a small `AgentBridge` interface — adapters for a
  scripted fake, OpenAI-compatible endpoints, and later Hermes, terminal agents
  via tmux (Claude Code, Codex) and Orca.
- Local, swappable models: Parakeet STT, Kokoro TTS, SmartTurn v3.2 (full-precision
  build, pinned by revision + sha256 and fetched to `~/.cache/voice-harness/` on
  first use; `VOICE_HARNESS_SMART_TURN=cpu` falls back to Pipecat's bundled int8).

Status: early — see `BRIEF.md` for the plan and milestone.

## Layout

```
src/voice_harness/
  core/      Pipecat pipeline, turn logic, state tracker
  bridges/   AgentBridge protocol and adapters
  debug/     trace, replay harness, live view
tests/
```

## Development

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run ruff check .
```

## Model services

Parakeet STT and Kokoro TTS run as two local containers (compose project
`voice-harness`, bound to 127.0.0.1):

| Service | Port | Model | Runs on |
| --- | --- | --- | --- |
| `stt` | 4224 | Parakeet TDT 0.6B v2 (onnx-asr) | CPU |
| `tts` | 4225 | Kokoro 82M | GPU |

```sh
./scripts/services.sh up      # build + start
./scripts/services.sh smoke   # TTS -> STT round trip, prints latencies
./scripts/services.sh status | logs [stt|tts] | down
```

APIs: `POST :4224/transcribe` (PCM16 16 kHz mono or WAV → `{text, duration_seconds, infer_ms}`),
`POST :4225/synthesize` (`{text, voice_id, speed}` → PCM16 24 kHz mono), `GET /health` on both.
