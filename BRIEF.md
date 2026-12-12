# voice-harness — brief

## Goal

A standalone, hands-free voice layer for **any agent**: you talk, it decides when
you have finished (not just "went quiet"), sends the turn to an agent, and speaks
the reply; you can keep talking or cut in. Agents are black boxes behind one small
interface, so the same harness can front a plain chat model, Hermes, Claude Code
or Codex in a terminal, or an Orca session.

Generic voice frameworks already exist (Pipecat, LiveKit Agents, TEN, Kyutai
Unmute). They solve STT → turn detection → LLM → TTS for a model whose API they
own. What they do not do, and what this project is for:

1. **Muse's turn logic**: continuation until audio actually plays, whole-turn
   re-transcription, holding back an interrupted partial reply until a transcript
   confirms the interruption.
2. **An explicit turn state machine with a debug kit** — a JSONL trace, a replay
   harness, a live view. No framework ships this.
3. **Agents, not chat models**: turns that last minutes and call tools, replies
   full of code (speak a summary, not the code), input that may mean typing into
   a terminal, and interruption that may mean redirecting the agent.
4. **Local, swappable models** (Parakeet STT, Kokoro TTS, SmartTurn).

## Reference code

`reference/muse/` is a read-only copy of the voice parts of the owner's Muse
project (backend Pipecat pipeline, frontend capture and debug view, model
servers). It is **gitignored** — Muse is private and this repo may go public.
Read it, port from it, never commit it, never edit it.

Key files:

- `muse_backend/app/services/voice/pipecat_state.py` — the state machine
  (IDLE, LISTENING, PROCESSING_STT, PROCESSING_LLM, GENERATING, SPEAKING,
  INTERRUPTED) and per-turn metrics.
- `pipecat_turn.py` — VAD + SmartTurn, turn accumulation, continuation window.
- `pipecat_stt.py` — per-segment interims, whole-turn re-transcription on flush.
- `pipecat_llm.py` — the only Muse-coupled module (DB, ChatService). Replace,
  but keep its logic for holding back interrupted partials.
- `pipecat_text_aggregator.py`, `pipecat_tts.py`, `pipecat_frames.py`.
- `muse_svelte/.../VoicePipelineDebug.svelte` — the debug view to recreate
  (state graph, trigger pills, timing bars).
- `muse_svelte/public/audio-capture-worklet.js`, `voiceChat.ts` — browser
  capture (PCM16 16 kHz, 20 ms chunks over a WebSocket) and playback.
- `muse_local_model_serving/nvidia/` — Parakeet and Kokoro servers for this box.
- `pipeline.py` is the dead v1 pipeline; ignore it, and the "baseline" mode.

## Known bugs in the Muse code (fix while porting; each gets a replay test)

1. **Stuck in PROCESSING_STT**: a flush that yields no turn (no audio, < 500 ms,
   duplicate SHA, HTTP error, hallucination filter) emits nothing, so the state
   never leaves PROCESSING_STT.
2. **Flush blocks interruptions**: the whole-turn STT POST runs on the
   system-frame task, so interruption/continuation frames queue behind it.
3. **Late interim leak**: a per-segment transcript landing after the turn was
   emitted is added to the *next* turn, and can falsely confirm a held-back
   interruption.
4. **Sentence splitting** breaks "3.14", "e.g." and `file.py`
   (`FirstSentenceFastAggregator._check_sentence_boundary`) — fatal for reading
   agent replies.
5. **Continuation and barge-in look identical** in the trace — add a
   `continuation` trigger.
6. `_is_continuation` sticks when interruptions are disabled; `_interrupted` is
   never read; `smart_turn_wait_ms` includes the flush STT time.
7. Reaches into private Pipecat internals (`_user_turn_controller`, etc.).
8. Existing tests exercise a re-implemented stub, not the real classes.

## Decisions (defaults — the owner may change them)

- **Pipecat 1.18** (Muse is on 0.0.108). Use SmartTurn v3.2 and the built-in
  eager user-turn-stop strategy where it replaces Muse code; keep Muse logic only
  where Pipecat has no equivalent. Prefer public Pipecat APIs.
- **Models run on this machine (gx10, NVIDIA)**: Parakeet STT and Kokoro TTS as
  local HTTP services, from `reference/muse/muse_local_model_serving/nvidia/`.
- **gx10 has no microphone or speaker.** The harness and models run here; audio
  comes from a thin client on whichever machine the owner sits at, over the
  network (tailnet). First client: a browser page (gets echo cancellation and
  noise suppression for free, as Muse did). A native client can come later.
- **Interrupting stops the speech only.** Redirecting the agent is a later option.
- **Echo**: rely on browser echo cancellation first; add an echo gate and a
  "two words before it counts as an interruption" rule plus a backchannel list
  ("uh-huh", "yeah") later, for speakers.

## Architecture

- `core` — Pipecat pipeline: transport ↔ VAD/SmartTurn ↔ turn aggregator ↔ STT
  ↔ AgentBridgeProcessor ↔ speech shaping ↔ TTS ↔ transport, with the state
  tracker.
- `AgentBridge` (Protocol): `send_user_turn(text, turn_id)`, `replies()` →
  async iterator of text, `cancel(turn_id)`, optional `status()` for "still
  working" lines.
- Adapters, in this order: **fake** (scripted, for tests) → **OpenAI-compatible**
  endpoint → Hermes (running here in the `hermes-agent` container) → terminal
  agent via tmux (Claude Code, Codex) → Orca (`orca agent send` / `read`).
- **Speech shaping**: skip code blocks and tool output, summarise long replies,
  speak progress on long turns.

## Debug kit (build with the core, not after)

- **Trace**: every state transition, VAD start/stop, SmartTurn stop, STT
  interim/final (text, ms, audio_ms, filtered reason), continuation, barge-in,
  TTS chunk, bridge send/cancel — one JSONL line each, with `turn_id` and a
  monotonic `t`. An AI must be able to grep and diff two runs.
- **Replay harness**: WAV files fed at real-time pace (with leading/trailing
  silence) through the *real* VAD, SmartTurn and STT, a scripted fake agent and a
  null audio output that emits bot started/stopped. Each fixture asserts the
  `(from, to, trigger)` sequence and final transcripts. Minimum fixtures:
  mid-sentence pause, continuation before playback, barge-in, empty turn (bug 1).
  Generate fixture audio with Kokoro if no recordings exist.
- **Live view**: a terminal view (`rich`) tailing the trace — current state,
  scrolling transitions, latest timing bars; later the browser client shows the
  Muse-style graph. Add a "copy trace" action.

## First milestone

1. Repo skeleton (Python 3.12, `uv`), README, `.gitignore` with `reference/`.
2. Parakeet + Kokoro services running on gx10, with a smoke check.
3. Core pipeline + state tracker + trace, with the fake agent.
4. Replay harness with the four fixtures, green — including the bug fixes they
   cover.
5. Browser client page and the OpenAI-compatible adapter, so the owner can talk
   to it end to end.

Stop and report after each step. Ask before installing system packages, using
sudo, or touching other containers on this machine (`hermes-agent`,
`hermes-webui`, `vllm-embeddings`, `tensorfold-dev` and `camofox` belong to
other work).

The live voice server (port 8770) is in daily use: don't restart it while developing.
Develop in the `dev` worktree with its own instance on 8771 and deploy deliberately
with `scripts/deploy.sh` (README, "Development").
