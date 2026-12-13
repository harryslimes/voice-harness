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

Used by the Orca voice chat plugin, https://github.com/harryslimes/orca-voice-chat
(it connects to `/v1/realtime?agent=external`).

Status: early, in daily use by its author. `BRIEF.md` has the original plan.

## Setup

You need [uv](https://docs.astral.sh/uv/) (it fetches Python 3.12) and one of:

- **Linux with an NVIDIA GPU**: Docker with the NVIDIA Container Toolkit. The model
  containers build on NVIDIA's PyTorch image (`nvcr.io/nvidia/pytorch`, CUDA 13; built
  and tested on a GB10/DGX Spark, arm64). Kokoro plus Cohere Transcribe 2 need roughly
  6 GB of GPU memory; the other voice engines are optional.
- **An Apple Silicon Mac** (no Docker): `scripts/mac.sh install` runs everything natively
  (MLX / Core ML) as launchd agents; see the comment at the top of `scripts/mac.sh`.
  The Mac setup runs the server with `--agent fake`, for use as a voice server for
  other clients (`/v1/realtime?agent=external`, `/v1/audio/speech`).

- **CPU only** (no GPU, or no Docker): Parakeet and Kokoro run on the CPU with plain `uv`
  commands. Usable but slower; untested on x86.

Start with the setup command. It detects the machine (Apple Silicon, NVIDIA + Docker with
GPU access, or CPU only), lists the speech-to-text, voice and turn-taking models that suit
it (recommended, optional, advanced), prints the commands that install and start them,
and saves the recommended defaults to `state/setup.json`:

```sh
uv sync
uv run voice-harness setup             # detect and print the plan (--json, --platform mac|nvidia|cpu)
uv run voice-harness setup --apply     # run the install commands (asks first; not for CPU-only)
./scripts/serve.sh --agent fake        # then open http://localhost:8770/manage
```

`/manage` shows the same plan with live state (which models are running), copyable
commands, and lets you change the defaults: which speech-to-text models to offer and the
default one, the default voice, and the Smart Turn build. They apply at the next server
start; environment variables (`VH_STT_MODELS`, `VH_STT_DEFAULT`, `VH_TTS_DEFAULT`,
`VOICE_HARNESS_SMART_TURN`) win over them. (`scripts/mac.sh` sets the two speech-to-text ones itself, so on a Mac
those choices are shown but the script's list is used.) From there, preview voices and run the
microphone test; for a real agent, `cp local.env.example local.env` (an OpenAI-compatible
endpoint, model and key) and run `./scripts/serve.sh`.

Why the split: installing means building multi-GB images or starting Docker containers and
launchd services, which takes minutes and is as powerful as root, so it runs from a
terminal you control (`voice-harness setup`), not from a web page. The page only reads the
machine and saves choices. Saving needs the admin token, which the server creates in
`state/admin-token` on first start (`uv run voice-harness setup --token` prints it),
whoever asks: behind `tailscale serve` every request looks local, so "local only" would
protect nothing. Choices are validated against the catalog in
`src/voice_harness/platform_setup.py`, and requests from other web origins are refused.

Model weights download from Hugging Face on first start (into a Docker volume, or the
Hugging Face cache on a Mac), so the first start takes a while: on NVIDIA, one shared
~20 GB PyTorch image plus the weights. `./scripts/services.sh up` builds and starts every engine in
`services/compose.yaml` (OmniVoice, VoxCPM2, Breeze too: much more GPU memory). Cloned
voices are yours to supply: `uv run python scripts/add_voice.py clip.wav NAME` writes
`voices/NAME.wav` + `.txt` (gitignored) for OmniVoice. The VoxCPM2 and Breeze default
voices (`clone:her`, `clone:her_soft`) expect such clips under those names; without any
clips, use Kokoro's voices or OmniVoice's designed (`design:...`) voices.

## Layout

```
src/voice_harness/
  core/      Pipecat pipeline, turn logic, state tracker
  bridges/   AgentBridge protocol and adapters
  debug/     trace, replay harness, live view
tests/
```

## Talking to it

```sh
./scripts/services.sh up        # every model container (see Setup for a smaller set)
cp local.env.example local.env  # agent endpoint, model, key (gitignored)
./scripts/serve.sh              # --agent openai on 127.0.0.1:8770; ./scripts/serve.sh --agent fake for no LLM
```

Then open the page. `/manage` is the server's own management page: engines and
speech-to-text models and whether they are up, voice previews, a microphone test, the text
rules with a "what would each engine say" preview, and the pronunciation list (keyboard and
screen-reader friendly; asks for `VH_SPEECH_API_KEY` when one is set). Browsers only allow the microphone on `https://` or
`http://localhost`. Over the tailnet, let Tailscale terminate HTTPS (tailnet
only, valid cert) in front of the local server:

```sh
tailscale serve --bg --https=8770 http://127.0.0.1:8770   # once; persists
# open https://<this-machine>.<tailnet>.ts.net:8770/
tailscale serve --https=8770 off                          # to remove
```

Or forward the port: `ssh -L 8770:localhost:8770 <host>` and open
`http://localhost:8770`. Each session writes `traces/session-<time>.jsonl`; the page
has a trace panel and a *Copy trace* button, and
`uv run python -m voice_harness.debug.live traces/session-….jsonl --tail`
shows it in a terminal.

The agent behind `--agent openai` is any OpenAI-compatible chat endpoint
(`bridges/openai_compat.py`): streamed replies, a voice-friendly system prompt,
cancelled (continued) turns left out of history, and interrupted replies
recorded as only what was heard.

The page's controls:

- **Mode**: *Chat* talks to the model above. *Voice audition*
  (`bridges/audition.py`) is an agent that tries TTS voices on you: it switches
  voice mid-reply, says which voice and model it is, chats for a few sentences
  and asks what you think. Your verdicts are stored per voice in
  `state/voice_feedback.json` (gitignored; kept across sessions), so it steers
  away from voices and models you dislike. Ask for an A/B round, or it offers
  one once you like a few voices; the results feed an Elo ranking. The
  samples page shows the table.
- **Headphones**: opens the mic without echo cancellation. On phones this keeps
  the audio out of voice-call mode, which otherwise squeezes playback down to
  call quality; use headphones so the bot can't hear itself.
- Each session's outbound audio is saved next to its trace
  (`traces/session-<time>.wav`, `VH_RECORD_AUDIO=0` to stop) and listed on the
  samples page, to tell server-side problems from playback ones.

## How it works

```
transport.input -> TurnProcessor -> AgentBridgeProcessor -> LLMTextProcessor
               -> TTS -> PlaybackObserver -> transport.output
```

- **TurnProcessor** (`core/turn.py`) owns the user side: Silero VAD, SmartTurn,
  the turn's audio, per-segment interim transcripts and the whole-turn
  re-transcription (in background tasks, so the audio path never blocks).
- **AgentBridgeProcessor** (`core/agent.py`) sends finished turns to an
  `AgentBridge` (`bridges/base.py`) and streams the reply on.
- **LLMTextProcessor + TTS** (`core/speech.py`, `core/tts.py`): Pipecat's
  sentence splitting; fenced code blocks are a separate text type the TTS skips.
- **PlaybackObserver** (`core/playback.py`) sees when reply audio actually
  plays and what was heard before a barge-in.
- **TurnStateTracker** (`core/state.py`) is the single state machine all three
  report to; illegal transitions are traced as `state_ignored`, never applied.

States: `IDLE`, `LISTENING`, `PROCESSING_STT`, `PROCESSING_AGENT`,
`GENERATING`, `SPEAKING`, `INTERRUPTED`. Speech during `PROCESSING_AGENT` /
`GENERATING` (no reply audio yet) is a **continuation**: the agent is cancelled
and the whole turn is re-transcribed and re-sent. Speech during `SPEAKING` is a
**barge-in**: speech stops, a new turn starts, and the agent is told what was
heard only once a transcript confirms the interruption.

### Trace

One JSONL line per event — `t` (s, monotonic from start), `ev`, `turn`, then
event fields: `state` (`from`/`to`/`trigger` + timings), `vad_start`,
`vad_stop`, `smart_turn`, `turn_end`, `stt_interim`, `stt_final` (`text`, `ms`,
`audio_ms`, `filtered`, `stale`), `continuation`, `barge_in`,
`interruption_confirmed`/`_discarded`, `bridge_send`/`_cancel`/`_interrupted`,
`reply_first_text`, `reply_end`, `tts_text`, `bot_started`/`_stopped`, `heard`.

```sh
jq -c 'select(.ev=="state") | [.turn,.from,.to,.trigger]' trace.jsonl
```

### Replay

Fixtures in `tests/fixtures/replay/` are a WAV (16 kHz mono) plus a JSON spec:
the scripted agent replies and the expected `(from, to, trigger)` sequence,
agent sends and event counts. They are fed at real-time pace through the real
Silero VAD, SmartTurn and Parakeet, with a scripted agent, a silent
deterministic TTS and a null audio output.

```sh
uv run python -m voice_harness.debug.replay tests/fixtures/replay/*.json   # PASS/FAIL + traces/replay/*.jsonl
uv run python -m voice_harness.debug.replay FIXTURE.json --print-expect    # print observed run as an expect block
uv run python scripts/make_fixtures.py                                     # regenerate WAVs with Kokoro
```

Fixtures: `mid_sentence_pause`, `continuation`, `barge_in`, `empty_turn`. Any
recording works too: drop in a WAV and a spec.

### Live view

```sh
uv run python -m voice_harness.debug.live traces/replay/barge_in.jsonl   # c = copy trace (OSC 52), q = quit
```

### Speaker verification (respond only to the owner)

Optional, per Realtime connection: enrol the owner's voice once, then the server ignores
everyone else (partner, kids, TV). `core/speaker.py` has the model and profiles,
`web/speaker_api.py` the HTTP side, `core/turn.py` the gate.

- **Model**: WeSpeaker ECAPA-TDNN (512 channels, VoxCeleb2, large-margin fine-tuned), its
  25 MB ONNX export, pinned by revision + sha256 and fetched to `~/.cache/voice-harness/`
  on first start. It runs on the CPU with onnxruntime (2 threads); the 80-bin Kaldi
  features are computed in numpy (same as `torchaudio.compliance.kaldi.fbank`), so there
  is no torch dependency. One embedding takes 5–6 ms wall / ~10 ms CPU for 1 s of
  audio, ~16 ms / ~30 ms for 3 s.
- **Profiles**: the normalised mean of embeddings of 1 s chunks of the enrolment speech,
  stored as JSON under `state/speaker/` (`VH_SPEAKER_DIR`; embeddings only, no audio).
  A segment matches when its cosine similarity to that centroid reaches the threshold
  (default 0.35, `VH_SPEAKER_THRESHOLD`, or per session). `VH_SPEAKER_VERIFICATION=0`
  turns the feature off.

```
GET    /v1/capabilities           {"speaker_verification": {"available": true, "min_enroll_seconds": 20, ...}}
POST   /v1/speaker/profiles       multipart "clip" (repeatable), 16 kHz mono PCM16 WAV
                                  -> {"profile_id", "seconds", "quality": good|too_short|noisy, "message"}
GET    /v1/speaker/profiles/{id}  its info;  DELETE removes it
POST   /v1/speaker/verify         multipart "profile_id" + one "clip" -> {"match", "score", "threshold"}
```

On `/v1/realtime`, `session.update` with `"speaker_filter": {"profile_id": "...",
"enabled": true, "threshold"?: 0.35}` turns it on (`"enabled": false` or `null` off). Each
VAD speech segment is then held back until its speaker is checked: first after 1.0 s of
speech, again every 0.5 s on the longer audio up to 3 s, or at the segment's end if it is
shorter (judged against a threshold up to 0.1 lower for 0.5 s of audio). The owner's
segment is replayed into the turn logic as if VAD had just fired, so turns, partials,
continuation and barge-in work as before; anyone else's is treated as silence (not
transcribed, not committed, no barge-in) and the client gets
`input_audio_buffer.speaker_rejected {"score", "threshold", "audio_ms"}` once per segment.

Costs: barge-in and `speech_started` come ~0.8 s later than without the filter (decided at
1 s of speech instead of the VAD's 0.2 s); the end of a turn is not delayed (segments over
1 s are decided before they end; shorter ones add one embedding, ~10 ms). CPU: one to
five embeddings per segment, ~1–2% of one core in a conversation.

Measured with `scripts/speaker_eval.py` (owner: 1,431 segments of the author's real
microphone audio from 69 sessions, enrolled from 33 s in two early sessions and tested on
400 segments from other days; impostors: 10 Kokoro voices from this server plus a real
recording of a woman, 127 clips), at the default 0.35:

| | false accepts | false rejects |
|---|---|---|
| turns (the gate as built, up to 3 s) | 0 / 127 | 2.5% |
| barge-in, decided at the first check (1.0 s) | 0 / 127 | 9% |
| short owner segments (< 1 s, median 0.75 s: "yes", "stop") | 0 / 120 (cut to 0.5–1 s) | 21% |

Equal error rates: 7% at 0.5 s of audio, 2.6% at 0.8 s, 1.7% at 1.0 s, 1.5% at 1.5 s
or more. The impostors are easy ones (synthetic voices, one real woman, highest score
0.33); a real person of the same sex and age as the owner will score higher, so if
someone gets through, raise the threshold for that session (0.4–0.45 costs the owner
4–10% of turns). `tests/test_speaker.py` covers the API, the gate (synthetic voices) and
the real model on three TTS voices (`tests/fixtures/speaker`,
`scripts/make_speaker_fixtures.py`).

## Development

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest            # replay tests need ./scripts/services.sh up; skipped otherwise
uv run pytest -m 'not replay'
uv run ruff check .
```

### The live server is in use: develop on a dev instance, deploy on purpose

The voice server on port 8770 (`voice-harness-serve`, run from `~/Projects/voice-harness`)
may be in use (e.g. through a voice plugin); every restart drops the voice session.
This is how the author's machine is set up; adapt the paths and unit names.
So:

- **Never restart the live server while developing.** Work in the git worktree
  `~/Projects/voice-harness-dev` (branch `dev`; `local.env`, `voices/`, `samples/`,
  `state/`, `models/` are symlinks to the live checkout) and run its own instance:
  `scripts/dev.sh` (systemd user unit `voice-harness-dev`, 127.0.0.1:8771, loopback only;
  `scripts/dev.sh stop|logs`). It reuses the running model containers, so nothing extra
  loads on the GPU. Restart the dev instance as often as you like.
- **Deploy deliberately**, once a change is finished, committed on `dev` and tested on
  the dev instance: `scripts/deploy.sh` fast-forwards the live checkout to `dev`, waits
  until `GET /api/sessions` on 8770 reports no active session (live page or Realtime),
  then restarts `voice-harness-serve` once. Say in the report when you deployed.
- Model containers (`services/compose.yaml`) are shared by both instances; rebuilding or
  recreating one interrupts both, so treat that as a deploy too (check `/api/sessions`).
- The live checkout stays clean (`deploy.sh` refuses otherwise); don't edit it directly.

## Model services

The core models run as local containers (compose project `voice-harness`, bound to
127.0.0.1):

| Service | Port | Model | Runs on |
| --- | --- | --- | --- |
| `stt-cohere` | 4230 | Cohere Transcribe 2 (2B, transformers, bf16): the default STT | GPU |
| `stt` | 4224 | Parakeet TDT 0.6B v2 (onnx-asr); the fallback STT; `STT_MODEL` picks another | CPU |
| `tts` | 4225 | Kokoro 82M | GPU |

```sh
./scripts/services.sh up      # build + start
./scripts/services.sh smoke   # TTS -> STT round trip, prints latencies
./scripts/services.sh status | logs [stt|tts] | down
```

Speech-to-text models (live turns, Realtime and `/v1/audio/transcriptions`) are listed in
`VH_STT_MODELS` (`id=url[=description]`, comma separated) with `VH_STT_DEFAULT`; without
them: `cohere-2` = Cohere Transcribe 2 on :4230 (`services/stt-cohere`, English, verbatim,
~4.3 GB of GPU memory; the default) and `parakeet-v2` on :4224. `GET
/v1/audio/transcription-models` lists them (`{"object": "list", "default", "data": [{"id",
"description", "default", "available"}]}`). Each Realtime connection picks one with `?stt=` or
`session.update` `session.audio.input.transcription.model` (shown in `session.updated`); an
unknown id is an `unknown_transcription_model` error (OpenAI's own names, e.g. `whisper-1`,
mean the default). If a chosen model fails, the audio is retried on the default, the
connection stays there, and the client gets `transcription_model_failed`. `/v1/audio/transcriptions`
takes the same ids as `model`. On the owner's speech it made about a quarter fewer word errors than Parakeet v2
and answers a typical turn in ~140 ms on an idle GB10 (~550 ms with two TTS engines busy).
`COHERE_PRECISION=fp8` runs the encoder GEMMs in FP8 from the shipped `fp8_scales`; it is
not the default: same errors on the known-text sets, but different (some worse) text on 6
of 104 of the owner's real turns, and no faster on the GB10.

Parakeet's container (`services/stt`): `STT_MODEL=parakeet-tdt-0.6b-v2` (default),
`parakeet-tdt-0.6b-v3`, or `transcribepsy2-0.6b` (QVAC's Parakeet v3 fine-tune; it ships
only as NeMo, so export it once with `scripts/export_transcribepsy2.sh` into the gitignored
`models/stt/`), then `docker compose -f services/compose.yaml up -d stt`.

Optional voice backends (all selectable in the page's Voice dropdown):

| Backend | Where | Notes |
| --- | --- | --- |
| OmniVoice | `services/omnivoice`, :4226 | cloning from `voices/*.wav` (+ `.txt` transcript), designed voices; FlashInfer kernels (`OMNIVOICE_FLASHINFER=0` to turn off): ~0.19 s/sentence at 16 steps, 2.1x the SDPA path |
| VoxCPM2 | `services/voxcpm2`, :4227 | 2B, 48 kHz, streaming, cloning with transcript; ~1.35x real time on GB10, so too slow live there |
| Breeze TTS 2 | `services/breeze`, :4228 | 3.5B, 24 kHz, streaming, cloning with transcript; int4 decoder (`BREEZE_INT4=` empty for bf16): 0.44x real time, first audio ~0.19 s, 7.2 GiB. Weights and outputs research / non-commercial only |
| VoxCPM 1.5 | `scripts/voxcpm.sh`, :8999 | runs a VoxCPM checkout's LAN server (`VOXCPM_DIR` in `local.env`); real time on GB10 |

Other tools can speak with these voices through an OpenAI-compatible
`POST /v1/audio/speech` on the voice server (`{"input", "voice", "response_format":
"pcm"|"wav"}`; 16-bit mono 24 kHz, streamed for Breeze/VoxCPM; voice ids from
`GET /v1/audio/voices`, which also lists `backends` — `{id, name, available,
default_voice, voices}` per engine, for a model-then-voice picker — and takes
`?backend=omnivoice` to list one engine; optional bearer key `VH_SPEECH_API_KEY`). For Hermes Talk:
`TALK_VOICE_MODE=cascade TALK_CASCADE_TTS=openai TALK_CASCADE_OPENAI_BASE_URL=https://<host>:8770/v1`
and the voice id as the voice.

An OpenAI-Realtime-compatible WebSocket runs the same voice session for other
front ends: `wss://<host>:8770/v1/realtime` (`?model=` LiteLLM model, `?voice=` voice
id, `?compat=beta` for the pre-GA `response.audio.delta` event names). PCM16 24 kHz
both ways; turn detection is always ours; `session.update` instructions are added to
the agent's prompt and its voice switches the voice; text items are not supported
yet. Same optional `VH_SPEECH_API_KEY` (bearer header or `openai-insecure-api-key.<key>`
subprotocol).

External agent: `wss://<host>:8770/v1/realtime?agent=external` keeps our listening and
speaking but calls no model. Each finished user turn arrives as
`conversation.item.input_audio_transcription.completed` (its `item_id` names the turn);
the client streams the reply back with `{"type": "external.reply.delta", "item_id",
"delta"}` and ends it with `{"type": "external.reply.done", "item_id"}` (or sends one
assistant `conversation.item.create`), and we speak it. We send
`external.turn.cancelled {item_id}` when the user kept talking (a new transcription with
the full text follows) and `external.reply.interrupted {item_id, heard}` when they cut a
reply off. `VH_EXTERNAL_TIMEOUT_S` (default 600) bounds the wait for reply text. A reply that
pauses for 150 ms right after a sentence end has that sentence spoken at once (so a quick
"On it." plays while the agent thinks); `"flush": true` on `external.reply.delta` speaks
the text so far immediately. `input_audio_buffer.committed` is sent as soon as the user's
turn ends, before transcription; a turn with no usable speech then gets
`conversation.item.input_audio_transcription.failed` instead of `.completed`.

Unprompted speech in external mode (e.g. "the research is done, it's in the chat"):
`{"type": "external.say", "text", "id"?}`, or streamed as `external.say.delta {id, delta}`
then `external.say.done {id}`. We answer `external.say.queued {id}` and speak it as soon as
the session is idle (never over the user, a turn waiting for its reply, or another
reply), sending `external.say.started {id}` and the usual `response.*` events. It is
interruptible like a reply: `external.say.interrupted {id, heard}`, or
`external.say.cancelled {id}` if the user starts talking before it plays (not retried).

Turn-taking per Realtime connection (the live page keeps its snappy defaults):
`?patience=snappy|normal|patient`, or explicit `?min_silence_ms=` (200–5000: a turn may not
end sooner), `?end_confidence=` (0.05–0.99: Smart Turn probability needed to end at a pause)
and `?max_silence_ms=` (200–10000: end regardless after this much silence); silences are
total silence after speech. Levels: snappy 200/0.5/1200, normal 500/0.65/2000, patient
900/0.8/3500. The same in `session.update` under `audio.input.turn_detection`:
`{"type": "semantic_vad", "eagerness": "high|medium|auto|low"}` (snappy|normal|normal|patient),
`{"type": "server_vad", "silence_duration_ms"}` (= min_silence_ms), plus `patience`,
`min_silence_ms`, `max_silence_ms`, `end_confidence` in either. Resuming before the reply
plays still continues the same turn. Push to talk: `turn_detection: null` (or
`{"type": "none"}`, or `?turn_detection=none`): turns end only on
`input_audio_buffer.commit` (everything since the last commit is transcribed) and
`input_audio_buffer.clear` drops it; VAD still drives transcription, the echo filter and
barge-in. `session.updated` shows the settings in effect.

Also per connection (query or `turn_detection`): `?max_silence_incomplete_ms=` (200–20000:
when Smart Turn is clearly saying "mid-sentence", probability under 0.1, wait up to this
much silence instead of max_silence_ms: thinking pauses), and speech detection:
`?min_volume=` (0–1, default 0.6: quieter sound is never speech; lower it for a distant or
quiet mic), `?vad_confidence=` (0.1–0.95, default 0.5) and `?start_ms=` (60–1000, default
200: speech needed before a turn or barge-in starts). `?aec=client` defaults
min_volume to 0.4 and max_silence_incomplete_ms to 8000 (explicit values win).

Live partial transcripts: while the user speaks, the turn so far is re-transcribed every
`VH_REALTIME_PARTIAL_MS` (default 500, 0 = off; at most one in flight) and sent as
`conversation.item.input_audio_transcription.delta` (append-only: only words two
re-transcriptions agree on); `.completed` carries the final text.

Realtime audio goes out up to `VH_REALTIME_LEAD_S` (default 1.0) ahead of playback so
network jitter doesn't starve the client's player; clients should stop playback on
`input_audio_buffer.speech_started`. The mic is recorded next to the trace
(`traces/session-<time>.mic.wav`, off with `VH_RECORD_AUDIO=0`). Transcripts that
match what we were just playing (the mic hearing the speaker, `core/echo.py`) are
dropped as `filtered: "echo"` and don't count as a turn or confirm a barge-in; short
transcripts (up to 6 words) need only two consecutive matching words and half the words.
A turn that starts while our audio plays (or within 1.5 s after) with under 250 ms of
actual speech is dropped as `short_near_playback` (not in push to talk).
Clients that cancel echo themselves (e.g. WebRTC AEC3 fed the audio they play) connect
with `?aec=client`: then neither of those applies, since the user may well repeat the
reply's words ("stop, quick question"); only a transcript that is a near-verbatim run of
6+ words of the reply playing at that moment is dropped as echo (traced as `echo_dropped`).
It also lowers `min_volume` to 0.4 (quiet speech counts), except while our audio plays or
just after (`playback_min_volume`, default 0.6 with `aec=client`): an echo canceller that
hasn't settled leaves the reply in the mic nearly as loud as speech.
A turn that is only a phrase speech-to-text models make up from noise or echo ("Thanks
for watching.", "Please subscribe.", "Subtitles by ...") is dropped as `hallucination`,
in every mode; "Thank you." or "Bye." on their own are kept.
When a rejected turn had already cut a reply off (`external.reply.interrupted` was sent),
its `...input_audio_transcription.failed` carries `"interrupted": true`.

Everything spoken is normalised first (`core/normalize.py`): emoji dropped; symbols
(→ & ± × ≈ ≤), percentages, temperatures, units (200ms, 16 GB), sizes (0.6B),
multipliers (2x), ranges (10–20) and currency read out; plus a pronunciation list,
`state/pronunciations.txt` (`written = spoken` per line, re-read on change), editable at
`/settings/pronunciations` (also `GET/PUT /v1/pronunciations`, and
`POST /v1/audio/normalize` to preview). Clients still see the original text.
Ellipses (… or ...) are dropped mid-sentence and become a full stop at the end (OmniVoice
paused for most of a second on them); Kokoro keeps them as a short pause. Rules are a
default set (`DEFAULT`) plus per-engine overrides (`PROFILES`), keyed by backend name, a
variant such as `omnivoice/mlx` (set with `VH_TTS_PROFILES=omnivoice=omnivoice/mlx`;
it inherits `omnivoice`'s rules), or a voice (`omnivoice|clone:her`). An override lists
only what it changes: `Profile(ellipsis="keep", symbols={"&": " plus "})`.

Dictation: OpenAI-compatible `POST /v1/audio/transcriptions` (multipart `file`: wav,
webm/opus, ogg, mp4/m4a, mp3, flac; `response_format` json | text | verbose_json)
transcribes with Parakeet; long recordings are cut at pauses into ~30 s pieces.

Add a cloned voice with `uv run python scripts/add_voice.py clip.wav NAME` (trims,
transcribes, restarts OmniVoice; restart `voxcpm2` too to pick it up; Breeze reads clips per request). `voices/`
is gitignored. `scripts/voice_samples.py` + `/samples` give a side-by-side
listening page.

APIs: `POST :4224/transcribe` (PCM16 16 kHz mono or WAV → `{text, duration_seconds, infer_ms}`),
`POST :4225/synthesize` (`{text, voice_id, speed}` → PCM16 24 kHz mono), `GET /health` on both.
