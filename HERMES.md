# Brief: Hermes bridge

Goal: talk to Hermes (the agent running on this machine) through voice-harness,
hands-free, with interruption, spoken progress and spoken approvals.

## What is already set up

- Hermes gateway API server: `http://127.0.0.1:8642` (loopback only).
  Auth: `Authorization: Bearer <API_SERVER_KEY>`; the key lives in
  `~/Projects/hermes_agent/.env`. Read it at startup the way `local.env` reads
  the LiteLLM key — never copy it into this repo.
- Hermes's model is DeepSeek V4 Flash through the owner's LiteLLM (main and
  auxiliary). Do not point Hermes or this bridge at infernix on :8092: a Hermes
  request (~4K-token prompt, 24 tools) crashed that server with a CUDA assertion
  on 2026-12-11. Do not change Hermes's config or containers; if something there
  needs changing, stop and ask.
- `GET /v1/capabilities` describes everything below.

## API to use (runs API, not chat completions)

- `POST /v1/runs` `{"input": "...", ...}` → `{"run_id", "status": "started"}`.
  Check the server source for how to continue a session across runs (session
  id / `previous_response_id`); one voice conversation = one Hermes session, so
  it also shows up in the Hermes web UI on :8787.
- `GET /v1/runs/{id}/events` — SSE, `data: {json}` lines with an `event` field.
  Seen live: `tool.started` (`tool`, `preview`), `approval.request` (`command`,
  `description`, `pattern_key(s)`), plus message deltas, `reasoning.available`,
  `tool.completed`, `run.completed` / `run.failed` / `run.cancelled`. Record a
  real stream into a fixture before writing the parser.
- `POST /v1/runs/{id}/stop` — interrupt.
- `POST /v1/runs/{id}/approval` — resolve an approval (check the body format in
  the source: `docker exec hermes-agent sed -n ... /opt/hermes/gateway/platforms/api_server.py`).

## Build

1. `HermesBridge` implementing `AgentBridge`: send → run; stream text deltas as
   the reply; cancel → stop.
2. Spoken progress: on `tool.started`, a short line ("running a command",
   "searching the web") — rate-limited, never more than one every few seconds,
   and never over the top of reply speech.
3. Spoken approvals: on `approval.request`, speak a one-sentence summary and
   listen for yes/no (reuse the turn machinery; treat anything that isn't a
   clear yes as no). Add a state for it to the state machine and the trace.
4. Speech shaping for agent replies: don't read code blocks, tool output, paths
   or URLs verbatim; summarise long replies.
5. Bridge selectable in the client (OpenAI-compatible vs Hermes).
6. Tests: a fake Hermes SSE server replaying the recorded fixture; cover
   streaming, stop on barge-in, progress lines, approval yes / no / unclear.
7. Then an end-to-end check with the real Hermes, and report.

Stop and report after steps 1, 3 and 7.
