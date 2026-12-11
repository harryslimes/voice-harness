#!/usr/bin/env bash
# Start a VoxCPM checkout's LAN TTS server (scripts/lan_tts_server.py) on
# 127.0.0.1:8999 with a cloned voice, for the "voxcpm" voice backend.
#   VOXCPM_DIR      the VoxCPM checkout with a working .venv (set in local.env)
#   VOXCPM_PROMPT   reference wav (default: $VOXCPM_DIR/her_prompt.wav, transcript alongside as .txt)
# Start-up on GB10 sometimes fails with a spurious CUDA out-of-memory while the
# unified memory is under pressure; it is retried a few times.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f "$ROOT/local.env" ]] && { set -a; . "$ROOT/local.env"; set +a; }
: "${VOXCPM_DIR:?set VOXCPM_DIR in local.env}"
PROMPT="${VOXCPM_PROMPT:-$VOXCPM_DIR/her_prompt.wav}"
cd "$VOXCPM_DIR"
for attempt in 1 2 3; do
  echo "voxcpm: start attempt $attempt"
  .venv/bin/python scripts/lan_tts_server.py --host 127.0.0.1 --port 8999 \
    --prompt-wav "$PROMPT" --prompt-text-file "${PROMPT%.wav}.txt"
  status=$?
  [[ $status -eq 0 ]] && exit 0
  echo "voxcpm: exited with $status; retrying in 5 s" >&2
  sleep 5
done
exit 1
