#!/usr/bin/env bash
# Dev instance of the voice server, from this worktree, on 127.0.0.1:8771 (loopback only).
# It reuses the running model containers (STT/TTS), so nothing extra loads on the GPU.
#   scripts/dev.sh            # (re)start it as the systemd user service voice-harness-dev
#   scripts/dev.sh stop | logs
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT=voice-harness-dev
case "${1:-start}" in
  stop) systemctl --user stop "$UNIT" 2>/dev/null || true ;;
  logs) journalctl --user -u "$UNIT" -f ;;
  start)
    systemctl --user stop "$UNIT" 2>/dev/null || true
    systemctl --user reset-failed "$UNIT" 2>/dev/null || true
    systemd-run --user --unit "$UNIT" --working-directory="$ROOT" --property=Restart=on-failure \
      "$ROOT/scripts/serve.sh" --port "${VH_DEV_PORT:-8771}" "${@:2}"
    for _ in $(seq 60); do curl -fsS -o /dev/null "http://127.0.0.1:${VH_DEV_PORT:-8771}/api/sessions" 2>/dev/null && { echo "dev server up on 127.0.0.1:${VH_DEV_PORT:-8771}"; exit 0; }; sleep 1; done
    echo "dev server did not come up; scripts/dev.sh logs" >&2; exit 1 ;;
esac
