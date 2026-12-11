#!/usr/bin/env bash
# Manage the local STT/TTS services (docker compose project "voice-harness").
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dc() { docker compose -f "$ROOT/services/compose.yaml" "$@"; }

case "${1:-}" in
  build)   dc build ;;
  up)      dc up -d --build ;;
  down)    dc down ;;
  restart) dc restart ;;
  status)  dc ps ;;
  logs)    dc logs -f "${2:-}" ;;
  smoke)   cd "$ROOT" && uv run python -m voice_harness.services_smoke ;;
  *) echo "usage: $0 {build|up|down|restart|status|logs [stt|tts]|smoke}"; exit 1 ;;
esac
