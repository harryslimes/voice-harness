#!/usr/bin/env bash
# Start the voice server with settings from local.env (see local.env.example).
#   ./scripts/serve.sh                 # --agent openai on 127.0.0.1:8770
#   ./scripts/serve.sh --agent fake    # extra args go to `voice-harness serve`
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT/local.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  . "$ROOT/local.env"
  set +a
fi
cd "$ROOT"
exec uv run voice-harness serve "$@"
