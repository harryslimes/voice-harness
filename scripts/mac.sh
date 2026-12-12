#!/usr/bin/env bash
# Run voice-harness natively on an Apple Silicon Mac (no Docker), as launchd agents:
# each service starts at login and is restarted if it exits.
#
#   scripts/mac.sh install            write ~/Library/LaunchAgents/dev.voice-harness.*.plist and start
#   scripts/mac.sh uninstall          stop and remove them
#   scripts/mac.sh start|stop|restart [service]
#   scripts/mac.sh status
#   scripts/mac.sh logs <service>     tail ~/Library/Logs/voice-harness/<service>.log
#
# Services (ports on 127.0.0.1):
#   serve            8770  the voice server
#   stt-cohere       4231  Cohere Transcribe 2, MLX bf16        (STT id cohere-2, default)
#   stt-cohere-4bit  4232  Cohere Transcribe 2, MLX 4-bit       (cohere-2-4bit)
#   stt-fluidaudio   4233  Parakeet v2, Core ML / Neural Engine (parakeet-v2-coreml; needs fluidaudiocli)
#   stt-onnx         4224  Parakeet v2, ONNX on CPU             (parakeet-v2, fallback)
#   tts-kokoro       4225  Kokoro                               (kokoro|...)
#   omnivoice        4226  OmniVoice, MLX bf16                  (omnivoice|...)
#   omnivoice-torch  4236  OmniVoice, PyTorch MPS               (omnivoice-torch|..., fallback)
#
# Needs uv (https://docs.astral.sh/uv/). Optional: FluidAudio's CLI at ~/.local/bin/fluidaudiocli
# (https://github.com/FluidInference/FluidAudio) for stt-fluidaudio. Settings for the voice
# server go in ~/.voice-harness/mac.env (sourced; e.g. VH_SPEECH_API_KEY=...).
# Clone voices for OmniVoice: ~/.voice-harness/omnivoice-voices/<name>.wav (+ <name>.txt).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="dev.voice-harness"
AGENTS="$HOME/Library/LaunchAgents"
LOGS="$HOME/Library/Logs/voice-harness"
STATE="$HOME/.voice-harness"
DOMAIN="gui/$(id -u)"
UVRUN='uv run --no-project --python 3.12'
WEB='--with fastapi --with "uvicorn[standard]"'
FLUID_CLI="${FLUIDAUDIO_CLI:-$HOME/.local/bin/fluidaudiocli}"

SERVICES=(serve stt-cohere stt-cohere-4bit stt-fluidaudio stt-onnx tts-kokoro omnivoice omnivoice-torch)

cmd_for() {  # the shell command line each service runs (from $ROOT)
  case "$1" in
    serve) echo "uv run voice-harness serve --agent fake --host 127.0.0.1 --port 8770" ;;
    stt-cohere) echo "LISTEN_PORT=4231 MLX_STT_MODEL=mlx-community/cohere-transcribe-2.0-bf16 $UVRUN --with mlx-audio==0.6.10 $WEB python services/stt-mlx/server.py" ;;
    stt-cohere-4bit) echo "LISTEN_PORT=4232 MLX_STT_MODEL=nativ-community/cohere-transcribe-2.0-4bit $UVRUN --with mlx-audio==0.6.10 $WEB python services/stt-mlx/server.py" ;;
    stt-fluidaudio) echo "LISTEN_PORT=4233 FLUIDAUDIO_CLI=$FLUID_CLI $UVRUN $WEB python services/stt-fluidaudio/server.py" ;;
    stt-onnx) echo "LISTEN_PORT=4224 $UVRUN --with onnx-asr[cpu,hub]==0.12.0 --with numpy $WEB python services/stt/server.py" ;;
    tts-kokoro) echo "LISTEN_PORT=4225 PYTORCH_ENABLE_MPS_FALLBACK=1 $UVRUN --with kokoro==0.9.4 --with soundfile --with numpy $WEB python services/tts/server.py" ;;
    omnivoice) echo "LISTEN_PORT=4226 OMNIVOICE_VOICES=$STATE/omnivoice-voices $UVRUN --with mlx-audio==0.6.10 $WEB python services/omnivoice-mlx/server.py" ;;
    omnivoice-torch) echo "LISTEN_PORT=4236 OMNIVOICE_VOICES=$STATE/omnivoice-voices PYTORCH_ENABLE_MPS_FALLBACK=1 $UVRUN --with omnivoice==0.2.1 --with soundfile $WEB python services/omnivoice/server.py" ;;
    *) echo "unknown service: $1" >&2; return 1 ;;
  esac
}

wanted() {  # services to install on this machine
  for s in "${SERVICES[@]}"; do
    if [[ $s == stt-fluidaudio && ! -x $FLUID_CLI ]]; then
      echo "skipping stt-fluidaudio: no fluidaudiocli at $FLUID_CLI" >&2
      continue
    fi
    echo "$s"
  done
}

stt_models() {  # VH_STT_MODELS for the voice server: what is installed, default first
  local m="cohere-2=http://127.0.0.1:4231,cohere-2-4bit=http://127.0.0.1:4232"
  [[ -x $FLUID_CLI ]] && m+=",parakeet-v2-coreml=http://127.0.0.1:4233"
  echo "$m,parakeet-v2=http://127.0.0.1:4224"
}

write_plist() {
  local name=$1 label="$PREFIX.$1" line
  line="$(cmd_for "$name")"
  local envsrc=""
  if [[ $name == serve ]]; then
    envsrc="export VH_STT_MODELS=\"$(stt_models)\" VH_STT_DEFAULT=cohere-2 VH_TTS_EXTRA=omnivoice-torch=omnivoice@http://127.0.0.1:4236; [ -f \"$STATE/mac.env\" ] && set -a && . \"$STATE/mac.env\" && set +a; "
  fi
  cat > "$AGENTS/$label.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string><string>-c</string>
    <string>cd "$ROOT" &amp;&amp; ${envsrc//&/&amp;}exec env $line</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>$LOGS/$name.log</string>
  <key>StandardErrorPath</key><string>$LOGS/$name.log</string>
</dict>
</plist>
EOF
  plutil -lint -s "$AGENTS/$label.plist"
}

loaded() { launchctl print "$DOMAIN/$PREFIX.$1" >/dev/null 2>&1; }
start() { loaded "$1" || launchctl bootstrap "$DOMAIN" "$AGENTS/$PREFIX.$1.plist"; }
stop() { loaded "$1" && launchctl bootout "$DOMAIN/$PREFIX.$1" || true; }

port_of() {
  case "$1" in serve) echo 8770;; stt-cohere) echo 4231;; stt-cohere-4bit) echo 4232;; stt-fluidaudio) echo 4233;;
    stt-onnx) echo 4224;; tts-kokoro) echo 4225;; omnivoice) echo 4226;; omnivoice-torch) echo 4236;; esac
}

case "${1:-}" in
  install)
    mkdir -p "$AGENTS" "$LOGS" "$STATE/omnivoice-voices"
    command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/" >&2; exit 1; }
    (cd "$ROOT" && uv sync -q)
    for s in $(wanted); do stop "$s"; write_plist "$s"; start "$s"; echo "installed $s"; done
    echo "logs: $LOGS; first start downloads models (several GB) — see: $0 status" ;;
  uninstall)
    for s in "${SERVICES[@]}"; do stop "$s"; rm -f "$AGENTS/$PREFIX.$s.plist"; done ;;
  start) for s in ${2:-$(wanted)}; do start "$s"; done ;;
  stop) for s in ${2:-${SERVICES[*]}}; do stop "$s"; done ;;
  restart) for s in ${2:-$(wanted)}; do loaded "$s" && launchctl kickstart -k "$DOMAIN/$PREFIX.$s" || start "$s"; done ;;
  status)
    for s in "${SERVICES[@]}"; do
      p=$(port_of "$s"); path=/health; [[ $s == serve ]] && path=/api/sessions
      if loaded "$s"; then st=$(curl -s -m 2 "http://127.0.0.1:$p$path" || echo "not answering"); else st="not installed"; fi
      printf "%-16s %-5s %s\n" "$s" "$p" "$st"
    done ;;
  logs) tail -n 50 -f "$LOGS/${2:?service}.log" ;;
  *) sed -n '2,27p' "$0"; exit 1 ;;
esac
