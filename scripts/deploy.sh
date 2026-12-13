#!/usr/bin/env bash
# Deploy to the LIVE voice server (127.0.0.1:8770, where real sessions run) on purpose:
# fast-forward the live checkout to the dev branch, wait until no session is active,
# then restart voice-harness-serve once. Develop and test on the dev instance first
# (scripts/dev.sh, port 8771); never restart the live server while developing.
#   scripts/deploy.sh            # from the dev worktree, after committing on `dev`
#   WAIT_MAX=1800 scripts/deploy.sh
set -euo pipefail
LIVE=${LIVE:-$HOME/Projects/voice-harness}
BRANCH=${BRANCH:-dev}
WAIT_MAX=${WAIT_MAX:-3600}
cd "$LIVE"
[ -z "$(git status --porcelain)" ] || { echo "live checkout has local changes; refusing" >&2; exit 1; }
git merge --ff-only "$BRANCH"
waited=0
while :; do
  s=$(curl -fsS --max-time 3 http://127.0.0.1:8770/api/sessions 2>/dev/null || echo '{}')
  active=$(python3 -c 'import json,sys; d=json.loads(sys.argv[1] or "{}"); print(d.get("active", -1))' "$s")
  if [ "$active" = "0" ]; then break; fi
  if [ "$active" = "-1" ]; then
    # older live server without /api/sessions: fall back to its log
    started=$(journalctl --user -u voice-harness-serve --since "-12h" --no-pager | grep -c "session started" || true)
    ended=$(journalctl --user -u voice-harness-serve --since "-12h" --no-pager | grep -c "session ended" || true)
    [ "$started" -le "$ended" ] && break
    active="~$((started - ended)) (from the log)"
  fi
  [ "$waited" -ge "$WAIT_MAX" ] && { echo "still $active active session(s) after ${WAIT_MAX}s; not restarting" >&2; exit 2; }
  [ $((waited % 60)) -eq 0 ] && echo "waiting: $active active session(s)"
  sleep 5; waited=$((waited + 5))
done
echo "idle; restarting voice-harness-serve at $(date '+%Y-%m-%d %H:%M:%S')"
systemctl --user restart voice-harness-serve
for _ in $(seq 60); do curl -fsS -o /dev/null http://127.0.0.1:8770/api/sessions 2>/dev/null && { echo "live server up at $(git log --oneline -1)"; exit 0; }; sleep 1; done
echo "live server did not come back" >&2; exit 3
