#!/usr/bin/env bash
# qwen4-keepalive.sh — keep the resident qwen4-gsq-128k profile warm.
#
# The 1M fallback carries `ttl: 300`. When it expires llama-swap unloads everything, and the next
# request to the 128k profile pays a full engine start (~20 s for Strata) instead of answering.
# This script runs every 5 minutes: it reads GET /running and, only when nothing is loaded, sends
# a 1-token request to re-arm the 128k profile.
#
# Environment (set in qwen4-keepalive.service):
#   LLAMA_SWAP_URL   default http://127.0.0.1:8080
#   QWEN4_PROFILE    default qwen4-gsq-128k
#   QWEN4_TIMEOUT    default 180 (seconds; a cold Strata start is ~20 s, a 1M eviction adds more)
#
# Exit codes:
#   0  profile already loaded, or reloaded successfully
#   0  gateway unreachable — logged, not treated as a failure so the timer does not spam the journal
#   1  reload attempted and failed

set -uo pipefail

BASE="${LLAMA_SWAP_URL:-http://127.0.0.1:8080}"
PROFILE="${QWEN4_PROFILE:-qwen4-gsq-128k}"
TIMEOUT="${QWEN4_TIMEOUT:-180}"

log() { printf '%s qwen4-keepalive: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

running="$(curl -fsS --max-time 10 "${BASE}/running" 2>/dev/null)"
rc=$?
if (( rc != 0 )); then
  log "gateway unreachable at ${BASE} (curl exit ${rc}); nothing to do"
  exit 0
fi

# /running is either an empty body, an empty list, or one or more loaded models.
payload="${running//[[:space:]]/}"
if [[ -n "$payload" && "$payload" != "[]" && "$payload" != '{"running":[]}' ]]; then
  log "ok: model(s) already loaded"
  exit 0
fi

body="$(printf '{"model":"%s","messages":[{"role":"user","content":"ok"}],"max_tokens":1,"temperature":0,"stream":false}' "$PROFILE")"
code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time "$TIMEOUT" \
  -H 'Content-Type: application/json' --data-binary "$body" \
  "${BASE}/v1/chat/completions")"

if [[ "$code" == "200" ]]; then
  log "reloaded ${PROFILE}: http ${code}"
  exit 0
fi

log "reload failed for ${PROFILE}: http ${code}"
exit 1
