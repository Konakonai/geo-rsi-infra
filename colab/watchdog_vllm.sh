#!/usr/bin/env bash
# External vLLM / SSH-tunnel liveness watchdog for confirmatory RQ2 runs (P3 safeguard).
#
# Periodically probes a vLLM /v1/models endpoint while a target runner PID is alive.
# On --max-fails consecutive non-200/failed probes, logs the UTC timestamp and HTTP
# status code, sends SIGTERM to the target PID (escalating to SIGKILL after 10s if
# still alive), and exits with code 10 so a dead tunnel cannot drain the job queue
# with transport_error records. Exits 0 if the target PID exits cleanly first.
set -euo pipefail

URL="http://127.0.0.1:18000/v1/models"
TARGET_PID=""
API_KEY_ENV="GEO_RSI_API_KEY"
INTERVAL="15"
MAX_FAILS="2"
TIMEOUT="10"

usage() {
  cat <<'EOF'
Usage: colab/watchdog_vllm.sh --pid <PID> [options]

Options:
  --pid <PID>           Target process PID to monitor (required)
  --url <URL>           Probe URL (default: http://127.0.0.1:18000/v1/models)
  --api-key-env <VAR>   Env var holding Bearer token (default: GEO_RSI_API_KEY)
  --interval <SEC>      Seconds between probes (default: 15)
  --max-fails <N>       Consecutive failed probes before abort (default: 2)
  --timeout <SEC>       Per-probe curl connect/max timeout in seconds (default: 10)
  -h, --help            Show this help message

Exit codes:
  0   Target PID exited before watchdog triggered
  2   Invalid arguments
  10  Watchdog triggered and terminated target PID
EOF
}

log() {
  printf '[%s] [watchdog_vllm] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

is_pid_alive() {
  local pid="$1"
  if ! kill -0 "$pid" 2>/dev/null; then
    return 1
  fi
  if [ -r "/proc/${pid}/stat" ]; then
    local stat_line state
    stat_line="$(cat "/proc/${pid}/stat" 2>/dev/null || true)"
    if [ -z "$stat_line" ]; then
      return 1
    fi
    state="${stat_line##*) }"
    state="${state%% *}"
    case "$state" in
      Z|X|x) return 1 ;;
    esac
  else
    local pstat
    pstat="$(ps -o stat= -p "$pid" 2>/dev/null | tr -d '[:space:]' || true)"
    case "$pstat" in
      ""|Z*|X*) return 1 ;;
    esac
  fi
  return 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --url)
      [ $# -ge 2 ] || { echo "Error: --url requires a value" >&2; exit 2; }
      URL="$2"
      shift 2
      ;;
    --pid)
      [ $# -ge 2 ] || { echo "Error: --pid requires a value" >&2; exit 2; }
      TARGET_PID="$2"
      shift 2
      ;;
    --api-key-env)
      [ $# -ge 2 ] || { echo "Error: --api-key-env requires a value" >&2; exit 2; }
      API_KEY_ENV="$2"
      shift 2
      ;;
    --interval)
      [ $# -ge 2 ] || { echo "Error: --interval requires a value" >&2; exit 2; }
      INTERVAL="$2"
      shift 2
      ;;
    --max-fails)
      [ $# -ge 2 ] || { echo "Error: --max-fails requires a value" >&2; exit 2; }
      MAX_FAILS="$2"
      shift 2
      ;;
    --timeout)
      [ $# -ge 2 ] || { echo "Error: --timeout requires a value" >&2; exit 2; }
      TIMEOUT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "$TARGET_PID" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --pid must be a positive integer (got: '${TARGET_PID}')" >&2
  usage >&2
  exit 2
fi

if ! [[ "$MAX_FAILS" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --max-fails must be a positive integer (got: '${MAX_FAILS}')" >&2
  exit 2
fi

if ! [[ "$INTERVAL" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "Error: --interval must be a non-negative number (got: '${INTERVAL}')" >&2
  exit 2
fi

if ! [[ "$TIMEOUT" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "Error: --timeout must be a non-negative number (got: '${TIMEOUT}')" >&2
  exit 2
fi

if [ -n "$API_KEY_ENV" ] && ! [[ "$API_KEY_ENV" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
  echo "Error: --api-key-env must be a valid env var name (got: '${API_KEY_ENV}')" >&2
  exit 2
fi

log "START pid=${TARGET_PID} url=${URL} interval=${INTERVAL}s max_fails=${MAX_FAILS} timeout=${TIMEOUT}s api_key_env=${API_KEY_ENV:-none}"

consec_fails=0

while is_pid_alive "$TARGET_PID"; do
  curl_rc=0
  http_code=""
  api_key_val=""
  if [ -n "$API_KEY_ENV" ]; then
    api_key_val="${!API_KEY_ENV:-}"
  fi

  if [ -n "$api_key_val" ]; then
    http_code="$(printf 'header = "Authorization: Bearer %s"\n' "$api_key_val" | \
      curl -s -o /dev/null -w '%{http_code}' \
        --connect-timeout "$TIMEOUT" --max-time "$TIMEOUT" \
        -K - "$URL")" || curl_rc=$?
  else
    http_code="$(curl -s -o /dev/null -w '%{http_code}' \
      --connect-timeout "$TIMEOUT" --max-time "$TIMEOUT" \
      "$URL")" || curl_rc=$?
  fi
  http_code="${http_code:-000}"

  if [ "$curl_rc" -eq 0 ] && [ "$http_code" = "200" ]; then
    if [ "$consec_fails" -gt 0 ]; then
      log "PROBE_RECOVERED url=${URL} http_code=200 after_fails=${consec_fails} pid=${TARGET_PID}"
    fi
    consec_fails=0
  else
    consec_fails=$((consec_fails + 1))
    log "PROBE_FAIL (${consec_fails}/${MAX_FAILS}) url=${URL} http_code=${http_code} curl_rc=${curl_rc} pid=${TARGET_PID}"

    if [ "$consec_fails" -ge "$MAX_FAILS" ]; then
      if ! is_pid_alive "$TARGET_PID"; then
        log "Target pid=${TARGET_PID} already exited before abort; exiting 0"
        exit 0
      fi
      log "ABORT_TRIGGERED pid=${TARGET_PID} http_code=${http_code} curl_rc=${curl_rc}; sending SIGTERM"
      kill -TERM "$TARGET_PID" 2>/dev/null || true

      for _ in 1 2 3 4 5 6 7 8 9 10; do
        if ! is_pid_alive "$TARGET_PID"; then
          break
        fi
        sleep 1
      done

      if is_pid_alive "$TARGET_PID"; then
        log "PID ${TARGET_PID} still alive 10s after SIGTERM; sending SIGKILL"
        kill -KILL "$TARGET_PID" 2>/dev/null || true
        sleep 0.2
      fi

      log "ABORT_COMPLETE pid=${TARGET_PID} last_http_code=${http_code} exiting=10"
      exit 10
    fi
  fi

  if [[ "$INTERVAL" =~ ^[0-9]+$ ]]; then
    slept=0
    while [ "$slept" -lt "$INTERVAL" ] && is_pid_alive "$TARGET_PID"; do
      sleep 1
      slept=$((slept + 1))
    done
  else
    sleep "$INTERVAL"
  fi
done

log "Target pid=${TARGET_PID} exited cleanly; watchdog exiting 0"
exit 0
