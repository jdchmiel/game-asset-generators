#!/usr/bin/env bash
#
# wait_comfyui.sh — block until the ComfyUI HTTP API actually answers.
#
# ComfyUI takes ~25s after `docker run -d` before /system_stats responds, and
# much longer once it has to load a checkpoint. `docker ps` says "Up" almost
# immediately, which is why scripts that slept a fixed number of seconds kept
# racing the server and failing mid-batch.
#
#   ./scripts/wait_comfyui.sh                      # wait for COMFYUI_ADDRESS
#   ./scripts/wait_comfyui.sh --timeout 180        # give up after 3 minutes
#   ./scripts/wait_comfyui.sh --address host:port
#   ./scripts/wait_comfyui.sh --quick              # single probe, exit code only
#
# Exit 0 when the API answered, 1 on timeout. Safe to call from CI and from
# generate_asset.py's callers.
set -euo pipefail

COMFYUI_ADDRESS="${COMFYUI_ADDRESS:-192.168.1.151:8188}"
TIMEOUT=120
QUICK=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --address) COMFYUI_ADDRESS="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --quick)   QUICK=true; shift ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (try --help)" >&2; exit 1 ;;
  esac
done

URL="http://${COMFYUI_ADDRESS}/system_stats"
deadline=$(( $(date +%s) + TIMEOUT ))

probe() {
  # -f: a 5xx is a failure, not "the port is open". The endpoint answers with
  # JSON once the server loop is running, so require a JSON body rather than
  # trusting a connection that a proxy could have accepted.
  curl -fsS --max-time 5 "$URL" 2>/dev/null | grep -q '"comfyui_version"'
}

if $QUICK; then
  probe && exit 0
  echo "ComfyUI at ${COMFYUI_ADDRESS} is not answering" >&2
  exit 1
fi

printf 'waiting for %s ' "$URL"
while ! probe; do
  if (( $(date +%s) >= deadline )); then
    printf ' FAILED after %ss\n' "$TIMEOUT"
    echo "check: docker logs comfyui" >&2
    exit 1
  fi
  printf '.'
  sleep 2
done
printf ' up\n'
