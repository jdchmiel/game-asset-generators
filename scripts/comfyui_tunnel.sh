#!/usr/bin/env bash
#
# comfyui_tunnel.sh — reach the ComfyUI server when you are off the home LAN.
#
# The ComfyUI container on the 7700x box publishes 8188 on that machine only.
# From inside the home network you reach it directly at 192.168.1.151:8188 (the
# `7700x` ssh host). Anywhere else that address is unroutable and the only way
# in is an SSH tunnel through `7700x-remote`, which is the same machine on its
# public address.
#
#   ./scripts/comfyui_tunnel.sh start      # open the tunnel in the background
#   ./scripts/comfyui_tunnel.sh status     # is it up?
#   ./scripts/comfyui_tunnel.sh stop       # close it
#   ./scripts/comfyui_tunnel.sh run -- <cmd...>   # tunnel only for one command
#
# While the tunnel is up, point the tools at localhost:
#
#   export COMFYUI_ADDRESS=localhost:8188
#
# or let `run` do it for you:
#
#   ./scripts/comfyui_tunnel.sh run -- python generate_asset.py "mossy rock" -w texture_tile
#
# Exit 0 on success. The tunnel is a plain ssh process; nothing is installed
# and no port is opened on this machine beyond the loopback forward.
set -euo pipefail

SSH_HOST="${COMFYUI_SSH_HOST:-7700x-remote}"
LOCAL_PORT="${COMFYUI_TUNNEL_PORT:-8188}"
REMOTE_PORT="${COMFYUI_REMOTE_PORT:-8188}"
PIDFILE="${COMFYUI_TUNNEL_PIDFILE:-${XDG_RUNTIME_DIR:-/tmp}/comfyui-tunnel.pid}"
LOGFILE="${COMFYUI_TUNNEL_LOGFILE:-${XDG_RUNTIME_DIR:-/tmp}/comfyui-tunnel.log}"

usage() { sed -n '2,25p' "$0"; }

tunnel_pid() {
  [[ -f "$PIDFILE" ]] || return 1
  local pid
  pid="$(cat "$PIDFILE" 2>/dev/null)" || return 1
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || return 1
  printf '%s\n' "$pid"
}

api_answers() {
  curl -fsS --max-time 5 "http://localhost:${LOCAL_PORT}/system_stats" 2>/dev/null \
    | grep -q '"comfyui_version"'
}

start() {
  if pid="$(tunnel_pid)"; then
    echo "tunnel already running (pid ${pid})"
    api_answers && echo "ComfyUI answers on http://localhost:${LOCAL_PORT}"
    return 0
  fi

  # -f backgrounds ssh after authentication, -N opens no remote shell, and the
  # bind address is loopback on purpose so nothing else on the LAN can use the
  # tunnel as a proxy. -o ExitOnForwardFailure makes a busy local port a hard
  # failure instead of a silently useless tunnel.
  ssh -f -N \
    -o BatchMode=yes \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=4 \
    -L "127.0.0.1:${LOCAL_PORT}:localhost:${REMOTE_PORT}" \
    "$SSH_HOST"

  # `ssh -f` prints nothing, so recover the detached pid from the unique
  # forward argument rather than by process name.
  local pid
  pid="$(pgrep -f -- "-L 127.0.0.1:${LOCAL_PORT}:localhost:${REMOTE_PORT}" | head -1 || true)"
  [[ -n "$pid" ]] && printf '%s\n' "$pid" > "$PIDFILE"

  # The remote sshd needs a moment before the forward carries traffic.
  for _ in $(seq 1 15); do
    api_answers && {
      echo "tunnel up: http://localhost:${LOCAL_PORT} -> ${SSH_HOST}:${REMOTE_PORT}"
      echo "export COMFYUI_ADDRESS=localhost:${LOCAL_PORT}"
      return 0
    }
    sleep 1
  done

  echo "tunnel started but ComfyUI did not answer on localhost:${LOCAL_PORT}" >&2
  echo "check the container: ssh ${SSH_HOST} 'docker ps --filter name=comfyui'" >&2
  return 1
}

status() {
  if pid="$(tunnel_pid)"; then
    echo "tunnel running (pid ${pid})"
    if api_answers; then
      echo "ComfyUI answers on http://localhost:${LOCAL_PORT}"
      return 0
    fi
    echo "tunnel is up but ComfyUI is not answering on localhost:${LOCAL_PORT}" >&2
    return 1
  fi
  echo "no tunnel running"
  return 1
}

stop() {
  if pid="$(tunnel_pid)"; then
    kill "$pid"
    rm -f "$PIDFILE"
    echo "tunnel stopped (pid ${pid})"
    return 0
  fi
  echo "no tunnel running"
}

run_with_tunnel() {
  local started_here=0
  if ! tunnel_pid >/dev/null; then
    start || return 1
    started_here=1
  fi
  local rc=0
  COMFYUI_ADDRESS="localhost:${LOCAL_PORT}" "$@" || rc=$?
  [[ "$started_here" == 1 ]] && stop
  return "$rc"
}

case "${1:-start}" in
  start)  start ;;
  stop)   stop ;;
  status) status ;;
  run)
    shift
    [[ "${1:-}" == "--" ]] && shift
    [[ $# -gt 0 ]] || { echo "run needs a command (try --help)" >&2; exit 1; }
    run_with_tunnel "$@"
    ;;
  -h|--help) usage ;;
  *) echo "unknown command: $1 (try --help)" >&2; exit 1 ;;
esac
