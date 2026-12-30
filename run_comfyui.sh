#!/usr/bin/env bash
#
# Start ComfyUI on the 7700x.
#
# Mirrors triton-throughput-tester's run_triton.sh: one docker run, no
# compose, no volumes-of-Docker's-choosing. The image is disposable code;
# every byte of real data (models, inputs, outputs, ComfyUI's user/workflow
# state) lives on the host under /AI/models/comfyui. Delete the container or
# the image whenever you like -- the data survives.
#
#   ./run_comfyui.sh            # start detached
#   ./run_comfyui.sh --build    # rebuild the image first
#   ./run_comfyui.sh --fg       # run attached to this terminal (Ctrl-C stops it)
#   ./run_comfyui.sh --status   # is it up? what did it die with?
#   PORT=8189 ./run_comfyui.sh  # different host port
#
# One GPU container at a time is enforced (10 GB VRAM holds one model pack).
# The image-to-3D server is a separate image, container and port, and wants a
# persistent HF cache because its node auto-downloads model folders:
#
#   docker stop comfyui
#   IMAGE=comfyui:3d DOCKERFILE=comfyui-3d NAME=comfyui-3d PORT=8189 \
#     HF_CACHE_DIR=/AI/models/comfyui/hf_cache ./run_comfyui.sh --build
#
# Logs:  docker logs -f comfyui      Stop: docker stop comfyui
#
# The container is persistent (no --rm) and restarts with the daemon, so a
# crash leaves the container -- and its logs -- behind for inspection.
# Starting blocks until the HTTP API answers (scripts/wait_comfyui.sh); the
# server needs ~25s after `docker run -d` before /system_stats responds.
#
# ComfyUI ships no authentication. Only the LAN may reach this port:
#   sudo ufw allow from 192.168.1.0/24 to any port 8188 proto tcp
set -euo pipefail

IMAGE="${IMAGE:-comfyui:local}"
DATA="${DATA:-/AI/models/comfyui}"
PORT="${PORT:-8188}"
NAME="${NAME:-comfyui}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BUILD=0
FOREGROUND=0
for arg in "$@"; do
  case "$arg" in
    --build) BUILD=1 ;;
    --fg|-it) FOREGROUND=1 ;;
    --status)
      docker ps --filter "name=^${NAME}$" --format "{{.Status}}"
      docker inspect "$NAME" --format 'exit={{.State.ExitCode}} oom={{.State.OOMKilled}} finished={{.State.FinishedAt}}' 2>/dev/null
      "$(dirname "${BASH_SOURCE[0]}")/scripts/wait_comfyui.sh" --quick --address "localhost:${PORT}" \
        && echo "api: answering" || echo "api: not answering"
      exit 0 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg (try --help)" >&2; exit 1 ;;
  esac
done

# A leftover container (e.g. one that crashed) would block the new `docker run`
# by name. Report it instead of silently failing.
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "container '$NAME' is already running" >&2
    exit 1
  fi
  echo "removing stale stopped container '$NAME' (logs are gone with it -- copy them first if needed)" >&2
  docker rm "$NAME" >/dev/null
fi

if [[ $BUILD -eq 1 ]]; then
  docker build -t "$IMAGE" -f "$here/docker/${DOCKERFILE:-comfyui}/Dockerfile" "$here/docker/${DOCKERFILE:-comfyui}"
fi

# Model data is bind-mounted, never baked in and never in a Docker volume.
# Create the host layout up front so Docker doesn't make root-owned dirs.
for sub in models input output user; do
  if [[ ! -d "$DATA/$sub" ]]; then
    echo "creating $DATA/$sub"
    mkdir -p "$DATA/$sub"
  fi
done

# The HF CLI writes a snapshot cache + symlinks into ~/.cache/huggingface by
# default. Point it somewhere disposable so /AI/models/comfyui only ever
# holds the flat .safetensors/.gguf files ComfyUI expects.
# (Set it for downloads too -- see docs/comfyui-setup.md.)
RUN_ARGS=(
  --gpus all
  --name "$NAME"
  --restart unless-stopped
  -p "${PORT}:8188"
  # Models are read-only: ComfyUI never needs to write there, and a rogue
  # auto-download must not be able to shadow the curated host layout.
  -v "${DATA}/models:/models:ro"
  -v "${DATA}/input:/input"
  -v "${DATA}/output:/output"
  -v "${DATA}/user:/user"
  -e HF_HUB_CACHE=/tmp/hf_cache
  -e HF_HOME=/tmp/hf
)

# comfyui-3d's node pack auto-downloads diffusers model *folders* (multi-GB),
# not the flat files this deployment curates by hand. Disposable is fine for a
# cache nothing fetches, but on that image every container restart would
# re-download gigabytes, so point the cache at the host instead:
#   HF_CACHE_DIR=/AI/models/comfyui/hf_cache IMAGE=comfyui:3d ... ./run_comfyui.sh
# It stays a separate directory rather than going under models/ because
# models/ is mounted read-only on purpose and is flat-file curated.
if [[ -n "${HF_CACHE_DIR:-}" ]]; then
  mkdir -p "$HF_CACHE_DIR"
  RUN_ARGS+=(
    -v "${HF_CACHE_DIR}:/hf_cache"
    -e HF_HUB_CACHE=/hf_cache/hub
    -e HF_HOME=/hf_cache
  )
fi

# Only one GPU container at a time. The 3080 has 10 GB and both images load a
# multi-GB model, so a second one does not slow the first down -- it OOMs it.
# The failure is easy to misread as a bad model, so refuse up front instead.
# (ComfyUI's own history confirms the same constraint: never load SD1.5 and
# SDXL together.)
# There is no "is this container using the GPU" filter in `docker ps`, and on
# this box every running container is ours and wants the GPU -- so any other
# running name counts. Being wrong here only costs a flag to set.
# The `grep -vx` here exits 1 in the normal case (nothing else running), and
# this script runs under `set -e`, where a failed command substitution in an
# assignment aborts the whole run -- so the `|| true` is load-bearing, not
# decoration.
OTHER_GPU="$(docker ps --format '{{.Names}}' | grep -vx "$NAME" | tr '\n' ' ' || true)"
if [[ "${ALLOW_GPU_SHARE:-0}" != "1" && -n "$OTHER_GPU" ]]; then
  echo "another container is already running: $OTHER_GPU" >&2
  echo "10 GB of VRAM holds one model pack at a time -- docker stop it first, or set ALLOW_GPU_SHARE=1 if you know otherwise." >&2
  exit 1
fi

# Extra ComfyUI arguments, appended after the image's fixed ENTRYPOINT args.
# Handy for working around a bad default without rebuilding, e.g.
#   EXTRA_ARGS="--enable-dynamic-vram" ./run_comfyui.sh
# shellcheck disable=SC2206  # intentional word-splitting of a simple flag list
EXTRA=(${EXTRA_ARGS:-})

if [[ $FOREGROUND -eq 1 ]]; then
  exec docker run "${RUN_ARGS[@]}" -it "$IMAGE" "${EXTRA[@]}"
fi

docker run "${RUN_ARGS[@]}" -d "$IMAGE" "${EXTRA[@]}"
echo
echo "ComfyUI: http://localhost:${PORT}  (LAN: http://$(hostname -I 2>/dev/null | awk '{print $1}'):${PORT})"
echo "Logs:    docker logs -f $NAME"
echo "Stop:    docker stop $NAME"

# `docker run -d` returns long before the HTTP API answers (~25s, plus model
# loading). Block here so a caller can queue a job immediately after starting
# the server instead of racing it.
COMFYUI_ADDRESS="localhost:${PORT}" "$here/scripts/wait_comfyui.sh"
