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
#   PORT=8189 ./run_comfyui.sh  # different host port
#
# Logs:  docker logs -f comfyui      Stop: docker stop comfyui
#
# ComfyUI ships no authentication. Only the LAN may reach this port:
#   sudo ufw allow from 192.168.1.0/24 to any port 8188 proto tcp
set -euo pipefail

IMAGE="${IMAGE:-comfyui:local}"
DATA="${DATA:-/AI/models/comfyui}"
PORT="${PORT:-8188}"
NAME="${NAME:-comfyui}"

BUILD=0
FOREGROUND=0
for arg in "$@"; do
  case "$arg" in
    --build) BUILD=1 ;;
    --fg|-it) FOREGROUND=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg (try --help)" >&2; exit 1 ;;
  esac
done

if [[ $BUILD -eq 1 ]]; then
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  docker build -t "$IMAGE" -f "$here/docker/comfyui/Dockerfile" "$here/docker/comfyui"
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
  --rm
  --name "$NAME"
  -p "${PORT}:8188"
  -v "${DATA}/models:/models"
  -v "${DATA}/input:/input"
  -v "${DATA}/output:/output"
  -v "${DATA}/user:/user"
  -e HF_HUB_CACHE=/tmp/hf_cache
  -e HF_HOME=/tmp/hf
)

if [[ $FOREGROUND -eq 1 ]]; then
  exec docker run "${RUN_ARGS[@]}" -it "$IMAGE"
fi

docker run "${RUN_ARGS[@]}" -d "$IMAGE"
echo
echo "ComfyUI: http://localhost:${PORT}  (LAN: http://$(hostname -I 2>/dev/null | awk '{print $1}'):${PORT})"
echo "Logs:    docker logs -f $NAME"
echo "Stop:    docker stop $NAME"
