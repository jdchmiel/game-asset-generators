#!/usr/bin/env bash
# probe_gpu_sampler.sh -- high-rate resource sampler to run ON the GPU box.
#
# Copy it over and run it in its own ssh session while a job runs elsewhere:
#   scp -P 9623 scripts/probe_gpu_sampler.sh 7700x:/tmp/
#   ssh -o BatchMode=yes -p 9623 7700x 'bash /tmp/probe_gpu_sampler.sh 90 0.5 8189'
#
# Emits one line per sample on stdout:
#   TS <epoch> GPU <util>:<vramMiB>:<watts>:<smMHz> CPU <pct-of-all-cores>
#      LA <load1> Q <running> <pending> MEM <MemAvailable_kB> SW <swapUsed_kB>
#      CG <comfyui_cgroup> <comfyui3d_cgroup> PROC <pid:MiB ...>
# Read-only: nvidia-smi / /proc / cgroup reads and one curl to the queue API.
set -u
SECS="${1:-60}"
INT="${2:-0.5}"
PORT="${3:-8188}"
OUT="${4:-/dev/stdout}"

NCPU=$(nproc)
read -r T0 I0 < <(awk '/^cpu /{print $2+$3+$4+$5+$6+$7+$8, $5}' /proc/stat)
END=$(( $(date +%s) + SECS ))

cg() { # container-name -> memory.current
  local id
  id=$(docker inspect -f '{{.Id}}' "$1" 2>/dev/null) || { echo 0; return; }
  cat "/sys/fs/cgroup/system.slice/docker-$id.scope/memory.current" 2>/dev/null || echo 0
}

while [ "$(date +%s)" -lt "$END" ]; do
  read -r T1 I1 < <(awk '/^cpu /{print $2+$3+$4+$5+$6+$7+$8, $5}' /proc/stat)
  DT=$((T1 - T0)); DI=$((I1 - I0)); T0=$T1; I0=$I1
  CPU=$(awk -v dt="$DT" -v di="$DI" -v n="$NCPU" \
        'BEGIN{ if (dt>0) printf "%.0f", 100*(dt-di)/dt/n; else printf "-1" }')
  G=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,clocks.sm \
        --format=csv,noheader,nounits | tr ', ' ':')
  P=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
        | tr '\n' ' ' | tr -s ' ')
  Q=$(curl -s -m 1 "http://localhost:$PORT/queue" \
        | python3 -c 'import json,sys;d=json.load(sys.stdin);print(len(d["queue_running"]),len(d["queue_pending"]))' 2>/dev/null \
        || echo "-1 -1")
  printf 'TS %s GPU %s CPU %s LA %s Q %s MEM %s SW %s CG %s %s PROC %s\n' \
    "$(date +%s.%N)" "$G" "$CPU" "$(awk '{print $1}' /proc/loadavg)" "$Q" \
    "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" \
    "$(awk '/SwapTotal/{t=$2} /SwapFree/{print t-$2}' /proc/meminfo)" \
    "$(cg comfyui)" "$(cg comfyui-3d)" "$P" >> "$OUT"
  sleep "$INT"
done
