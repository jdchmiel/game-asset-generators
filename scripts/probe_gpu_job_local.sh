#!/usr/bin/env bash
# probe_gpu_job_local.sh -- submit ONE job from THIS box while the GPU box
# samples utilisation. Client-side wall time and the GPU-side samples share one
# clock, and no GPU work runs locally.
#
#   bash scripts/probe_gpu_job_local.sh <samples> -- <command...>
#
# Read-only: samples nvidia-smi, runs the command it is given, and copies a CSV
# out of /tmp on the GPU box. Starts/stops/touches no container.
set -u
GPUSH="${GPUSH:-ssh -o BatchMode=yes -p 9623 7700x}"
SAMPLES="${1:-400}"; shift
[ "${1:-}" = "--" ] && shift
[ "$#" -eq 0 ] && { echo "usage: $0 <samples> -- <command...>" >&2; exit 2; }

TMP=$(mktemp -d /tmp/hwprobe.XXXXXX)
CSV="$TMP/probe_dmon.csv"

$GPUSH 'pkill -f "nvidia-smi dmon" 2>/dev/null; rm -f /tmp/probe_dmon.csv; sleep 0.5; setsid nohup nvidia-smi dmon -s umt -c '"$SAMPLES"' -d 1 > /tmp/probe_dmon.csv 2>&1 < /dev/null & sleep 1; head -2 /tmp/probe_dmon.csv'

echo "=== GPU box memory before ==="
$GPUSH "free -b"

START=$(date +%s.%N)
/usr/bin/time -v "$@" 2>"$TMP/time.txt"
RC=$?
END=$(date +%s.%N)
echo "=== job exit=$RC  wall=$(echo "$END $START" | awk '{printf "%.2f s", $1-$2}') ==="
grep -E "Elapsed|User time|System time|Maximum resident|Percent of CPU" "$TMP/time.txt"

$GPUSH 'pkill -f "nvidia-smi dmon" 2>/dev/null; sleep 0.5; free -b; true' > /tmp/probe_after.txt
echo "=== GPU box memory after ==="
tail -3 /tmp/probe_after.txt
sleep 1
$GPUSH "cat /tmp/probe_dmon.csv" > "$CSV" 2>/dev/null

echo "=== dmon samples: $(grep -vc '^#' "$CSV") -> $CSV ==="
awk '!/^#/ && $2 ~ /^[0-9]+$/ {
  sm=$2; mm=$3; fb=$8; rx=$11; tx=$12;
  if(sm>psm)psm=sm; ssm+=sm;
  if(mm>pmm)pmm=mm; smm+=mm;
  if(fb>pfb)pfb=fb; sfb+=fb;
  if(n==0)fbo=fb;
  if(rx>prx)prx=rx; srx+=rx;
  if(tx>ptx)ptx=tx; stx+=tx;
  if(sm>0)busy++;
  n++;
} END {
  if(n==0){print "no dmon rows"; exit}
  printf "samples=%d seconds_with_sm_gt_0=%d\n", n, busy;
  printf "gpu_sm_pct    mean=%.1f peak=%d\n", ssm/n, psm;
  printf "gpu_mem_pct   mean=%.1f peak=%d\n", smm/n, pmm;
  printf "fb_MiB        mean=%.0f peak=%d first=%d\n", sfb/n, pfb, fbo;
  printf "rxpci_MBps    mean=%.1f peak=%d\n", srx/n, prx;
  printf "txpci_MBps    mean=%.1f peak=%d\n", stx/n, ptx;
}' "$CSV"
