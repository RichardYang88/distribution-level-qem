#!/usr/bin/env bash
# P1 real repeated-submission replication driver (QRANN arm, WK_C180_2).
# Submits the frozen 36-circuit package R=5 times, spaced SPACING seconds apart
# so the submissions span different queue/calibration windows.  Incremental raw
# dumps after every group keep partial data if quota dies mid-run.  After the
# loop, aggregates with hw_replicate.py (full-stack refit per submission +
# paired test + measured drift SD + power).  Runs in background; survives session.
set -uo pipefail
cd /home/yqc/github/VAQEM/fusion_experiments
PY=/home/yqc/github/QEC/qenv/bin/python
SPACING=${SPACING:-600}          # seconds between submission starts
R=${R:-5}
STAMP=results/revision/p1_timestamps.txt
: > "$STAMP"
echo "P1_DRIVER_START $(date -u +%Y-%m-%dT%H:%M:%SZ) spacing=${SPACING}s R=${R}" | tee -a "$STAMP"
for k in $(seq 0 $((R-1))); do
  OUTK="results/hw_rep/raw_s$k.json"
  # skip a submission already complete (36 results) -- reuse, don't respend quota
  if [ -f "$OUTK" ] && "$PY" -c "import json,sys; d=json.load(open('$OUTK')); sys.exit(0 if len(d.get('results',[]))==36 else 1)" 2>/dev/null; then
    echo "s$k SKIP (already complete, 36 results)" | tee -a "$STAMP"
    continue
  fi
  rc=1
  for attempt in 1 2 3; do
    t0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    echo "s$k START attempt=$attempt $t0" | tee -a "$STAMP"
    "$PY" run_hw_qrann.py --mode run --chip-id WK_C180_2 --confirm \
        --out "$OUTK" \
        > "results/revision/log_p1_s$k.txt" 2>&1
    rc=$?
    t1=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    echo "s$k END rc=$rc attempt=$attempt $t1" | tee -a "$STAMP"
    [ "$rc" -eq 0 ] && break
    echo "s$k attempt $attempt failed rc=$rc (transient server error?); retry in 30s" | tee -a "$STAMP"
    sleep 30
  done
  if [ "$rc" -ne 0 ]; then
    echo "s$k FAILED after 3 attempts -- stopping; partial raw retained" | tee -a "$STAMP"
    break
  fi
  if [ "$k" -lt "$((R-1))" ]; then sleep "$SPACING"; fi
done
# aggregate only COMPLETE submissions (36 results); partial raws are excluded
RAWS=""
for k in $(seq 0 $((R-1))); do
  f="results/hw_rep/raw_s$k.json"
  if [ -f "$f" ] && "$PY" -c "import json,sys;d=json.load(open('$f'));sys.exit(0 if len(d.get('results',[]))==36 else 1)" 2>/dev/null; then
    RAWS="$RAWS $f"
  fi
done
echo "AGGREGATE_START $(date -u +%Y-%m-%dT%H:%M:%SZ) raws:$RAWS" | tee -a "$STAMP"
if [ -n "$RAWS" ]; then
  python3 hw_replicate.py --raws $RAWS > results/revision/log_p1_aggregate.txt 2>&1
  echo "AGGREGATE_END rc=$? $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$STAMP"
else
  echo "AGGREGATE_SKIP no complete raws" | tee -a "$STAMP"
fi
echo "P1_DRIVER_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$STAMP"
