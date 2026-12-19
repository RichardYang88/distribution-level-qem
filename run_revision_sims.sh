#!/bin/bash
# run_revision_sims.sh -- revision statistics: multi-seed replication +
# protocol sensitivity (map iterations, calibration rows).  No test-set
# tuning: every run scores the same held-out protocol; sensitivity runs are
# descriptive robustness checks, not model selection.
set -e
cd /home/yqc/github/VAQEM/fusion_experiments
mkdir -p results/revision
cp -n results/fusion_poc.json results/revision/fusion_poc_orig.json
for s in 0 1 2 3; do
  echo "=== seed $s ==="
  python3 run_fusion_poc.py --seed "$s" > "results/revision/log_seed$s.txt" 2>&1
  cp results/fusion_poc.json "results/revision/fusion_poc_seed$s.json"
done
for it in 200 800; do
  echo "=== map-iters $it ==="
  python3 run_fusion_poc.py --seed 0 --map-iters "$it" \
      > "results/revision/log_iters$it.txt" 2>&1
  cp results/fusion_poc.json "results/revision/fusion_poc_iters$it.json"
done
for nc in 9 25; do
  echo "=== n-calib $nc ==="
  python3 run_fusion_poc.py --seed 0 --n-calib "$nc" \
      > "results/revision/log_calib$nc.txt" 2>&1
  cp results/fusion_poc.json "results/revision/fusion_poc_calib$nc.json"
done
# restore the original seed-0 artifact the paper tables are built from
cp results/revision/fusion_poc_orig.json results/fusion_poc.json
echo ALL_DONE