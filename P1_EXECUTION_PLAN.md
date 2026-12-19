# P1 real repeated-submission replication — execution plan

Status tracker for the "pending quota" item of `REVISION_NOTES.md`.  User
confirmation to spend real-chip quota was given explicitly (2026-12-08); chip
`WK_C180_2` (same device as the paper's single submission).  This file breaks
the pending item into executable steps with shot budgets, exact commands and
acceptance criteria, and records live status.

## Shot budget

| step | circuits | shots each | shots | cumulative |
|---|---|---|---|---|
| 0. read-only probes (service/backend/blocks) | 0 | — | **0** | 0 |
| 1. key-map quota probe | 4 | 200 | **800** | 800 |
| 2. full submission s0 | 36 | 200/1024 | **33 568** | 34 368 |
| 2. full submission s1 | 36 | 200/1024 | **33 568** | 67 936 |
| 2. full submission s2 | 36 | 200/1024 | **33 568** | 101 504 |
| 2. full submission s3 | 36 | 200/1024 | **33 568** | 135 072 |
| 2. full submission s4 | 36 | 200/1024 | **33 568** | **168 640** |

Each full submission = 4 key-map × 200 + 16 calib × 1024 + 16 science × 1024.
The per-submission key-map re-derives the vendor bit convention from data
(never assumed).  Identical circuit package `results/hw_qrann_circuits.json`
(built 2026-10-16, frozen authors' weights, subset 2 of 26) for every
submission — no rebuild, no re-tuning.

## Steps and commands

```bash
cd /home/yqc/github/VAQEM/fusion_experiments
PY=/home/yqc/github/QEC/qenv/bin/python     # pyqpanda3 0.4.1 env

# STEP 0 (done, 0 shots): token/service/backend/chip checks
$PY results/revision/p1_probe.py            # service + backend OK
$PY results/revision/p1_probe2.py           # chip_info + best 5-qubit block
#   -> block [57, 67, 76, 85, 86] available; chip responds

# STEP 1 (800 shots): cheapest real call; validates quota + convention
$PY run_hw_qrann.py --mode keymap --chip-id WK_C180_2 --confirm \
    --out results/hw_rep/raw_keymap_probe.json

# STEP 2 (5 x 33 568 shots): sequential full submissions, different windows
for k in 0 1 2 3 4; do
  $PY run_hw_qrann.py --mode run --chip-id WK_C180_2 --confirm \
      --out results/hw_rep/raw_s$k.json \
      > results/revision/log_p1_s$k.txt 2>&1
done
#   driver: results/revision/run_p1_replication.sh (background, incremental
#   dumps after every group; a quota death keeps everything already received)

# STEP 3 (0 shots): per-submission full-stack refit + paired test + power
python3 hw_replicate.py --raws results/hw_rep/raw_s0.json \
    results/hw_rep/raw_s1.json results/hw_rep/raw_s2.json \
    results/hw_rep/raw_s3.json results/hw_rep/raw_s4.json
#   -> results/revision/hw_replication.json (mode=real)

# STEP 4 (0 shots): paper update + compile
#   sec:hardware "designed, pending quota" -> measured replication results;
#   power paragraph: measured between-submission SD replaces the assumed 0.03;
#   app:stats + REVISION_NOTES.md updated; pdflatex x3 (TeX Live 2026 PATH).
```

## Acceptance criteria

- **A1 (completeness):** every `raw_s{k}.json` has 36 circuit results
  (4 keymap + 16 calib + 16 science); each calib/science entry has
  `shots=1024` and counts summing to **1024 ± 1** (the vendor counts extraction
  rounds by ±1 shot on ~28% of circuits; `hw_analyze` normalizes by the observed
  sum, so this is a negligible 0.1% artifact, not a pipeline defect — the
  paper's original single submission carries the same quirk).
- **A2 (convention):** the 4 deterministic key-map circuits of each submission
  decode to their prepared labels; `hw_analyze.derive_keymap` succeeds per
  submission (convention measured, not assumed).
- **A3 (independence):** R = 5 submissions with distinct `submitted_utc`
  timestamps in different queue/calibration windows; timestamps recorded.
  The vendor's calibration schedule is not controllable — if submissions land
  in one calibration window, the measured between-submission SD is reported
  as a **lower bound** on drift, stated explicitly in the paper.
- **A4 (analysis):** `hw_replication.json` has `mode=real`, per-submission
  full-stack RMSEs (none / linv_calib / ZNE ×2 / 5 D-VAQEM maps / retrain),
  paired one-sample t-tests across submissions, measured between-submission
  SD of the ZNE-vs-none gap, and MDE at the measured SD.
- **A5 (paper):** the "designed, pending quota" paragraph is replaced by the
  measured result (ordering, CIs/tests, drift SD); the power calculation cites
  the measured SD; every number traceable to `hw_replication.json`; compile
  clean (no undefined refs, no overfull boxes).
- **A6 (honesty):** partial failure (quota death, chip offline) is reported as
  such — R actually achieved, partial data retained, paper claims scoped to
  the achieved R; no silent substitution of dry-run for real data.

## Risk register and mitigations

| risk | mitigation |
|---|---|
| quota exhaustion mid-run | incremental `_dump` after every group; partial raw kept; report achieved R honestly (A6) |
| **transient vendor server error** (observed: s1 science batch hit `java.lang.IllegalAccessError: DbRetryConfig.log` at 01:10Z; keymap group had succeeded) | driver retries each submission up to 3× with 30 s backoff; partial raw (<36 results) is re-submitted, complete raw (36) is skipped/reused; aggregation excludes partial raws |
| vendor queue > 1 h per batch | `_wait_job` polls + logs every 60 s; `--job-timeout 7200`; background driver survives session |
| chip offline / maintenance | step-1 probe fails cheaply (800 shots) before the 167 840-shot commitment; retry later |
| mapping drift between chunks | server-side mapping ON + pinned best block `[57,67,76,85,86]` (same policy as the paper's single submission) |
| fold-3 observable attenuation | expected physics, not a bug; per-submission analysis handles it identically |
| same calibration window for all R | record timestamps; report drift SD as lower bound (A3) |

## Live status

| step | status | evidence |
|---|---|---|
| 0. read-only probes | **DONE** 2026-12-09 01:0x UTC | service OK, backend OK, block [57,67,76,85,86] |
| 1. keymap probe (800 shots) | **DONE** 00:59:02Z | `raw_keymap_probe.json`: \|00>,\|01>,\|10> 200/200, \|11> 192/200 (4% readout flip); convention derivable |
| 2. s0 (33 568 shots) | **DONE** 01:02:13->01:03:10Z (57 s) | `raw_s0.json` 36 results; A1 ±1 quirk only; A2 keymap OK; full-stack refit reproduces the negative result (gains none/method: ZNE 0.949, mlp_l2 0.535, retrain 0.410, linv 0.613; floor 0.06173) |
| 2. s1 (33 568 shots) | **DONE** 01:12:41->01:13:28Z (retry 1) | first attempt hit transient vendor `DbRetryConfig` Java error after keymap; retry succeeded; `raw_s1.json` 36 results |
| 2. s2 (33 568 shots) | **DONE** 01:15:28->01:16:25Z | `raw_s2.json` 36 results |
| 2. s3 (33 568 shots) | **DONE** 01:18:25->01:19:11Z | `raw_s3.json` 36 results |
| 2. s4 (33 568 shots) | **DONE** 01:19:58->01:21:10Z | `raw_s4.json` 36 results |
| 3. aggregation | **DONE** 01:21:13Z (mode=real, R=5) | `results/revision/hw_replication.json`; per-sub timestamps + span 18.0 min + window_note embedded |
| 4. paper update + compile | **DONE** 09:26 local | 7 locations updated; pdflatex ×3 EXIT=0; no undefined refs/citations; Overfull=0; 14 pages |

## Result (R=5, real, WK_C180_2, 2026-12-09, span 18 min)

The hardware **negative result reproduces** across five independent submissions:
the mean gain-versus-none is below unity for **every** method (gain = none/method,
<1 = worse than unmitigated).

| method | mean gain | between-sub gain SD | paired t p (vs none) |
|---|---|---|---|
| none | 1.000 | — | — |
| zne_richardson | 0.898 | 0.049 | **0.009** |
| dvaqem_mlp_l2 | 0.692 | 0.185 | **0.034** |
| dvaqem_mlp_ce | 0.726 | 0.186 | 0.053 |
| linv_calib | 0.798 | 0.155 | 0.053 |
| dvaqem_linear_l2 | 0.866 | 0.128 | 0.088 |
| dvaqem_linear_mse | 0.856 | 0.150 | 0.101 |
| retrain_decoder | 0.745 | 0.231 | 0.104 |
| dvaqem_linear_ce | 0.879 | 0.147 | 0.128 |

- Unmitigated RMSE drifts across submissions: 0.679–1.150, mean 0.963, SD 0.206.
- ZNE-vs-none gap: mean **−0.109**, measured between-submission SD **0.0518**
  (~1.7× the conservative 0.03 assumed a priori).
- MDE (80% power, α=0.05, R=5) at measured SD = **0.086**; observed |0.109| > 0.086
  → the ZNE degradation is statistically powered (p=0.009).
- ZNE and mlp_l2 significantly worse than none (p<0.05); other methods worse in
  mean but not resolved at R=5 (high between-submission variance).

## Acceptance criteria — all met

- **A1** ✓ all 5 raws have 36 results; calib/science shots=1024 (counts sum 1024±1,
  vendor rounding, normalized by analyze).
- **A2** ✓ keymap derived per submission (analyze succeeded for all 5).
- **A3** ✓ R=5 distinct timestamps (01:03:10–01:21:10Z, span 18 min); one
  calibration window → drift SD reported as lower bound (stated in paper + JSON).
- **A4** ✓ hw_replication.json mode=real, per-sub full-stack RMSEs, paired tests,
  measured drift SD 0.0518, MDE 0.086.
- **A5** ✓ paper updated (abstract, ordering caveat, hardware bootstrap,
  replication paragraph, conclusion, app:stats power, app:repro); compile clean.
- **A6** ✓ honest: s1 transient vendor error retried (not hidden); window caveat;
  claims scoped to this device; no dry-run substituted for real data.

**Total quota spent:** 800 (probe) + 800 (s1 failed attempt keymap) + 5×33 568
(successful) = **169 440 shots**.  Driver: skip-existing + 3× retry logic in
`results/revision/run_p1_replication.sh`.
