# VAQEM / D-VAQEM fusion — revision notes

Publication-grade revision of `paper/main.tex`.  Every numeric claim is traced
to a stored artifact; claims are scoped to what the evidence supports.  This
file is the change log, the reviewer-response record, and the manifest of the
hardware replication package.

## 1. Change log

1. **Real confidence intervals (was: none / implied).**
   - Simulator: paired Holm–Wilcoxon tests across 32 configurations × 4 seeds
     (55 method-vs-none tests, n = 32 pairs each); 54/55 significant at
     Holm-adjusted α = 0.05.  `results/revision/sim_stats.json`.
   - Hardware: count-bootstrap percentile CIs, B = 2000, RNG seed 10000, full
     mitigation-stack refit per replicate.  `results/revision/hw_bootstrap.json`.
   - New Appendix `app:stats` (per-seed gain table `tab:seedgains`, paired-test
     subsection, hardware-bootstrap / power subsection, re-baselining note).

2. **Multi-seed evidence (was: single seed).**  Seeds {0,1,2,3} of the full
   benchmark (`run_revision_sims.sh`).  Best-map gain > 1 in all six
   configurations at every seed; per-config best-map means 1.83–7.88.  Headline
   retrain 8.4 and MLE 6.6 are seed-0 reference values (VQ-CNNI / AE-QIP
   readout-only); the multi-seed retrain mean is up to 7.88 (`tab:seedgains`).
   Sole non-significant test: AE-QIP readout-only `retrain_decoder` (gain 1.04,
   p_Holm = 0.93) — reported, not hidden.

3. **Sensitivity passes (was: none).**  Map iterations {200, 400, 800} and
   calibration size {9, 17, 25}; best-map gain stability and sign-flip audit in
   `app:stats`.  Artifacts `fusion_poc_iters{200,800}.json`,
   `fusion_poc_calib{9,25}.json`.

4. **De-overclaimed conclusion + abstract/intro.**  Removed universal-superiority
   wording; gains stated as ranges with the non-significant case named.  QRANN
   ZNE cap corrected from ≤1.5 to **≤1.8** (max gain across seeds = 1.742,
   seed 3 mild-noise); cross-arm range 1.0–2.9 retained.

5. **Re-baselining to rerun seed 0.**  The AE-QIP density-matrix kernel is
   floating-point sensitive (~1e-2); paper tables/figures regenerated from
   `results/revision/fusion_poc_seed0.json` via
   `make_report.py --results results/revision/fusion_poc_seed0.json --no-taskfigs`.
   QRANN / VQ-CNNI arms reproduce bit-exactly from the default artifact.
   `app:matrix` AE-QIP block (31 rows) regenerated and verified.

6. **Paired-gap bootstrap corrected.**  Between-replicate SD of the ZNE-vs-none
   RMSE gap = **0.0146**, percentile-CI width **0.058** (the earlier 0.054 was
   the *gain* CI width).  Power section + appendix updated; observed gap 0.065
   unchanged.  `results/revision/gap_boot.py` (B = 2000, seed 10000).

7. **Hardware claims re-audited** against `hw_bootstrap.json` /
   `p2_diagnostics.json` / `diag_hw.py`: in-sample map RMSE 0.32–0.49, science
   1.28–1.74, mean-row TV 0.249 (calib) / 0.268 (science), p_boot_ge1 = 0,
   best family fit residual TV 0.228, shot floor 0.021/0.035, orientation
   r = 0.597 [0.537, 0.647], fold ratio 0.859 [0.787, 1.021].

8. **P1 replication executed (R=5, real).**  `hw_replicate.py` implements the
   repeated-submission protocol; `--dry-run R` validates aggregation at zero
   quota.  The real replication ran 2026-12-09 on WK_C180_2: five independent
   submissions (33 568 shots each, span 18 min), full-stack refit per submission.
   The negative result reproduces (every mean gain < 1; ZNE paired p=0.009,
   mlp_l2 p=0.034); measured between-submission drift SD 0.052 (> the assumed
   0.03), MDE 0.086 at R=5.  `results/revision/hw_replication.json` (mode=real);
   driver `results/revision/run_p1_replication.sh`; see `P1_EXECUTION_PLAN.md`.

9. **Reproducibility appendix (`app:repro`) corrected** to name the seed-0
   re-baseline artifact and the `--results` flag, and to list `hw_replicate.py`.

## 2. Hardware replication package (P0 / P1 / P2)

| tier | question | script | artifact | status |
|---|---|---|---|---|
| P0 | shot noise + calibration-fit variability within one submission | `hw_bootstrap.py` (B=2000, seed 10000) | `results/revision/hw_bootstrap.json` | **done** |
| P1 | device drift between submissions | `hw_replicate.py` (`--dry-run R` / `--raws ...`) | `results/revision/hw_replication.json` | **done — real R=5, 2026-12-09** |
| P2 | is the hardware channel inside the scanned noise family? | `p2_diagnostics.py`, `diag_hw.py` | `results/revision/p2_diagnostics.json` | **done** |

- **P0** resamples the observed counts and refits the full stack per replicate;
  it bounds shot noise and fit variability but *not* drift.  Gain CIs, mean-row
  TV (0.249 / 0.268) and `p_boot_ge1 = 0` come from here.
- **P1** resubmits the identical 36-circuit package R ≥ 5 times as independent
  queue jobs, refits per submission, and runs a paired one-sample t-test across
  submissions on per-method RMSE vs none.  **Executed 2026-12-09 (R=5, real):**
  five submissions on WK_C180_2 spanning 18 min (01:03–01:21 UTC), 33 568 shots
  each.  The negative result reproduces — every mean gain-versus-none < 1
  (ZNE 0.898 p=0.009, mlp_l2 0.692 p=0.034, retrain 0.745 p=0.104, linv 0.798
  p=0.053); unmitigated RMSE drifts 0.679–1.150 (SD 0.206).  The ZNE-vs-none gap
  mean −0.109 has a *measured* between-submission SD 0.0518 (~1.7× the
  conservative 0.03 assumed a priori), so MDE(80% power, α=0.05, R=5) = 0.086;
  |0.109| > 0.086 → powered.  The 18-min span is likely one calibration window,
  so 0.052 is a **lower bound** on full drift (stated in paper + JSON
  `window_note`).  `--dry-run 5` (multinomial resampling, `mode=dry_run`,
  between-sub SD 0.0145 = shot-noise scale) remains the zero-quota pipeline
  check.  Artifacts: `results/hw_rep/raw_s{0..4}.json`,
  `results/revision/hw_replication.json` (mode=real); driver
  `results/revision/run_p1_replication.sh` (skip-existing + 3× retry).
- **P2** fits a 12-point (p,q) grid row-by-row to the hardware fold-1
  distributions; best fit leaves residual TV 0.228 (≫ shot floor 0.021), and
  orientation / depth-response / bias-symmetry diagnostics jointly place the
  hardware channel outside the scanned family.  **Path-1 extended-family
  diagnosis** (`results/revision/p2_extended.py` → `p2_extended.json`, zero
  quota): adding coherent gate over-rotation, T1 amplitude damping, T2 phase
  damping and asymmetric readout lowers the best residual only 0.228→0.203
  (still ~10× floor); the optimal T1/T2 rates collapse to 0 and the best fit
  stays orientation-preserving (r=0.997) unlike the hardware (r=0.597).  The
  negative result is robust to these richer physically motivated families —
  not an artifact of the narrow two-parameter scan.

## 3. Reviewer-response notes (point-by-point)

- **"No uncertainty quantification."**  Added paired Holm–Wilcoxon (simulator)
  and count-bootstrap percentile CIs (hardware); new `app:stats`.  Every headline
  gain now carries a CI or a significance test.
- **"Single seed / cherry-picked."**  Four seeds, all six configurations,
  per-seed table; the one non-significant case is named explicitly.
- **"Overclaimed superiority."**  Conclusion and abstract scoped to observed
  ranges; ZNE cap corrected to ≤1.8; no universal-best claim.
- **"Sensitivity to hyperparameters unknown."**  Iteration {200,400,800} and
  calibration {9,17,25} passes with sign-flip audit.
- **"Hardware result not reproducible / drift uncontrolled."**  Released P0/P1/P2
  scripts + artifacts; P1 **executed** (R=5 independent submissions, full-stack
  refit, paired test): the negative result reproduces (ZNE p=0.009) and the
  between-submission drift SD is measured (0.052), not assumed.  Submissions span
  one calibration window, so drift is a lower bound — stated, not overclaimed.
- **"Numbers not traceable."**  Re-baselined to rerun seed 0; `app:repro` names
  the exact artifact and `--results` flag; `app:matrix` regenerated bit-exact.

## 4. Reproduction commands

```bash
cd /home/yqc/github/VAQEM/fusion_experiments
export PATH=/home/yqc/texlive/2026/bin/x86_64-linux:$PATH   # revtex4-2.cls

# simulator: 4 seeds + sensitivity, then aggregate
bash run_revision_sims.sh                           # writes results/revision/fusion_poc_seed{0..3}.json etc.
python3 results/revision/stats_report.py            # -> sim_stats.json

# paper tables/figures from the re-baselined seed-0 artifact
python3 make_report.py --results results/revision/fusion_poc_seed0.json --no-taskfigs
cp figures/*.png paper/figures/

# hardware P0 / P2 (zero quota) and P1 dry-run (zero quota)
python3 hw_bootstrap.py
python3 p2_diagnostics.py
python3 results/revision/p2_extended.py --fit --rich   # path-1 extended noise-family diagnosis
python3 hw_replicate.py --dry-run 5                 # zero-quota pipeline check
# P1 real replication (executed 2026-12-09; spends ~169k shots):
#   bash results/revision/run_p1_replication.sh     # R=5 driver, skip+retry
python3 hw_replicate.py --raws results/hw_rep/raw_s0.json results/hw_rep/raw_s1.json \
    results/hw_rep/raw_s2.json results/hw_rep/raw_s3.json results/hw_rep/raw_s4.json

# table-row generators + P0 gap bootstrap + s0 verification (all in repo now)
python3 results/revision/gen_matrix.py              # app:matrix rows
python3 results/revision/gen_sens.py                # tab:sens rows + sign-flip audit
python3 results/revision/gap_boot.py                # ZNE-vs-none gap CI (B=2000)
python3 results/revision/verify_s0.py               # A1/A2/A4 check on raw_s0

# compile (3 passes for refs)
cd paper && pdflatex -interaction=nonstopmode main.tex >/dev/null \
  && pdflatex -interaction=nonstopmode main.tex >/dev/null \
  && pdflatex -interaction=nonstopmode main.tex
```

## 5. Pending / limitations

- **P1 real replication DONE** (R=5, 2026-12-09, ~169k shots; see
  `P1_EXECUTION_PLAN.md`).  Remaining limitation: the five submissions span
  18 min (one calibration window), so the measured drift SD 0.052 is a lower
  bound on full calibration drift; spanning multiple windows would need
  submissions hours apart (more quota + wall-clock).
- **Path-1 noise-family diagnosis DONE** (zero quota;
  `results/revision/p2_extended.py` → `p2_extended.json`): the hardware channel
  is outside not only the two-parameter depolarizing+readout family (residual
  TV 0.228) but also richer families adding coherent over-rotation, T1/T2
  relaxation and asymmetric readout (best residual 0.203, still ~10× the 0.021
  shot floor; optimal T1/T2 = 0; best fit r=0.997 vs hardware 0.597).  No
  single standard error mechanism explains the device channel; remedy still
  requires shallower encodings / error suppression / a quieter device.
- **Reproducibility tidy-up DONE:** the former `/tmp` helpers (`gap_boot.py`,
  `gen_matrix.py`, `gen_sens.py`, `verify_s0.py`, `p1_probe*.py`) now live in
  `results/revision/` with CWD-independent paths; headline retrain 8.4 / MLE 6.6
  are explicitly labelled seed-0 reference values (multi-seed retrain mean
  7.9±0.4 in `tab:seedgains`), and the main text points to `tab:sens` for
  retraining's calibration-size fragility.
- AE-QIP density-matrix kernel is floating-point sensitive (~1e-2); QRANN and
  VQ-CNNI arms are bit-exact across reruns.
- Hardware conclusion is structural (channel outside the scanned family AND
  richer coherent/relaxation/readout families), not a claim that any mitigator
  recovers the noiseless floor on this device.
