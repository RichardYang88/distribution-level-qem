# E8 real-hardware results (QRANN arm)

Chip: WK_C180_2 (OriginQ quantum cloud); mode: keymap -> full, user-approved.
Pinned qubit block: [39, 48, 49, 58, 67]; mapping ON.
Set: 36 circuits = 4 keymap (200 shots) + 16 calib + 16 science (1024 shots);
33,568 shots total; folds {1,3}; depths 38 (fold 1) - 107 (fold 3).
Key convention measured in-job: c0 (q2) at char 1, c1 (q3) at char 0;
all four key-map circuits deterministic 200/200.

8 held-out science rows scored on fold-1 distributions (fold 3 = ZNE lambda
axis), S=1024, single hardware realization, no repeats; maps trained on the
hardware's own calibration rows. Noiseless floor on the same rows:
RMSE 0.0617, MAE 0.0397, max 0.1272.

| method | RMSE | MAE |
|---|---|---|
| none | 0.8610 | 0.8337 |
| linv_calib | 1.7245 | 1.4517 |
| zne_richardson | 0.9256 | 0.8774 |
| zne_poly1 | 0.9256 | 0.8774 |
| dvaqem_linear_ce | 1.2788 | 0.9619 |
| dvaqem_linear_l2 | 1.3369 | 0.9885 |
| dvaqem_mlp_ce | 1.5911 | 1.2745 |
| dvaqem_mlp_l2 | 1.6635 | 1.3526 |
| dvaqem_linear_mse | 1.5874 | 1.3292 |
| retrain_decoder | 1.7437 | 1.5038 |

Coincidence audit (none = 0.8610 vs simulator strong 0.8610):
- Full precision differs: hw 0.8609972898351853 (recomputed bit-identically
  from raw counts by an independent script) vs sim strong 0.861017078115766
  (8-trial mean, 13-row split); Delta = 2e-5.
- Per-row residuals non-constant; row-wise different from the sim strong
  kernel (row 159: +1.29 hw vs +0.20 sim kernel); `hw_analyze.py` reads no
  simulator artifact. Aggregate coincidence only.

Zero-quota simulator scan (identical protocol + same analysis pipeline,
`scan_tvstar.py`; exact dm depolarizing p + readout flip q -> synthetic counts):

| p | q | TV1 | TV3 | none | ZNE | best gain |
|---|---|---|---|---|---|---|
| 0.02 | 0.05 | 0.303 | 0.396 | 0.742 | 0.620 | 4.23 |
| 0.03 | 0.05 | 0.326 | 0.399 | 0.830 | 0.740 | 2.53 |
| 0.04 | 0.05 | 0.361 | 0.427 | 0.908 | 0.834 | 2.24 |
| 0.05 | 0.05 | 0.362 | 0.405 | 0.952 | 0.897 | 1.39 |
| 0.06 | 0.05 | 0.398 | 0.429 | 1.011 | 0.982 | 1.08 |
| 0.08 | 0.05 | 0.440 | 0.430 | 1.070 | 1.071 | 0.99 |
| 0.05 | 0.02 | 0.356 | 0.405 | 0.938 | 0.876 | 2.26 |
| 0.08 | 0.02 | 0.413 | 0.430 | 1.046 | 1.034 | 0.97 |
| 0.12 | 0.02 | 0.449 | 0.430 | 1.094 | 1.107 | 0.89 |
| hw | -- | 0.380 | 0.393 | 0.861 | 0.926 | 0.67 |

Family flip (best gain < 1): TV1* ~ 0.40-0.41, none* ~ 1.01-1.05.
Hardware lies INSIDE the family success window yet fails -> device noise is
structurally outside the depolarizing+flip family, not merely stronger.

Mechanism diagnostics (`diag_hw.py`, science rows):
- Orientation: r(obs,y) hw fold1 = 0.60 (sign 5/8) at TV1=0.380; family keeps
  r = 0.91-0.99 at TV1 = 0.30-0.36, dropping to 0.57 only at its flip point.
  Between-row pairwise TV (fold 1): hw 0.336 > exact 0.302 >> sim-strong
  0.086 -> row dependence preserved in magnitude, scrambled in direction.
- Lambda response: mean |obs| fold1->fold3: hw 0.465->0.399 (ratio 0.86,
  Richardson lever <=19% of the 0.530 gap to noiseless 0.995); family ratio
  <=0.53 at comparable contraction (p.03q.05: 0.249->0.064). Fold-flat noise
  floor -> ZNE structurally impotent (explains ZNE > none on hw).
- Bin bias directional: fold-1 mean offsets (hw-exact) =
  (+0.042,+0.072,-0.080,-0.034) vs uniform-compression prediction
  (+0.042,+0.003,-0.028,-0.017): bin-01 excess 24x, bin-10 deficit 2.9x.
- Stationarity: calib chunk mean TV 0.238 vs science chunk 0.235 (no drift);
  maps fit calib in-sample 0.32-0.49 (none 1.02) but explode on science
  (1.28-1.74) -> row-dependent distortion; 8 calib rows support
  memorization, not transportable correction.

Reading: within the family, the verified ordering survives up to TV*~0.40;
this device is outside the family at depths 38-107, so every studied
mitigator amplifies noise without adding signal. Single realization: no
repeats; per-method gaps not separable from device drift. No further quota.

Artifacts: results/hw_qrann_raw_keymap.json, results/hw_qrann_raw.json,
results/hw_qrann.json, results/scan/. Commands: see HW_E8_PLAN.md;
diagnostics: `python3 diag_hw.py`, `python3 scan_tvstar.py`.