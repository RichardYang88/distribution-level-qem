# D-VAQEM x QRANN x AE-QIP fusion PoC -- report

Generated 2026-12-08 23:20:29 from `results/fusion_poc.json`.

## Protocol
- Run: 2026-12-08 22:51:16  (total 451 s), seed=0, trials=8, calib/test probes=17/13, map iters=400.
- Frozen noiseless decoders (per arm) + held-out probe grids; multinomial finite-shot sampling per trial (S: AE-QIP 4096, QRANN 1024, VQ-CNNI 1024).  For QRANN the frozen decoder *is* the authors' observable (a linear functional of the measured pair's 4-bin distribution), so nothing is fitted in that arm.
- Methods: none / readout inversion (known & calibrated) / folded ZNE (richardson, poly1) / task-native MLE (AE-QIP) / D-VAQEM maps (linear & mlp; ce, l2, shot-aware mse) / decoder retraining.
- Noise: AE-QIP analytic eps-shrinkage + readout flip, plus an exact Aer density-matrix config of the real GQAE circuit (per-gate depolarizing); QRANN = the authors' 5-qubit circuit on their alloy dataset, exact Aer density-matrix with per-gate depolarizing + analytic 2-bit readout flip and unitary folding (1/3/5); VQ-CNNI the original D-VAQEM exact simulator.

## Headline (unmitigated vs best)

| arm | config | noise | shots | n_trials | rmse_none | best_method | rmse_best | gain_best |
|---|---|---|---|---|---|---|---|---|
| aeqip | readout_only | analytic eps=0.0, q=0.03 | 4096 | 8 | 0.0309 | mle_oracle | 0.0047 | 6.63 |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | 4096 | 8 | 0.0683 | mle_oracle | 0.0237 | 2.89 |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | 4096 | 8 | 0.0381 | dvaqem_linear_mse | 0.0139 | 2.74 |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | 1024 | 8 | 0.4509 | dvaqem_mlp_l2 | 0.1613 | 2.80 |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | 1024 | 8 | 0.8610 | dvaqem_mlp_l2 | 0.2573 | 3.35 |
| vqcnni | depol_readout | depol p=0.01, readout q=0.02 | 1024 | 8 | 0.5133 | retrain_decoder | 0.0608 | 8.44 |

![RMSE panels](figures/fig_rmse_panels.png)

![Gain heatmap](figures/fig_improvement_heat.png)

## Arm: AE-QIP inner product (K=8)

| config | method | rmse | rmse_std | mae | gain_vs_none | swpe_db_median |
|---|---|---|---|---|---|---|
| readout_only | none | 0.0309 | 0.0021 | 0.0210 | 1.00 |  |
| readout_only | linv_known | 0.0161 | 0.0034 | 0.0106 | 1.91 |  |
| readout_only | linv_calib | 0.0162 | 0.0034 | 0.0107 | 1.91 |  |
| readout_only | mle_ideal | 0.0552 | 0.0005 | 0.0335 | 0.56 |  |
| readout_only | mle_oracle | 0.0047 | 0.0021 | 0.0031 | 6.63 |  |
| readout_only | dvaqem_linear_ce | 0.0218 | 0.0028 | 0.0178 | 1.42 |  |
| readout_only | dvaqem_linear_l2 | 0.0162 | 0.0038 | 0.0108 | 1.91 |  |
| readout_only | dvaqem_mlp_ce | 0.0205 | 0.0020 | 0.0139 | 1.51 |  |
| readout_only | dvaqem_mlp_l2 | 0.0259 | 0.0020 | 0.0171 | 1.19 |  |
| readout_only | dvaqem_linear_mse | 0.0388 | 0.0016 | 0.0258 | 0.80 |  |
| readout_only | retrain_decoder | 0.0267 | 0.0047 | 0.0217 | 1.16 |  |
| depol_plus_readout | none | 0.0683 | 0.0027 | 0.0518 | 1.00 |  |
| depol_plus_readout | linv_calib | 0.0250 | 0.0049 | 0.0155 | 2.73 |  |
| depol_plus_readout | mle_ideal | 0.1300 | 0.0005 | 0.0904 | 0.53 |  |
| depol_plus_readout | mle_oracle | 0.0237 | 0.0121 | 0.0105 | 2.89 |  |
| depol_plus_readout | dvaqem_linear_ce | 0.0512 | 0.0038 | 0.0366 | 1.33 |  |
| depol_plus_readout | dvaqem_linear_l2 | 0.0251 | 0.0048 | 0.0154 | 2.72 |  |
| depol_plus_readout | dvaqem_mlp_ce | 0.0261 | 0.0025 | 0.0179 | 2.62 |  |
| depol_plus_readout | dvaqem_mlp_l2 | 0.0239 | 0.0024 | 0.0150 | 2.86 |  |
| depol_plus_readout | dvaqem_linear_mse | 0.0382 | 0.0022 | 0.0288 | 1.79 |  |
| depol_plus_readout | retrain_decoder | 0.0366 | 0.0040 | 0.0300 | 1.87 |  |
| exact_dm_pgate | none | 0.0381 | 0.0023 | 0.0311 | 1.00 |  |
| exact_dm_pgate | linv_calib | 0.0886 | 0.0319 | 0.0601 | 0.43 |  |
| exact_dm_pgate | mle_ideal | 0.0680 | 0.0007 | 0.0534 | 0.56 |  |
| exact_dm_pgate | mle_oracle | 0.0578 | 0.0013 | 0.0329 | 0.66 |  |
| exact_dm_pgate | dvaqem_linear_ce | 0.0301 | 0.0024 | 0.0215 | 1.27 |  |
| exact_dm_pgate | dvaqem_linear_l2 | 0.0300 | 0.0023 | 0.0208 | 1.27 |  |
| exact_dm_pgate | dvaqem_mlp_ce | 0.0189 | 0.0021 | 0.0128 | 2.02 |  |
| exact_dm_pgate | dvaqem_mlp_l2 | 0.0188 | 0.0024 | 0.0137 | 2.02 |  |
| exact_dm_pgate | dvaqem_linear_mse | 0.0139 | 0.0039 | 0.0102 | 2.74 |  |
| exact_dm_pgate | retrain_decoder | 0.0245 | 0.0042 | 0.0202 | 1.56 |  |

## Arm: QRANN alloy-property regression (K=4, authors' model)

| config | method | rmse | rmse_std | mae | gain_vs_none | swpe_db_median |
|---|---|---|---|---|---|---|
| mild | none | 0.4509 | 0.0133 | 0.4099 | 1.00 |  |
| mild | linv_known_readout | 0.3993 | 0.0150 | 0.3659 | 1.13 |  |
| mild | linv_calib | 0.1825 | 0.0365 | 0.1449 | 2.47 |  |
| mild | zne_richardson | 0.2919 | 0.0324 | 0.2459 | 1.55 |  |
| mild | zne_poly1 | 0.3327 | 0.0233 | 0.3112 | 1.36 |  |
| mild | dvaqem_linear_ce | 0.1783 | 0.0319 | 0.1362 | 2.53 |  |
| mild | dvaqem_linear_l2 | 0.1766 | 0.0324 | 0.1341 | 2.55 |  |
| mild | dvaqem_mlp_ce | 0.1646 | 0.0206 | 0.1177 | 2.74 |  |
| mild | dvaqem_mlp_l2 | 0.1613 | 0.0213 | 0.1158 | 2.80 |  |
| mild | dvaqem_linear_mse | 0.1808 | 0.0329 | 0.1343 | 2.49 |  |
| mild | retrain_decoder | 0.1912 | 0.0369 | 0.1378 | 2.36 |  |
| strong | none | 0.8610 | 0.0168 | 0.7756 | 1.00 |  |
| strong | linv_known_readout | 0.8083 | 0.0212 | 0.7241 | 1.07 |  |
| strong | linv_calib | 0.5216 | 0.0749 | 0.4429 | 1.65 |  |
| strong | zne_richardson | 0.7026 | 0.0461 | 0.6246 | 1.23 |  |
| strong | zne_poly1 | 0.8427 | 0.0206 | 0.7529 | 1.02 |  |
| strong | dvaqem_linear_ce | 0.3403 | 0.0692 | 0.2735 | 2.53 |  |
| strong | dvaqem_linear_l2 | 0.3376 | 0.0704 | 0.2709 | 2.55 |  |
| strong | dvaqem_mlp_ce | 0.2575 | 0.0543 | 0.1881 | 3.34 |  |
| strong | dvaqem_mlp_l2 | 0.2573 | 0.0517 | 0.1849 | 3.35 |  |
| strong | dvaqem_linear_mse | 0.3192 | 0.0682 | 0.2564 | 2.70 |  |
| strong | retrain_decoder | 0.4086 | 0.0853 | 0.3385 | 2.11 |  |

## Arm: VQ-CNNI phase estimation (N=4)

| config | method | rmse | rmse_std | mae | gain_vs_none | swpe_db_median |
|---|---|---|---|---|---|---|
| depol_readout | none | 0.5133 | 0.0432 | 0.3867 | 1.00 | -10.67 |
| depol_readout | linv_known_fit | 0.0797 | 0.0098 | 0.0668 | 6.44 | -25.20 |
| depol_readout | linv_calib | 0.0643 | 0.0052 | 0.0510 | 7.98 | -27.62 |
| depol_readout | zne_richardson | 0.1758 | 0.0260 | 0.1344 | 2.92 | -20.40 |
| depol_readout | dvaqem_linear_ce | 0.0715 | 0.0106 | 0.0592 | 7.18 | -25.64 |
| depol_readout | dvaqem_mlp_ce | 0.0664 | 0.0086 | 0.0544 | 7.73 | -26.79 |
| depol_readout | dvaqem_linear_mse | 0.0640 | 0.0051 | 0.0508 | 8.02 | -27.59 |
| depol_readout | retrain_decoder | 0.0608 | 0.0061 | 0.0499 | 8.44 | -27.65 |

## QRANN arm: provenance and reproduction of the authors' model

- Source code: `/home/yqc/github/VAQEM/A_quantum_residual_attention_neural_network_for_high_precision_material_property_prediction/materials_property_prediction` (circuit builders copied verbatim; dataset `.npy` files unmodified).
- Circuit: 5 qubits -- QRAL(5 qubits) + QPL([0,1]->[2,3]) + QRAL(3 qubits on q2,q3,q4); 4 input + 20 weight parameters; measured pair [2, 3].
- Observable/readout: 2*Z_2 Z_3, i.e. the pooled pair's 4-bin distribution contracted with 2*(-1)^parity -> the harness's K=4 histogram is the model's native readout and the frozen decoder is the observable itself (no classical head)
- Executed with qiskit 2.5.2 + qiskit-aer 0.17.2; the authors pinned qiskit 1.0.2 with qiskit-machine-learning 0.7.2. qiskit 2.5 removed the V1 reference Estimator that qiskit-machine-learning 0.7.2 builds on, so QRANN.py cannot be imported in this repo's environment; the model is re-executed with qiskit-2.5 primitives and validated against the authors' stack instead.
- Frozen model for the noise experiments: few-shot subset 2/26 (`median_r2`); its noiseless accuracy on the authors' 224-row test set: R^2=0.9873, RMSE=0.1172; on the 13 rows used by the fusion protocol: RMSE=0.1385 (the accuracy floor every mitigation method is scored against).

### Few-shot reproduction (their Table 4 vs our re-execution)

| quantity | paper_table4 | our_reexecution |
|---|---|---|
| test R^2 | 0.984 +- 0.010 | 0.9801 +- 0.0158 |
| test RMSE | 0.127 +- 0.036 | 0.1388 +- 0.0474 |
| test MAE | 0.086 +- 0.017 | 0.0904 +- 0.0184 |
| few-shot subsets (part) | 26 (20) | 26 (20) |
| trainable params | 20 | 20 |
| circuit depth (full / ansatz, decomposed) | 14 (convention not reproducible; see note) | 39 / 30 (size 66) |

### Equivalence evidence

- 4-bin functional vs Aer `save_expectation_value` of the paper's literal SparsePauliOp: max |diff| = 2.2e-16.
- circuit unitary vs the qiskit-1.0.2 build (QPY dump): max |diff| = 0.0e+00.
- model output vs the authors' `EstimatorQNN.forward` (QML 0.7.2): max |diff| = 9.4e-16.
- Gate-list comparison vs qiskit 1.0.2: 0 qubit-map mismatches out of 78 slots; 38 slots differ only in gate *representation* (`u2(0,pi)` -> `u(pi/2,0,pi)`, `p` vs `u`, parameter-expression formatting), which the unitary check above confirms is exact.
- Training cross-check on 3 few-shot subsets run in the authors' own environment (same circuit, data, init point and optimizer settings): max |diff| R^2=2.2e-04, RMSE=6.5e-04, MAE=2.2e-04.

| subset | authors_R2 | ours_R2 | authors_RMSE | ours_RMSE | authors_MAE | ours_MAE |
|---|---|---|---|---|---|---|
| 0 | 0.9691 | 0.9693 | 0.1827 | 0.1820 | 0.1046 | 0.1044 |
| 1 | 0.9873 | 0.9873 | 0.1172 | 0.1172 | 0.0726 | 0.0726 |
| 2 | 0.9903 | 0.9903 | 0.1022 | 0.1024 | 0.0846 | 0.0847 |

- exact central finite differences (h=1e-5) of the noiseless expectation, in place of ParamShiftEstimatorGradient; both are exact for this circuit
- QRANN.py leaves numpy's global RNG unseeded; init points are drawn with RandomState(12345).rand(20), matching common.py's algorithm_globals seed

## Caveats (quantified)

### 1. QRANN -- CLOSED (authors' model integrated)
- The Fig.1 surrogate was **replaced by the authors' QRANN**: circuit builders copied verbatim from `QRANN.py` / `common.py`, their PCA-preprocessed alloy dataset (`data/pca/*.npy`), their observable `2*Z_2 Z_3`, and their L-BFGS-B few-shot recipe (26 subsets of 20, maxiter=200, ftol=1e-7, MSE objective).
- Evidence: model output vs the authors' `EstimatorQNN.forward` (qiskit 1.0.2 + QML 0.7.2) agrees to 9.4e-16; the 4-bin distribution functional equals `save_expectation_value` of their literal SparsePauliOp to 2.2e-16; unitary vs their qiskit-1.0.2 circuit dump agrees to 0.0e+00.
- Frozen model = few-shot subset 2/26 chosen by `median_r2` (no cherry-picking); the 20 weights are recorded in `results/fusion_poc.json`.
- Residual (numerical only, not structural): gradients are exact central finite differences instead of `ParamShiftEstimatorGradient`, and 3 of the subsets were cross-trained in the authors' own environment (max |dR^2| = 2.2e-04).
- What remains *ours*: the noise model (per-gate depolarizing + analytic 2-bit readout flip, unitary folding for ZNE) and the probe subset sizes (17 calibration / 13 test rows) -- the paper simulates no noise, so absolute noisy RMSE values are our protocol's, while the noiseless floor is the authors' model accuracy.

### 2. VQ-CNNI angular metrics (wrap handling)
- Per-trial predictions are scored with the wrapped angular error `d = ((pred - phi + pi) mod 2pi) - pi` (vaqem_lib.wrapped_err).
- `rmse` = mean over trials of `sqrt(mean_phi d^2)`; `rmse_std` = std over trials (same radian units); `mae` = mean |d|.
- `swpe_db_median` (dB, per-trial median over phi) is reported alongside as the wrap-robust headline metric.
- Earlier builds mixed `swpe_db_std` (dB units) into `rmse_std`, producing spurious ~pi-scale error bars; fixed in `_tag`.

### 3. AE-QIP effective-eps surrogate for per-gate noise
- Transpiled noisy gate counts: 1q g1=7013, 2q g2=18212, 3q(ccx) g3=9886 (G=35111).
- Fitted eps (one exact-dm probe, TV-optimal): **0.241**.
- First-principle estimates: bernoulli `1-(1-p)^G` = 0.2961; coherence-product bound = 0.3217.  Both OVER-estimate: errors on the unmeasured oracle register fold into the h-qubit readout marginal only partially -- hence eps is fitted, not derived from gate counts.
- Held-out consistency (single eps for all s): TV residuals s=0.5: 4.7e-02, s=0.2: 3.7e-02, s=0.95: 7.5e-02.
- Consequence for results: model-based mitigations (linv, eps-surrogate MLE) are evaluated against a *slightly misspecified* channel in the exact-dm config -- exactly the regime where learned distribution-level maps are expected to win; the analytic configs use the kernel as ground truth.

## Reproduction

```bash
cd fusion_experiments
python3 run_fusion_poc.py                 # full baseline (~8 min)
python3 run_fusion_poc.py --quick         # fast smoke pass
python3 make_report.py [--with-dm]        # this report + figures
```

No real-hardware backends were used; all quantum data come from exact simulators (Aer density-matrix / D-VAQEM analytic-exact).
