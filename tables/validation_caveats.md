# Validation & caveats (quantitative backing)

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

