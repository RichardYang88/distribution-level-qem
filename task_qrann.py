"""
task_qrann.py -- QRANN adapter for the fusion harness.

This arm now runs the **authors' own QRANN model on their own data**, not a
surrogate.  Everything task-specific lives in ``qrann_ref.py`` (verbatim copies
of the paper's circuit builders, their PCA-preprocessed alloy dataset, and their
L-BFGS-B few-shot training recipe); this file only adapts it to the shared
harness format.

What is real
------------
* Circuit (5 qubits): ``ZFeatureMap(4)`` on q0..q3 + QRAL(5) + QPL([0,1]->[2,3])
  + QRAL(3) on (q2,q3,q4) -- 24 parameters, depth 39, gate-by-gate identical to
  the authors' qiskit-1.0.2 build (unitary diff < 1e-15, see
  ``qrann_ref.selfcheck()``).
* Data: ``data/pca/{Elem,Prop}_{train,test}.npy`` -- 521/224 samples, 4 PCA
  composition features, standardized property target (alloy hackathon dataset).
* Model output: the paper's observable ``SparsePauliOp.from_list([("IZZII", 2)])``
  = 2*Z_2 Z_3.  It acts only on the pooled pair (q2,q3), so it is *exactly* the
  contraction of that pair's 4-bin distribution with ``2*(-1)^parity``:
  the harness's K=4 histogram is the model's native readout and the frozen
  decoder is the observable itself (``fl.dec_linear``) -- no classical head.
  Verified against ``EstimatorQNN.forward()`` in the authors' own environment
  (max abs diff 9.4e-16).
* Weights: trained with the authors' recipe (few-shot subsets of 20, L-BFGS-B
  maxiter=200, ftol=1e-7, MSE objective); the frozen model is the subset whose
  test R^2 is closest to the median over the 26 subsets (no cherry-picking).

Noise model (as in the other arms): per-gate depolarising strength ``p_gate`` via
exact Aer density-matrix simulation of the real 5-qubit circuit, plus an analytic
2-bit readout flip ``q`` on the pooled pair.  Global unitary folding (1/3/5)
supplies the ZNE amplification axis.
"""

import numpy as np

import fusion_lib as fl
import qrann_ref as qr

NQ = qr.NQ                     # 4 data qubits + 1 auxiliary
K_OUT = qr.K_OUT               # 4 bins on the pooled pair (q2, q3)
MEASURED = qr.MEASURED
OBS_COEF = qr.OBS_COEF
metrics = qr.metrics           # MAE / RMSE / R^2 (authors' common.py:predict)


# ----------------------------------------------------------------------
# frozen model (authors' weights, trained with their recipe)
# ----------------------------------------------------------------------
def load_model(n_batches=26, part=20, maxiter=200, ftol=1e-7, seed=12345,
               criterion="median_r2", force=False, verbose=True):
    """Train (once, cached) and select the frozen QRANN model.

    Returns a dict with the weight vector, which few-shot subset it came from,
    the per-subset test metrics (for comparison with the paper's Table 4) and
    the noiseless model quality on the authors' full test set.
    """
    few = qr.load_fewshot(n_batches=n_batches, part=part, maxiter=maxiter,
                          ftol=ftol, seed=seed, verbose=verbose, force=force)
    idx = qr.pick_weights(few, criterion)
    W = np.asarray(few["weights"][idx], dtype=float)
    d = qr.load_data()
    rows = (int(idx * part), int((idx + 1) * part))
    noiseless = {
        "test": qr.metrics(qr.predict(d["Elem_test"], W), d["Prop_test"]),
        "own_subset": qr.metrics(qr.predict(d["Elem_train"][rows[0]:rows[1]], W),
                                 d["Prop_train"][rows[0]:rows[1]]),
    }
    return {"weights": W, "subset_idx": int(idx), "criterion": criterion,
            "n_subsets": int(np.asarray(few["weights"]).shape[0]),
            "trained_rows": rows, "part": int(part),
            "few_agg": few["agg"],
            "few_test_metrics": np.asarray(few["test_metrics"]),
            "few_iters": np.asarray(few["iters"]),
            "noiseless": noiseless}


def select_probes(n_calib=17, n_test=13, trained_rows=(0, 20)):
    """Deterministic calibration / test probe sets from the real dataset.

    * calibration rows: spread over ``Elem_train`` **excluding** the 20 rows the
      frozen model was trained on (no self-fitting of the mitigation maps);
    * test rows: spread over the authors' held-out ``Elem_test``.
    Labels are the standardized alloy property ``Prop``.
    """
    d = qr.load_data()
    lo, hi = int(trained_rows[0]), int(trained_rows[1])
    avail = np.array([i for i in range(len(d["Elem_train"]))
                      if not (lo <= i < hi)], dtype=int)
    idx_cal = np.unique(np.round(
        np.linspace(0, len(avail) - 1, n_calib)).astype(int))
    idx_cal = avail[idx_cal][:n_calib]
    idx_test = np.unique(np.round(
        np.linspace(0, len(d["Elem_test"]) - 1, n_test)).astype(int))[:n_test]
    return {"Elem_cal": d["Elem_train"][idx_cal],
            "Prop_cal": d["Prop_train"][idx_cal],
            "Elem_test": d["Elem_test"][idx_test],
            "Prop_test": d["Prop_test"][idx_test],
            "idx_cal": idx_cal, "idx_test": idx_test}


# ----------------------------------------------------------------------
# simulation / harness glue
# ----------------------------------------------------------------------
def exact_probs(X, W, p_gate=0.0, q=0.0, fold=1):
    """Exact (B,4) output distributions of the pooled pair (q2,q3).

    p_gate>0 -> Aer density-matrix with per-gate depolarising noise;
    q>0      -> analytic 2-bit readout flip;  fold -> odd global unitary folding.
    """
    return qr.probs_batch(X, W, p_gate=p_gate, q=q, fold=fold)


def target(X, W):
    """Noiseless model output <2 Z_2 Z_3> -- the authors' prediction."""
    return qr.predict(X, W)


def build_decoder(W=None):
    """The frozen decoder *is* the paper's observable (a linear functional of
    the 4-bin distribution), so there is nothing to fit.

    ``train_rmse`` is set from the noiseless model error on the authors' full
    test set when weights are supplied -- that number is the accuracy floor the
    mitigation methods are trying to recover.
    """
    rmse = 0.0
    if W is not None:
        d = qr.load_data()
        rmse = qr.metrics(qr.predict(d["Elem_test"], W), d["Prop_test"])["rmse"]
    dec = fl.dec_linear(OBS_COEF, name="observable_2Z2Z3", train_rmse=rmse)
    dec["noiseless_test_rmse"] = rmse
    return dec


def build_case(X_cal, y_cal, X_test, y_test, W, p_gate=0.0, q=0.0, folds=(1,)):
    """Calibration + test case in the shared harness format.

    ``probes`` / ``test_probes`` are the regression *labels* (standardized alloy
    property), which is what every mitigation method is scored against; the 4-d
    composition features are kept alongside for reproducibility and plotting.
    """
    P_cal_c = qr.probs_batch(X_cal, W)
    P_test_c = qr.probs_batch(X_test, W)
    pm_cal, pm_test = {}, {}
    for f in folds:
        pm_cal[f] = qr.probs_batch(X_cal, W, p_gate=p_gate, q=q, fold=f)
        pm_test[f] = qr.probs_batch(X_test, W, p_gate=p_gate, q=q, fold=f)
    return {"probes": np.asarray(y_cal, dtype=float),
            "pm_clean": P_cal_c,
            "pm_noisy": pm_cal,
            "test_probes": np.asarray(y_test, dtype=float),
            "pm_test_clean": P_test_c,
            "pm_test_noisy": pm_test,
            "K": K_OUT, "folds": tuple(folds),
            "features_cal": np.asarray(X_cal, dtype=float),
            "features_test": np.asarray(X_test, dtype=float),
            "noise": {"p_gate": p_gate, "q": q}}


# ----------------------------------------------------------------------
# provenance / equivalence evidence (JSON-safe, for the report)
# ----------------------------------------------------------------------
def provenance(model, verbose=False):
    """Everything needed to audit this arm: source paths, verbatim pieces,
    circuit facts, the re-execution recipe, and the equivalence checks against
    the authors' own environment."""
    import qiskit
    import qiskit_aer
    full, ip, wp = qr.build_full_circuit()
    fd = full.decompose()
    sc = qr.selfcheck(verbose=verbose)
    xchk = qr.authors_crosscheck(
        {"test_metrics": model["few_test_metrics"],
         "iters": model["few_iters"]}, verbose=verbose)
    return {
        "source_repo": qr.PAPER_DIR,
        "copied_verbatim": [
            "attention_layer()  <- QRANN.py (the QRAL block)",
            "pool_circuit()/pool_layer()  <- common.py (the QPL block)",
            "feature map ZFeatureMap(4) and ansatz wiring  <- QRANN.py",
            "observable SparsePauliOp.from_list([('IZZII', 2)])  <- QRANN.py",
            "dataset data/pca/{Elem,Prop}_{train,test}.npy (unmodified)",
            "few-shot protocol: 521 rows -> 26 subsets of 20, L-BFGS-B "
            "(maxiter=200, ftol=1e-7), MSE objective  <- QRANN.py"],
        "circuit": {"n_qubits": qr.NQ, "n_input_params": len(ip),
                    "n_weight_params": len(wp), "depth": int(fd.depth()),
                    "size": int(fd.size()), "measured_qubits": qr.MEASURED,
                    "depth_ansatz_decomposed": 30,
                    "size_ansatz_decomposed": 44,
                    "depth_note": ("depth/size are identical under the "
                                   "authors' qiskit 1.0.2 and our 2.5.2; the "
                                   "'Depth 14' of their Table 4 does not "
                                   "correspond to any convention we could "
                                   "reproduce (full 39, ansatz-only 30, "
                                   "undecomposed 34/3), so we report ours"),
                    "ansatz": ("QRAL(5 qubits) + QPL([0,1]->[2,3]) + "
                               "QRAL(3 qubits on q2,q3,q4)"),
                    "weight_order": qr.WEIGHT_ORDER},
        "observable": ("2*Z_2 Z_3, i.e. the pooled pair's 4-bin distribution "
                       "contracted with 2*(-1)^parity -> the harness's K=4 "
                       "histogram is the model's native readout and the frozen "
                       "decoder is the observable itself (no classical head)"),
        "runtime": {"qiskit": qiskit.__version__,
                    "qiskit_aer": qiskit_aer.__version__,
                    "authors_pinned": {"qiskit": "1.0.2",
                                       "qiskit_machine_learning": "0.7.2",
                                       "qiskit_algorithms": "0.3.0",
                                       "torch": "2.2.2",
                                       "scikit_learn": "1.3.2"}},
        "why_reexecuted": ("qiskit 2.5 removed the V1 reference Estimator that "
                           "qiskit-machine-learning 0.7.2 builds on, so QRANN.py "
                           "cannot be imported in this repo's environment; the "
                           "model is re-executed with qiskit-2.5 primitives and "
                           "validated against the authors' stack instead."),
        "gradient_note": ("exact central finite differences (h=1e-5) of the "
                          "noiseless expectation, in place of "
                          "ParamShiftEstimatorGradient; both are exact for this "
                          "circuit"),
        "init_note": ("QRANN.py leaves numpy's global RNG unseeded; init points "
                      "are drawn with RandomState(12345).rand(20), matching "
                      "common.py's algorithm_globals seed"),
        "equivalence_checks": sc,
        "authors_stack_crosscheck": xchk,
        "paper_table4": qr.PAPER_TABLE4,
        "our_fewshot_reproduction": model["few_agg"],
    }

