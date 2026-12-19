"""
task_vqcnni.py -- VQ-CNNI adapter: the D-VAQEM reference arm of the fusion
harness.  Everything is delegated to the original code paths
(``vm.build_case`` / ``vm.train_map`` / ``vm.evaluate`` with the angle
decoder from the checkpoint) so that the fusion runner reproduces published
D-VAQEM numbers *bit-for-bit in method*, while sharing the reporting and
finite-shot protocol with the QRANN / AE-QIP arms.
"""

import os

import numpy as np

import fusion_lib as fl
import vaqem_lib as vl          # noqa: F401  (re-exported for the runner)
import vaqem_methods as vm      # noqa: F401

MODEL_DIR = "/home/yqc/github/D-VAQEM/models"


def load_model(N=4, seed=0):
    path = os.path.join(MODEL_DIR, f"vqcnni_N{N}_s{seed}.npz")
    return vl.load_vqcnni(path)


def phi_grids(n_calib=13, n_test=13, lo=-np.pi + 0.13, hi=np.pi - 0.13):
    """Calibration grid + half-offset test grid (D-VAQEM protocol)."""
    cal = np.linspace(lo, hi, n_calib)
    step = (hi - lo) / (n_calib - 1)
    test = cal[1:] - step / 2.0
    return cal, test[:n_test]


def noise_depol(p=0.01, readout_p=0.02):
    return {"kind": "depolarizing", "p": float(p), "readout_p": float(readout_p)}


def build_case(model, phis, noise=None, folds=(1,), workers=4):
    """vm.build_case in the shared calibration-object shape."""
    d = vm.build_case(int(model["N"]), model["theta"], model["curly"],
                      np.asarray(phis, dtype=float), noise or noise_depol(0, 0),
                      folds=folds, workers=workers)
    return d


def eval_case(data_test, model, mitigator=None, shots=1024, n_trials=8,
              seed=0):
    """vm.evaluate with the frozen angle decoder (model dict)."""
    fold = min(data_test["pm_noisy"])
    return vm.evaluate(data_test["pm_noisy"][fold], data_test["phis"], model,
                       mitigator=mitigator, shots=shots, n_trials=n_trials,
                       seed=seed)


def eval_zne(data_test, model, kind="richardson", degree=1, shots=1024,
             n_trials=8, seed=0):
    """Finite-shot ZNE: sample *all* folded test distributions per trial,
    extrapolate to lambda=0, decode (same protocol as the fusion arms)."""
    rng = np.random.RandomState(seed)
    folds = sorted(data_test["pm_noisy"])
    res, preds = [], []
    for _ in range(max(1, n_trials)):
        Y = {f: vm.sample_dist(data_test["pm_noisy"][f], shots, rng)
             for f in folds}
        Z, _ = vm.zne_extrapolate(Y, kind=kind, degree=degree)
        pred = vl.predict_from_pm(vm._renorm(Z), model["params"])
        d = vl.wrapped_err(pred, data_test["phis"])
        db = vl.swpe_db(pred, data_test["phis"])
        preds.append(pred)
        res.append({"rmse": float(np.sqrt(np.mean(d ** 2))),
                    "mae": float(np.mean(np.abs(d))),
                    "swpe_db_median": float(np.median(db))})
    agg = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
    agg["rmse_std"] = float(np.std([r["rmse"] for r in res]))
    agg["rmse_trials"] = [r["rmse"] for r in res]
    agg["method"] = f"zne_{kind}"
    agg["shots"] = shots
    agg["n_trials"] = int(max(1, n_trials))
    agg["pred"] = np.mean(np.stack(preds), axis=0)
    return agg
