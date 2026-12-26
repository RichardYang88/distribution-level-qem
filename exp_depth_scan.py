"""
exp_depth_scan.py -- Single-factor QRANN 5-qubit depth scan.

Strictly holds TABLE V conditions constant:
  - 5-qubit QRANN circuit family (same observable: 2*Z_2 Z_3 on q2,q3)
  - Same 8 calib / 8 science row split, S=1024, folds {1,3}
  - Same device-matched noise: per-gate depolarizing p=0.002, readout flip q=0.02
  - Same frozen-model subset (index 1, median_r2) for the full circuit
  - Same full mitigation stack (linv_calib, ZNE, D-VAQEM, retrain_decoder)

Only depth varies, via architectural simplification of the QRANN ansatz:
  A. QRANN-shallow  -- FM + attention_layer(5) + direct measure (depth ~15, 9 param)
  B. QRANN-medium   -- FM + attention_layer(5) + pool_layer (depth ~25, 12 param)
  C. QRANN-full     -- FM + attention(5) + pool + attention(3) (depth 38, 20 param)

Each non-full variant is retrained to convergence on the SAME 8 calib rows with
identical L-BFGS-B recipe.  The noiseless floor is refitted per variant (model
capacity changes).  Results report both gain (mitigated / unmitigated) AND
recovery ratio (mitigated / noiseless_floor).

Usage:
    cd fusion_experiments
    python3 exp_depth_scan.py

Output: results/exp_depth_scan.json
"""

import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fusion_lib as fl
import qrann_ref as qr
import run_fusion_poc as rp
import task_qrann as tq

OUT = os.path.join(HERE, "results", "exp_depth_scan.json")

N_CALIB = 8
N_SCI   = 8
FOLDS   = (1, 3)
N_SHOTS = 1024
SEED    = 42
P_GATE  = 0.002
Q_READ  = 0.02
MAP_ITERS = 400


def _feature_map_circuit():
    """ZFeatureMap(4) on q0..q3."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import ZFeatureMap
    fm = ZFeatureMap(4)
    qc = QuantumCircuit(5, 2)
    qc.compose(fm, range(4), inplace=True)
    return qc, list(fm.parameters)


def build_qrann_shallow():
    """Variant A: FM + attention_layer(5); depth ~15, 9 param."""
    from qiskit import QuantumCircuit
    fm_qc, ip = _feature_map_circuit()
    attn = qr.attention_layer(5, "a1")
    qc = QuantumCircuit(5, 2)
    qc.compose(fm_qc, range(5), inplace=True)
    qc.compose(attn, range(5), inplace=True)
    return qc, ip, list(attn.parameters)


def build_qrann_medium():
    """Variant B: FM + attention(5) + pool([0,1],[2,3]); depth ~25, 12 param."""
    from qiskit import QuantumCircuit
    fm_qc, ip = _feature_map_circuit()
    attn = qr.attention_layer(5, "a1")
    pool = qr.pool_layer([0, 1], [2, 3], "p1")
    qc = QuantumCircuit(5, 2)
    qc.compose(fm_qc, range(5), inplace=True)
    qc.compose(attn, range(5), inplace=True)
    qc.compose(pool, range(4), inplace=True)
    return qc, ip, list(attn.parameters) + list(pool.parameters)


def build_qrann_full():
    """Variant C: original full circuit (depth 38, 20 params)."""
    full, ip, wp = qr.build_full_circuit()
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(5, 2)
    qc.compose(full, range(5), inplace=True)
    return qc, ip, wp


BUILDERS = {
    "QRANN-shallow": build_qrann_shallow,
    "QRANN-medium":  build_qrann_medium,
    "QRANN-full":    build_qrann_full,
}


def train_qrann_variant(builder, calib_X, calib_y, maxiter=200, ftol=1e-7):
    import warnings; warnings.filterwarnings("ignore")
    from scipy.optimize import minimize
    qc, ip_list, wp_list = builder()
    n_wp = len(wp_list)
    def loss(w):
        w = np.asarray(w, float); sq_err = 0.0
        for i in range(len(calib_y)):
            d = {p: float(v) for p, v in zip(ip_list, calib_X[i])}
            d.update({p: float(v) for p, v in zip(wp_list, w)})
            body = qc.assign_parameters(d)
            from qiskit_aer import AerSimulator; be = AerSimulator(method="statevector")
            from qiskit import transpile
            t_body = transpile(body, be, optimization_level=1)
            t_body.save_probabilities(qr.MEASURED)
            job = be.run(t_body)
            p = np.asarray(job.result().data()["probabilities"])
            pred = float(p @ qr.OBS_COEF)
            sq_err += (pred - float(calib_y[i])) ** 2
        return np.sqrt(sq_err / len(calib_y))
    w0 = np.random.RandomState(SEED).uniform(-0.01, 0.01, n_wp)
    res = minimize(loss, w0, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": ftol})
    return {"weights": res.x, "train_rmse": float(res.fun), "success": bool(res.success),
            "nit": int(res.nit), "nfev": int(res.nfev), "n_params": n_wp,
            "param_names": [str(p) for p in wp_list]}


def _build_noise_model():
    from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(P_GATE, 1),
        ["u1","u2","u3","rx","ry","rz","p","h","s","sdg",
         "t","tdg","sx","x","y","z","r"])
    nm.add_all_qubit_quantum_error(depolarizing_error(P_GATE, 2),
        ["cx","cz","swap","cu","cp","crx","cry","crz"])
    ro_err = ReadoutError([[1-Q_READ, Q_READ], [Q_READ, 1-Q_READ]])
    nm.add_readout_error(ro_err, [2])
    nm.add_readout_error(ro_err, [3])
    return nm


def _noisy_distributions(builder, W, X_rows, y_rows, rows_idx, folds, noise_model, be_sv):
    qc, ip_list, wp_list = builder()
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    pm_folds = {}
    p_exact_folds = {}
    be_noisy = AerSimulator(method="density_matrix", noise_model=noise_model)
    for fold in folds:
        dists, ex_dists = [], []
        for i in range(len(X_rows)):
            d = {p: float(v) for p, v in zip(ip_list, X_rows[i])}
            d.update({p: float(v) for p, v in zip(wp_list, W)})
            body = qc.assign_parameters(d)
            if fold > 1:
                for _ in range((fold - 1) // 2):
                    body = body.compose(body.inverse()).compose(body)
            body = body.copy()
            t_sv = transpile(body, be_sv, optimization_level=1)
            t_sv.save_probabilities(qr.MEASURED)
            p_exact = np.asarray(be_sv.run(t_sv).result().data()["probabilities"])
            body_m = body.copy()
            body_m.measure(qr.MEASURED[0], 0)
            body_m.measure(qr.MEASURED[1], 1)
            t_noisy = transpile(body_m, be_noisy, optimization_level=1)
            # Deterministic per-(fold,row) shot sampling for reproducibility.
            counts = be_noisy.run(t_noisy, shots=N_SHOTS,
                                  seed_simulator=SEED + 1000*int(fold) + i
                                  ).result().get_counts()
            v = np.zeros(qr.K_OUT)
            for k_bits, n in counts.items():
                ks = str(k_bits).replace(" ", "")
                b2 = int(ks[-2]) if len(ks) >= 2 else 0
                b3 = int(ks[-1]) if len(ks) >= 1 else 0
                v[b2 + 2*b3] = float(n)
            v /= v.sum()
            dists.append(v)
            ex_dists.append(p_exact)
        pm_folds[fold] = np.array(dists)
        p_exact_folds[fold] = np.array(ex_dists)
    tv_exact = []
    for fold in folds:
        tv_exact.append(float(np.mean([np.sum(np.abs(pm_folds[fold][j] - p_exact_folds[fold][j]))/2
                                       for j in range(len(pm_folds[fold]))])))
    return {"folds": list(folds), "pm": pm_folds, "y": np.asarray(y_rows, float),
            "X": np.asarray(X_rows, float), "p_exact": p_exact_folds.get(min(folds)), "rows": list(rows_idx)}, tv_exact


def main():
    fl.stamp("EXP DEPTH SCAN: QRANN 5-qubit, single-factor depth")
    fl.stamp(f"Noise: p={P_GATE}, q={Q_READ}, S={N_SHOTS}, folds={FOLDS}")

    # 1. Probes (identical to TABLE V)
    model = tq.load_model(criterion="median_r2")
    W_full = model["weights"]
    pr = tq.select_probes(N_CALIB, N_SCI, model["trained_rows"])
    calib_X, calib_y = pr["Elem_cal"], pr["Prop_cal"]
    sci_X,   sci_y   = pr["Elem_test"], pr["Prop_test"]
    sci_rows = pr["idx_test"]
    fl.stamp(f"probes: {len(calib_y)} calib + {len(sci_y)} science")

    # 2. Noise model
    import warnings as _w; _w.filterwarnings("ignore")
    from qiskit_aer import AerSimulator
    be_sv = AerSimulator(method="statevector")
    noise_model = _build_noise_model()

    results = {}
    for name, builder in BUILDERS.items():
        fl.stamp(f"--- {name} ---")

        # --- Get weights
        if name == "QRANN-full":
            tr = {"weights": np.asarray(W_full, float),
                  "train_rmse": float(model["noiseless"]["own_subset"]["rmse"]),
                  "success": True, "nit": 0, "nfev": 0,
                  "n_params": len(W_full), "param_names": qr.WEIGHT_ORDER,
                  "note": "frozen authors' weights (subset 1, median_r2)"}
        else:
            fl.stamp(f"  training L-BFGS-B on {N_CALIB} calib rows...")
            t0 = time.time()
            tr = train_qrann_variant(builder, calib_X, calib_y)
            fl.stamp(f"  done in {time.time()-t0:.0f}s, train_rmse={tr['train_rmse']:.6f}")

        # --- Depth estimate
        qc, ip_list, wp_list = builder()
        from qiskit import transpile
        s_body = qc.assign_parameters({p: 0.0 for p in ip_list} | {p: 0.0 for p in wp_list})
        t_sample = transpile(s_body, be_sv, optimization_level=1)
        depth = int(t_sample.depth())
        size  = int(t_sample.size())
        fl.stamp(f"  depth={depth}, size={size}, n_params={tr['n_params']}")

        # --- Noiseless floor
        preds = []
        for i in range(len(sci_y)):
            d = {p: float(v) for p, v in zip(ip_list, sci_X[i])}
            d.update({p: float(v) for p, v in zip(wp_list, tr["weights"])})
            body = qc.assign_parameters(d)
            t_body = transpile(body, be_sv, optimization_level=1)
            t_body.save_probabilities(qr.MEASURED)
            p = np.asarray(be_sv.run(t_body).result().data()["probabilities"])
            preds.append(float(p @ qr.OBS_COEF))
        preds = np.array(preds)
        noiseless = {"rmse": float(np.sqrt(np.mean((preds - sci_y)**2))),
                     "mae":  float(np.mean(np.abs(preds - sci_y))),
                     "max_ae": float(np.max(np.abs(preds - sci_y)))}
        fl.stamp(f"  noiseless floor: RMSE={noiseless['rmse']:.6f}")

        # --- Noisy distributions
        W = tr["weights"]
        cal_pkg, _ = _noisy_distributions(builder, W,
            calib_X, calib_y, pr["idx_cal"], FOLDS, noise_model, be_sv)
        sci_pkg, tv_vals = _noisy_distributions(builder, W,
            sci_X, sci_y, sci_rows, FOLDS, noise_model, be_sv)
        fl.stamp(f"  TV(hw,exact) fold1={tv_vals[0]:.4f}, fold3={tv_vals[1]:.4f}")

        # --- Mitigation stack
        P_test, truth = sci_pkg["pm"][1], sci_pkg["y"]
        dec = fl.dec_linear(qr.OBS_COEF, name="observable_2Z2Z3")
        mit = {"none": fl.eval_task(P_test, truth, dec, None, shots=None, n_trials=1, seed=SEED)}
        mit["linv_calib"] = fl.eval_task(P_test, truth, dec,
            fl.mitigator_linv_calib(cal_pkg["pm"][1], cal_pkg["p_exact"]),
            shots=None, n_trials=1, seed=SEED)
        if len(FOLDS) > 1:
            mit["zne_richardson"] = rp.eval_zne_generic(sci_pkg["pm"], truth, dec,
                kind="richardson", shots=None, n_trials=1, seed=SEED)
            mit["zne_poly1"] = rp.eval_zne_generic(sci_pkg["pm"], truth, dec,
                kind="poly", degree=1, shots=None, n_trials=1, seed=SEED)
        dpkg = {"probes": cal_pkg["y"], "pm_clean": cal_pkg["p_exact"],
                "pm_noisy": cal_pkg["pm"], "test_probes": sci_pkg["y"],
                "pm_test_clean": sci_pkg["p_exact"], "pm_test_noisy": sci_pkg["pm"],
                "K": qr.K_OUT, "folds": tuple(sci_pkg["folds"])}
        rp.add_dvaqem_maps(mit, dpkg, cal_pkg["y"], P_test, truth, dec,
                           None, 1, SEED, iters=MAP_ITERS)
        rp.add_retrain(mit, dpkg, cal_pkg["y"], P_test, truth, dec, None, 1, SEED)

        # --- Summary
        best = min((m for m in mit if m != "none"), key=lambda m: mit[m]["rmse"])
        rmse_none  = float(mit["none"]["rmse"])
        rmse_best  = float(mit[best]["rmse"])
        rmse_floor = float(noiseless["rmse"])
        gain       = rmse_none / max(rmse_best, 1e-12)
        recovery   = rmse_best / max(rmse_floor, 1e-12)

        mit_flat = {}
        for method, r in mit.items():
            mit_flat[method] = {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                               for k, v in r.items() if k != "pred"}

        results[name] = {
            "arch": name, "depth": depth, "size": size,
            "n_params": tr["n_params"], "train_rmse": float(tr["train_rmse"]),
            "noiseless_floor": noiseless,
            "tv_noisy_vs_exact_fold1": tv_vals[0],
            "tv_noisy_vs_exact_fold3": tv_vals[1],
            "rmse_none": rmse_none, "rmse_best_mitigated": rmse_best,
            "best_mit_method": best, "gain": round(gain, 4),
            "recovery_ratio": round(recovery, 4), "mitigation": mit_flat,
            "config": {"n_qubits": 5, "folds": list(FOLDS), "shots": N_SHOTS,
                       "p_gate": P_GATE, "q_read": Q_READ,
                       "n_calib": N_CALIB, "n_science": N_SCI,
                       "task": "QRANN alloy property",
                       "observable": "2*Z_2 Z_3 (4-bin parity functional)"},
        }
        fl.stamp(f"  => RMSE none={rmse_none:.4f}, best_mit={rmse_best:.4f} ({best}), gain={gain:.2f}x, recovery={recovery:.2f}x floor")

    # 6. Write output
    out = {
        "meta": {
            "experiment": "QRANN 5-qubit single-factor depth scan",
            "hypothesis": ("If mitigation gain improves at shallower depths on the identical 5-qubit QRANN circuit family with identical noise model, then depth/error accumulation is a binding constraint independent of qubit count"),
            "control": "TABLE V -- 5-qubit QRANN RMSE gain, S=1024, folds {1,3}, device-matched noise",
            "variable": "circuit depth only (architectural simplification)",
            "caveat": ("Shallower variants retrained on same 8 calib rows; noiseless floor shifts; recovery ratio reported alongside gain"),
            "noise_model": f"per-gate depolarizing p={P_GATE} + readout flip q={Q_READ} (device-matched)",
            "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "results": results,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, default=fl._jsonable)
    fl.stamp(f"wrote {OUT}")

    # 7. Print summary
    print()
    print("=" * 80)
    print("DEPTH SCAN SUMMARY -- 5-qubit QRANN, device-matched noise")
    print(f"{'Variant':<20} {'Depth':>6} {'#Prm':>5} {'Floor':>8} {'RMSE_none':>10} {'RMSE_best':>10} {'Gain':>6} {'Recovery':>8}")
    print("-" * 80)
    for name in ["QRANN-shallow", "QRANN-medium", "QRANN-full"]:
        r = results[name]
        print(f"{name:<20} {r['depth']:>6} {r['n_params']:>5} {r['noiseless_floor']['rmse']:>8.4f} {r['rmse_none']:>10.4f} {r['rmse_best_mitigated']:>10.4f} {r['gain']:>6.2f} {r['recovery_ratio']:>8.2f}")
    print("=" * 80)
    print("Gain = RMSE_none / RMSE_best_mitigated  (>1 = mitigation helps)")
    print("Recovery = RMSE_best_mitigated / RMSE_noiseless  (1.0 = perfect)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
