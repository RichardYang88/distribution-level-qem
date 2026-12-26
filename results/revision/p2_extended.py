"""
p2_extended.py -- Path-1 diagnosis: is the E8 hardware channel inside a
RICHER noise family than the two-parameter (p_gate, q_read) depolarizing +
readout family used by the zero-quota scan (p2_diagnostics.py)?

Motivation.  The two-parameter (p_gate, q_read) family leaves a best residual
TV far above the multinomial shot-noise floor (current-run numbers are read
from p2_diagnostics.json, which must be regenerated first whenever the
hardware raw counts change), so the device channel is outside that family.
The hardware also degrades the model orientation while keeping a large TV;
any successful richer model must reproduce BOTH.  This script refits the SAME
8 held-out hardware fold-1 distributions with extended families (coherent
gate over-rotation, T1 amplitude damping, T2 phase damping, asymmetric
readout) and asks whether any reaches the shot-noise floor.  If one does, that
mechanism is the missing physics; if none does, the negative result is robust
even against these richer families.

Families (all reuse the exact QRANN circuit; zero hardware quota):
  * coherent over-rotation: every parametrized rotation angle theta ->
    (1+eps)*theta.  Because the feature map P(2x) and the ansatz rx/ry/rz/cry
    are LINEAR in their parameters, this is exactly
        probs_batch((1+eps_x)*X, (1+eps_w)*W, p_gate, q, fold).
    eps_x scales the feature-map phases, eps_w the ansatz angles.
  * + depolarizing (p_gate) + readout (q): the original two parameters.

Usage:  python3 p2_extended.py [--fit]
Output: results/revision/p2_extended.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import fusion_lib as fl
import hw_bootstrap as hb
import qrann_ref as qr
import task_qrann as tq

OUT = os.path.join(HERE, "p2_extended.json")


def row_tv(P, Q):
    return 0.5 * np.abs(np.asarray(P) - np.asarray(Q)).sum(axis=1)


def shot_floor_mean(pm, S=1024, n=400, seed=777):
    rng = np.random.default_rng(seed)
    vmean = []
    for _ in range(n):
        samp = np.array([rng.multinomial(S, p) / S for p in pm])
        vmean.append(float(row_tv(samp, pm).mean()))
    return float(np.mean(vmean))


def load_hw():
    base = hb.load_base()
    sci = base["science"]
    y, p_exact, hw1 = sci["y"], sci["p_exact"], sci["pm"][1]
    W = tq.load_model(verbose=False)["weights"]
    circ = json.load(open(hb.CIRC))
    feats = {int(c["index"]): c["features"] for c in circ["circuits"]
             if c["purpose"] == "science"}
    X = np.array([feats[i] for i in sci["idx"]])
    return X, W, y, p_exact, hw1, sci


def gen_coherent(X, W, eps_x, eps_w, p_gate, q, fold=1):
    return np.asarray(qr.probs_batch((1.0 + eps_x) * X, (1.0 + eps_w) * W,
                                     p_gate=p_gate, q=q, fold=fold))


def diagnostics(pm1, hw1, p_exact, y):
    obs1 = pm1 @ qr.OBS_COEF
    res = row_tv(pm1, hw1)
    return {
        "resid_tv_mean": float(res.mean()),
        "resid_tv_max": float(res.max()),
        "tv1_vs_exact_max": float(row_tv(pm1, p_exact).max()),
        "r_obs_y": float(np.corrcoef(obs1, y)[0, 1]),
        "sign_agree": float(np.mean(np.sign(obs1) == np.sign(y))),
        "obs_mean_abs": float(np.mean(np.abs(obs1))),
    }


def scan_coherent(X, W, y, p_exact, hw1):
    print("=== coherent over-rotation only (p_gate=0, q=0), statevector ===")
    rows = []
    for eps in np.round(np.arange(-0.40, 0.401, 0.05), 3):
        pm1 = gen_coherent(X, W, eps, eps, 0.0, 0.0)
        d = diagnostics(pm1, hw1, p_exact, y)
        d["eps"] = float(eps)
        rows.append(d)
        print(f"eps={eps:+.2f}  resid_mean={d['resid_tv_mean']:.3f} "
              f"resid_max={d['resid_tv_max']:.3f}  r={d['r_obs_y']:.3f} "
              f"sign={d['sign_agree']:.2f}  |obs|={d['obs_mean_abs']:.3f}")
    return rows


def fit_family(X, W, y, p_exact, hw1, free, x0_list, bounds):
    """Minimize mean residual TV over the free parameters (multi-start)."""
    from scipy.optimize import minimize

    def unpack(v):
        d = {"eps_x": 0.0, "eps_w": 0.0, "p_gate": 0.0, "q": 0.0}
        for k, val in zip(free, v):
            d[k] = float(val)
        return d

    def obj(v):
        d = unpack(v)
        pm1 = gen_coherent(X, W, d["eps_x"], d["eps_w"],
                           d["p_gate"], d["q"])
        return float(row_tv(pm1, hw1).mean())

    best = None
    for x0 in x0_list:
        r = minimize(obj, np.asarray(x0, float), method="L-BFGS-B",
                     bounds=bounds, options={"maxiter": 200, "ftol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    d = unpack(best.x)
    pm1 = gen_coherent(X, W, d["eps_x"], d["eps_w"], d["p_gate"], d["q"])
    diag = diagnostics(pm1, hw1, p_exact, y)
    diag.update(d)
    diag["fit_success"] = bool(best.success)
    diag["shot_floor_mean"] = shot_floor_mean(pm1)
    return diag, pm1


_RICH_CACHE = {}
ONEQ = ["u1", "u2", "u3", "rx", "ry", "rz", "p", "h", "s", "sdg", "t", "tdg",
        "sx", "x", "y", "z", "r"]
TWOQ = ["cx", "cz", "swap", "cu", "cp", "crx", "cry", "crz"]


def _rich_backend(p_dep, gamma, lam):
    """Aer density-matrix backend: depolarizing + amplitude damping (T1) +
    phase damping (T2) on every gate -- the dominant superconducting errors
    that the symmetric depolarizing family omits (non-unital relaxation)."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import (NoiseModel, depolarizing_error,
                                  amplitude_damping_error, phase_damping_error)
    nm = NoiseModel()
    e1 = depolarizing_error(p_dep, 1)
    if gamma > 0:
        e1 = e1.compose(amplitude_damping_error(gamma))
    if lam > 0:
        e1 = e1.compose(phase_damping_error(lam))
    nm.add_all_qubit_quantum_error(e1, ONEQ)
    nm.add_all_qubit_quantum_error(depolarizing_error(p_dep, 2), TWOQ)
    return AerSimulator(method="density_matrix", noise_model=nm)


def rich_probs(X, W, eps_x=0.0, eps_w=0.0, p_dep=0.0, gamma=0.0, lam=0.0,
               q0=0.0, q1=0.0, fold=1):
    """(B,4) pooled-pair distributions under the rich noise family with
    coherent over-rotation (eps) and ASYMMETRIC readout (q0 on q2, q1 on q3)."""
    from qiskit import transpile
    key = (round(p_dep, 6), round(gamma, 6), round(lam, 6), int(fold))
    if key not in _RICH_CACHE:
        full, ip, wp = qr.build_full_circuit()
        be = _rich_backend(p_dep, gamma, lam)
        body = full
        if int(fold) > 1:
            for _ in range((int(fold) - 1) // 2):
                body = body.compose(body.inverse()).compose(body)
        body = body.copy()
        body.save_probabilities(qr.MEASURED)
        _RICH_CACHE[key] = (transpile(body, be, optimization_level=1), be,
                            list(ip), list(wp))
    tpl, be, ip, wp = _RICH_CACHE[key]
    Xs = (1.0 + eps_x) * np.atleast_2d(np.asarray(X, float))
    Ws = (1.0 + eps_w) * np.asarray(W, float)
    qcs = []
    for row in Xs:
        d = {p: float(v) for p, v in zip(ip, row)}
        d.update({p: float(v) for p, v in zip(wp, Ws)})
        qcs.append(tpl.assign_parameters(d))
    res = be.run(qcs).result()
    m0 = np.array([[1 - q0, q0], [q0, 1 - q0]])
    m1 = np.array([[1 - q1, q1], [q1, 1 - q1]])
    M = np.kron(m0, m1).T
    out = np.empty((len(Xs), qr.K_OUT))
    for i in range(len(Xs)):
        payload = res.data(i)["probabilities"]
        vec = (np.array([float(payload.get("0x%x" % b, 0.0))
                         for b in range(qr.K_OUT)])
               if isinstance(payload, dict) else np.asarray(payload, float))
        out[i] = vec @ M
    return out


def scan_rich(X, W, y, p_exact, hw1):
    print("=== amplitude damping (T1) scan, p_dep=0.02, q=0.02 ===")
    rows = []
    for gamma in np.round(np.arange(0.0, 0.301, 0.05), 3):
        pm1 = rich_probs(X, W, p_dep=0.02, gamma=gamma, q0=0.02, q1=0.02)
        d = diagnostics(pm1, hw1, p_exact, y)
        d["gamma"] = float(gamma)
        rows.append(d)
        print(f"gamma={gamma:.2f}  resid_mean={d['resid_tv_mean']:.3f} "
              f"r={d['r_obs_y']:.3f}  sign={d['sign_agree']:.2f} "
              f"TVexact={d['tv1_vs_exact_max']:.3f}")
    return rows


def fit_rich(X, W, y, p_exact, hw1, free, x0_list, bounds):
    from scipy.optimize import minimize
    keys = ["eps_x", "eps_w", "p_dep", "gamma", "lam", "q0", "q1"]

    def unpack(v):
        d = {k: 0.0 for k in keys}
        for k, val in zip(free, v):
            d[k] = float(val)
        return d

    def obj(v):
        d = unpack(v)
        pm1 = rich_probs(X, W, **d)
        return float(row_tv(pm1, hw1).mean())

    best = None
    for x0 in x0_list:
        r = minimize(obj, np.asarray(x0, float), method="L-BFGS-B",
                     bounds=bounds, options={"maxiter": 120, "ftol": 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    d = unpack(best.x)
    pm1 = rich_probs(X, W, **d)
    diag = diagnostics(pm1, hw1, p_exact, y)
    diag.update(d)
    diag["fit_success"] = bool(best.success)
    diag["shot_floor_mean"] = shot_floor_mean(pm1)
    return diag, pm1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--rich", action="store_true")
    args = ap.parse_args()
    X, W, y, p_exact, hw1, sci = load_hw()
    hw_obs = hw1 @ qr.OBS_COEF
    hw_ref = {"r_obs_y": float(np.corrcoef(hw_obs, y)[0, 1]),
              "sign_agree": float(np.mean(np.sign(hw_obs) == np.sign(y))),
              "tv1_vs_exact_max": float(row_tv(hw1, p_exact).max()),
              "tv1_vs_exact_mean": float(row_tv(hw1, p_exact).mean()),
              "obs_mean_abs": float(np.mean(np.abs(hw_obs)))}
    print("hardware reference:", {k: round(v, 3) for k, v in hw_ref.items()})
    p2_path = os.path.join(HERE, "p2_diagnostics.json")
    if not os.path.exists(p2_path):
        raise FileNotFoundError(
            f"{p2_path} missing -- run p2_diagnostics.py first so the "
            "baseline/floor reference matches the current hardware run")
    p2_best = json.load(open(p2_path))["best_fit_by_resid"]
    rmeta = json.load(open(hb.RAW)).get("meta", {})
    out = {"meta": {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                 time.gmtime()),
                    "script": "p2_extended.py",
                    "args": {"fit": bool(args.fit), "rich": bool(args.rich)},
                    "raw": os.path.relpath(hb.RAW, HERE),
                    "backend": rmeta.get("backend"),
                    "submitted_utc": rmeta.get("submitted_utc")},
           "hardware_reference": hw_ref,
           "baseline_p2_best_resid_mean": float(p2_best["resid_tv_mean"]),
           "baseline_p2_best_resid_max": float(p2_best["resid_tv_max"]),
           "shot_floor_mean_tv": float(p2_best["shot_floor_mean_tv"])}

    scan = scan_coherent(X, W, y, p_exact, hw1)
    out["coherent_scan"] = scan
    best_scan = min(scan, key=lambda r: r["resid_tv_mean"])
    print(f"\nbest coherent-only scan: eps={best_scan['eps']:+.2f} "
          f"resid_mean={best_scan['resid_tv_mean']:.3f}")

    if args.fit:
        print("\n=== fit (eps_x, eps_w) coherent only ===")
        d_c, _ = fit_family(
            X, W, y, p_exact, hw1, free=["eps_x", "eps_w"],
            x0_list=[[0.1, 0.1], [-0.1, -0.1], [0.2, -0.1], [0.0, 0.0]],
            bounds=[(-0.6, 0.6), (-0.6, 0.6)])
        print("coherent fit:", {k: round(v, 4) if isinstance(v, float) else v
                                for k, v in d_c.items()})
        out["coherent_fit"] = d_c

        print("\n=== fit (eps_x, eps_w, p_gate, q) coherent+depol+readout ===")
        d_f, _ = fit_family(
            X, W, y, p_exact, hw1,
            free=["eps_x", "eps_w", "p_gate", "q"],
            x0_list=[[0.1, 0.1, 0.05, 0.02], [-0.1, -0.1, 0.08, 0.02],
                     [0.0, 0.0, 0.08, 0.02], [0.2, 0.2, 0.03, 0.05]],
            bounds=[(-0.6, 0.6), (-0.6, 0.6), (0.0, 0.25), (0.0, 0.15)])
        print("full fit:", {k: round(v, 4) if isinstance(v, float) else v
                            for k, v in d_f.items()})
        out["coherent_depol_readout_fit"] = d_f

    if args.rich:
        out["rich_scan"] = scan_rich(X, W, y, p_exact, hw1)
        print("\n=== fit rich (p_dep, gamma, lam, q0, q1) ===")
        d_r, _ = fit_rich(
            X, W, y, p_exact, hw1,
            free=["p_dep", "gamma", "lam", "q0", "q1"],
            x0_list=[[0.02, 0.0, 0.0, 0.05, 0.05],
                     [0.02, 0.10, 0.05, 0.02, 0.02],
                     [0.05, 0.20, 0.10, 0.05, 0.05]],
            bounds=[(0.0, 0.25), (0.0, 0.4), (0.0, 0.4),
                    (0.0, 0.08), (0.0, 0.08)])
        print("rich fit:", {k: round(v, 4) if isinstance(v, float) else v
                            for k, v in d_r.items()})
        out["rich_fit"] = d_r
        print("\n=== fit rich + coherent (eps_x, eps_w, p_dep, gamma, lam, q0, q1) ===")
        d_rc, _ = fit_rich(
            X, W, y, p_exact, hw1,
            free=["eps_x", "eps_w", "p_dep", "gamma", "lam", "q0", "q1"],
            x0_list=[[-0.2723, 0.3668, 0.0, 0.0, 0.0, 0.0, 0.0],
                     [0.0, 0.0, 0.02, 0.0, 0.0, 0.05, 0.05],
                     [-0.1, 0.2, 0.02, 0.10, 0.05, 0.02, 0.02]],
            bounds=[(-0.6, 0.6), (-0.6, 0.6), (0.0, 0.25), (0.0, 0.4),
                    (0.0, 0.4), (0.0, 0.08), (0.0, 0.08)])
        print("rich+coherent fit:", {k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in d_rc.items()})
        out["rich_coherent_fit"] = d_rc

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()