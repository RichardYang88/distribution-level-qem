"""
hw_bootstrap.py -- P0 revision statistics on the E8 hardware raw counts.

Multinomial (nonparametric) bootstrap of every hardware circuit's counts at
the observed shot budget (S=1024).  For each bootstrap replicate the FULL
mitigation stack is refit on the resampled calibration rows (readout
inversion, five D-VAQEM maps at 400 iterations, decoder retraining) and
rescored on the resampled held-out science rows, exactly as in
hw_analyze.py.  This propagates shot noise AND calibration-fit variability
into per-method RMSE confidence intervals.  It does NOT capture device
drift between submissions (single realization; see P1 protocol).

Also bootstraps the structural diagnostics: TV(hw, exact) per fold,
orientation correlation r(obs, y), sign agreement, between-row pairwise TV,
fold-1 -> fold-3 contraction ratio, mean bin offsets, calib-vs-science
chunk TV.

Usage:
    python3 hw_bootstrap.py [--B 1000] [--workers 12] [--seed 10000]
Output:
    results/revision/hw_bootstrap.json
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import fusion_lib as fl
import hw_analyze as ha
import qrann_ref as qr
import run_fusion_poc as rp

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "hw_qrann_raw.json")
CIRC = os.path.join(HERE, "results", "hw_qrann_circuits.json")
OUT = os.path.join(HERE, "results", "revision", "hw_bootstrap.json")

_G = {}


def load_base():
    raw = json.load(open(RAW))
    circ = json.load(open(CIRC))
    ents = circ["circuits"]
    decode, _ = ha.derive_keymap(raw, circ, verbose=False)
    acc, meta, shots = {}, {}, {}
    for r in raw["results"]:
        if r["purpose"] == "keymap":
            continue
        c = ents[r["i"]]
        key = (r["purpose"], int(r["fold"]), int(c["index"]))
        acc[key] = ha.counts_to_dist(r["counts"], decode)
        shots[key] = int(sum(r["counts"].values()))
        meta.setdefault(r["purpose"], {})[int(c["index"])] = c
    base = {}
    for purpose in ("calib", "science"):
        idx = sorted(meta[purpose])
        folds = sorted({f for p, f, _ in acc if p == purpose})
        base[purpose] = {
            "idx": idx, "folds": folds,
            "pm": {f: np.array([acc[(purpose, f, i)] for i in idx])
                   for f in folds},
            "shots": {f: np.array([shots[(purpose, f, i)] for i in idx])
                      for f in folds},
            "y": np.array([meta[purpose][i]["y"] for i in idx]),
            "p_exact": np.array([meta[purpose][i]["p_exact"] for i in idx]),
        }
    return base


def _init():
    _G["base"] = load_base()
    _G["dec"] = fl.dec_linear(qr.OBS_COEF, name="observable_2Z2Z3")


def _resample(pm, shots_row, rng):
    out = np.empty_like(pm)
    for i in range(pm.shape[0]):
        out[i] = rng.multinomial(int(shots_row[i]), pm[i]) / shots_row[i]
    return out


def _pairwise_tv(P):
    n = len(P)
    vals = [0.5 * np.abs(P[i] - P[j]).sum()
            for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(vals))


def one_rep(b_seed):
    """b_seed=None -> point estimate on the observed counts."""
    base, dec = _G["base"], _G["dec"]
    sci, cal = base["science"], base["calib"]
    if b_seed is None:
        pm_s, pm_c = sci["pm"], cal["pm"]
    else:
        rng = np.random.default_rng(b_seed)
        pm_s = {f: _resample(sci["pm"][f], sci["shots"][f], rng)
                for f in sci["folds"]}
        pm_c = {f: _resample(cal["pm"][f], cal["shots"][f], rng)
                for f in cal["folds"]}
    truth = sci["y"]
    P_test = pm_s[1]
    data = {"probes": cal["y"], "pm_clean": cal["p_exact"],
            "pm_noisy": pm_c, "test_probes": truth,
            "pm_test_clean": sci["p_exact"], "pm_test_noisy": pm_s,
            "K": qr.K_OUT, "folds": tuple(sci["folds"])}
    res = {"none": fl.eval_task(P_test, truth, dec, None, shots=None,
                                n_trials=1, seed=0)}
    res["linv_calib"] = fl.eval_task(
        P_test, truth, dec,
        fl.mitigator_linv_calib(pm_c[1], cal["p_exact"]),
        shots=None, n_trials=1, seed=0)
    res["zne_richardson"] = rp.eval_zne_generic(
        pm_s, truth, dec, kind="richardson", shots=None, n_trials=1, seed=0)
    res["zne_poly1"] = rp.eval_zne_generic(
        pm_s, truth, dec, kind="poly", degree=1, shots=None,
        n_trials=1, seed=0)
    rp.add_dvaqem_maps(res, data, data["probes"], P_test, truth, dec,
                       None, 1, 0, iters=400)
    rp.add_retrain(res, data, data["probes"], P_test, truth, dec, None, 1, 0)
    out = {k: float(v["rmse"]) for k, v in res.items()}
    obs1 = P_test @ qr.OBS_COEF
    obs3 = pm_s[3] @ qr.OBS_COEF
    out["tv1"] = fl.total_variation(P_test, sci["p_exact"])
    out["tv3"] = fl.total_variation(pm_s[3], sci["p_exact"])
    out["r_obs_y"] = float(np.corrcoef(obs1, truth)[0, 1])
    out["sign_agree"] = float(np.mean(np.sign(obs1) == np.sign(truth)))
    out["between_row_tv"] = _pairwise_tv(P_test)
    out["fold_ratio"] = float(np.mean(np.abs(obs3)) / np.mean(np.abs(obs1)))
    off = P_test.mean(axis=0) - sci["p_exact"].mean(axis=0)
    for k in range(4):
        out[f"bin_offset_{k}"] = float(off[k])
    out["tv_calib_chunk"] = float(np.mean(
        0.5 * np.abs(pm_c[1] - cal["p_exact"]).sum(axis=1)))
    out["tv_science_chunk"] = float(np.mean(
        0.5 * np.abs(P_test - sci["p_exact"]).sum(axis=1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=10000)
    args = ap.parse_args()
    _init()
    t0 = time.time()
    point = one_rep(None)
    fl.stamp(f"point estimate done in {time.time() - t0:.1f}s")
    with Pool(args.workers, initializer=_init) as pool:
        reps = pool.map(one_rep, [args.seed + b for b in range(args.B)],
                        chunksize=4)
    keys = list(point.keys())
    arr = {k: np.array([r[k] for r in reps]) for k in keys}
    summary = {}
    for k in keys:
        lo, hi = np.percentile(arr[k], [2.5, 97.5])
        summary[k] = {"point": point[k], "boot_mean": float(arr[k].mean()),
                      "ci95": [float(lo), float(hi)],
                      "boot_std": float(arr[k].std())}
    diag_keys = {"tv1", "tv3", "r_obs_y", "sign_agree", "between_row_tv",
                 "fold_ratio", "tv_calib_chunk", "tv_science_chunk", "none"}
    methods = [k for k in keys
               if k not in diag_keys and not k.startswith("bin_offset_")]
    gains = {}
    for m in methods:
        g = arr["none"] / arr[m]
        lo, hi = np.percentile(g, [2.5, 97.5])
        gains[m] = {"point": point["none"] / point[m],
                    "ci95": [float(lo), float(hi)],
                    "p_boot_ge1": float(np.mean(g >= 1.0))}
    out = {"meta": {"B": args.B, "seed0": args.seed,
                    "workers": args.workers,
                    "seconds": time.time() - t0,
                    "note": "multinomial bootstrap of raw counts; full stack "
                            "refit per replicate; single hardware realization "
                            "-- CIs cover shot noise + calibration fit, NOT "
                            "device drift across submissions"},
           "summary": summary, "gain_vs_none": gains}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    fl.stamp(f"wrote {OUT} ({args.B} replicates, "
             f"{time.time() - t0:.0f}s)")
    for k in ("none", "linv_calib", "zne_richardson", "dvaqem_linear_ce",
              "dvaqem_mlp_l2", "retrain_decoder"):
        s = summary[k]
        print(f"{k:<22} {s['point']:.4f}  CI95 "
              f"[{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]")


if __name__ == "__main__":
    main()