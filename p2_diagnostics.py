"""
p2_diagnostics.py -- P2 revision diagnostics: is the E8 hardware noise
inside the two-parameter (p_gate, q_read) depolarizing+readout family used
by the zero-quota scan?

For every family grid point we compute, on the SAME 8 science rows:
  * TV(family, exact) per fold (max-row statistic, as in hw_analyze),
  * orientation correlation r(obs_family, y) and sign agreement,
  * fold-1 -> fold-3 contraction ratio,
  * residual TV(family, hardware-empirical): mean and max over rows,
  * the multinomial shot-noise floor E[TV(sampled family, family)] so the
    residual can be judged against sampling noise rather than against 0.

Hardware counterparts (with bootstrap CIs) come from hw_bootstrap.json.
If min residual TV >> shot-noise floor, the hardware error is NOT in the
scanned family and matching TV alone cannot transfer the scan's flip
point TV* to the device.

Usage:  python3 p2_diagnostics.py
Output: results/revision/p2_diagnostics.json
"""
import json
import os
import time

import numpy as np

import fusion_lib as fl
import hw_bootstrap as hb
import qrann_ref as qr
import task_qrann as tq

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "revision", "p2_diagnostics.json")
BOOT = os.path.join(HERE, "results", "revision", "hw_bootstrap.json")

GRID = [(0.02, 0.05), (0.03, 0.05), (0.04, 0.05), (0.05, 0.05),
        (0.06, 0.05), (0.08, 0.05), (0.05, 0.02), (0.08, 0.02),
        (0.12, 0.02), (0.04, 0.02), (0.06, 0.02), (0.10, 0.02)]


def row_tv(P, Q):
    return 0.5 * np.abs(np.asarray(P) - np.asarray(Q)).sum(axis=1)


def shot_floor(pm, S=1024, n=400, seed=777):
    """E[max-row TV] and E[mean-row TV] of multinomial samples of pm at S
    shots (the mean-row floor is the like-for-like comparator for the
    mean-row residual TV)."""
    rng = np.random.default_rng(seed)
    vmax, vmean = [], []
    for _ in range(n):
        samp = np.array([rng.multinomial(S, p) / S for p in pm])
        tv = row_tv(samp, pm)
        vmax.append(float(tv.max()))
        vmean.append(float(tv.mean()))
    return (float(np.mean(vmax)), float(np.std(vmax)),
            float(np.mean(vmean)))


def main():
    base = hb.load_base()
    sci = base["science"]
    y, p_exact, hw1 = sci["y"], sci["p_exact"], sci["pm"][1]
    W = tq.load_model(verbose=False)["weights"]
    raw = json.load(open(hb.RAW))
    circ = json.load(open(hb.CIRC))
    feats = {int(c["index"]): c["features"] for c in circ["circuits"]
             if c["purpose"] == "science"}
    X = np.array([feats[i] for i in sci["idx"]])
    rows = []
    for (p, q) in GRID:
        pm1 = np.asarray(qr.probs_batch(X, W, p_gate=p, q=q, fold=1))
        pm3 = np.asarray(qr.probs_batch(X, W, p_gate=p, q=q, fold=3))
        obs1, obs3 = pm1 @ qr.OBS_COEF, pm3 @ qr.OBS_COEF
        res_tv = row_tv(pm1, hw1)
        floor_mean, floor_std, floor_meanrow = shot_floor(pm1)
        rows.append({
            "p": p, "q": q,
            "tv1_vs_exact": float(row_tv(pm1, p_exact).max()),
            "tv3_vs_exact": float(row_tv(pm3, p_exact).max()),
            "r_obs_y": float(np.corrcoef(obs1, y)[0, 1]),
            "sign_agree": float(np.mean(np.sign(obs1) == np.sign(y))),
            "fold_ratio": float(np.mean(np.abs(obs3)) / np.mean(np.abs(obs1))),
            "resid_tv_mean": float(res_tv.mean()),
            "resid_tv_max": float(res_tv.max()),
            "shot_floor_max_tv": floor_mean,
            "shot_floor_std": floor_std,
            "shot_floor_mean_tv": floor_meanrow,
        })
        print(f"p={p:<5} q={q:<5} TV1={rows[-1]['tv1_vs_exact']:.3f} "
              f"r={rows[-1]['r_obs_y']:.3f} "
              f"resid(mean/max)={res_tv.mean():.3f}/{res_tv.max():.3f} "
              f"floor={floor_mean:.3f}", flush=True)
    best = min(rows, key=lambda r: r["resid_tv_mean"])
    boot = json.load(open(BOOT)) if os.path.exists(BOOT) else None
    hw = {"tv1_max": float(row_tv(hw1, p_exact).max()),
          "tv1_mean": float(row_tv(hw1, p_exact).mean()),
          "r_obs_y": float(np.corrcoef(hw1 @ qr.OBS_COEF, y)[0, 1]),
          "fold_ratio": float(np.mean(np.abs(sci["pm"][3] @ qr.OBS_COEF))
                              / np.mean(np.abs(hw1 @ qr.OBS_COEF)))}
    rmeta = raw.get("meta", {})
    out = {"meta": {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                 time.gmtime()),
                    "script": "p2_diagnostics.py",
                    "raw": os.path.relpath(hb.RAW, HERE),
                    "backend": rmeta.get("backend"),
                    "submitted_utc": rmeta.get("submitted_utc")},
           "grid": rows, "best_fit_by_resid": best, "hardware": hw,
           "hardware_bootstrap": (boot["summary"] if boot else None),
           "conclusion_rule": "family membership requires residual TV "
                              "comparable to the shot-noise floor"}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nbest family fit: p={best['p']} q={best['q']} "
          f"resid_mean={best['resid_tv_mean']:.3f} "
          f"(shot floor {best['shot_floor_max_tv']:.3f} max-row / "
          f"{best['shot_floor_mean_tv']:.3f} mean-row)")
    print(f"hardware: TV1max={hw['tv1_max']:.3f} TV1mean={hw['tv1_mean']:.3f} "
          f"r={hw['r_obs_y']:.3f} fold_ratio={hw['fold_ratio']:.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()