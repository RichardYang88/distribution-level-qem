#!/usr/bin/env python3
"""Revision statistics aggregator (multi-seed paired gains, tests, sensitivity).

Reads results/revision/fusion_poc_seed{0..3}.json plus the sensitivity runs
(fusion_poc_iters200/800.json, fusion_poc_calib9/25.json) and emits
results/revision/sim_stats.json with:
  * per config/method: per-seed RMSE, gain mean/sd across seeds, paired
    per-trial RMSE differences vs none pooled over seeds (4 seeds x 8 trials),
    Wilcoxon signed-rank p (two-sided) with Holm adjustment over the full
    family of method-vs-none tests;
  * best-map and retrain gains per config per seed (appendix table);
  * sensitivity: best-map / retrain gains at iters 200/400/800, calib 9/17/25.
Prints LaTeX-ready rows.  Run from fusion_experiments/:
    python3 results/revision/stats_report.py
"""
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [0, 1, 2, 3]
ARM_CONFIGS = {
    "qrann": ["mild", "strong"],
    "aeqip": ["readout_only", "depol_plus_readout", "exact_dm_pgate"],
    "vqcnni": ["depol_readout"],
}
MAPS = ["dvaqem_linear_ce", "dvaqem_linear_l2", "dvaqem_mlp_ce",
        "dvaqem_mlp_l2", "dvaqem_linear_mse"]


def load(name):
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (input: dict key->p)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def main():
    seed_data = {}
    for s in SEEDS:
        d = load(f"fusion_poc_seed{s}.json")
        if d is None:
            print(f"WARNING: missing fusion_poc_seed{s}.json")
        else:
            seed_data[s] = d
    if not seed_data:
        raise SystemExit("no seed files found")

    out = {"seeds_available": sorted(seed_data), "configs": {}}
    pvals = {}
    for arm, cfgs in ARM_CONFIGS.items():
        for cfg in cfgs:
            key = f"{arm}/{cfg}"
            methods = sorted(
                set().union(*(set(seed_data[s][arm]["configs"][cfg]["results"])
                              for s in seed_data)))
            rec = {"methods": {}}
            for m in methods:
                per_seed_rmse, per_seed_gain, diffs = {}, {}, []
                for s, d in seed_data.items():
                    res = d[arm]["configs"][cfg]["results"]
                    if m not in res or "none" not in res:
                        continue
                    r, n = res[m], res["none"]
                    per_seed_rmse[s] = r["rmse"]
                    per_seed_gain[s] = n["rmse"] / r["rmse"]
                    if m != "none" and "rmse_trials" in r and "rmse_trials" in n:
                        diffs.extend(np.array(n["rmse_trials"])
                                     - np.array(r["rmse_trials"]))
                gains = np.array(list(per_seed_gain.values()))
                entry = {
                    "rmse_per_seed": per_seed_rmse,
                    "gain_per_seed": per_seed_gain,
                    "gain_mean": float(gains.mean()),
                    "gain_sd": float(gains.std(ddof=1)) if len(gains) > 1 else 0.0,
                    "gain_min": float(gains.min()),
                    "gain_max": float(gains.max()),
                }
                if m != "none" and diffs:
                    diffs = np.array(diffs)
                    w = stats.wilcoxon(diffs, alternative="two-sided")
                    entry["n_pairs"] = int(len(diffs))
                    entry["mean_rmse_reduction"] = float(diffs.mean())
                    entry["wilcoxon_p"] = float(w.pvalue)
                    pvals[f"{key}/{m}"] = float(w.pvalue)
                rec["methods"][m] = entry
            best = {}
            for s, d in seed_data.items():
                res = d[arm]["configs"][cfg]["results"]
                none = res["none"]["rmse"]
                cand = {m: none / res[m]["rmse"] for m in MAPS if m in res}
                bm = max(cand, key=cand.get)
                best[s] = {"method": bm, "gain": cand[bm]}
            rec["best_map_per_seed"] = best
            out["configs"][key] = rec

    adj = holm(pvals)
    for key, rec in out["configs"].items():
        for m, entry in rec["methods"].items():
            k = f"{key}/{m}"
            if k in adj:
                entry["wilcoxon_p_holm"] = adj[k]

    # ---- sensitivity passes (seed 0) ----
    sens = {}
    base = seed_data.get(0)
    passes = {"iters200": load("fusion_poc_iters200.json"),
              "iters400": base,
              "iters800": load("fusion_poc_iters800.json"),
              "calib9": load("fusion_poc_calib9.json"),
              "calib17": base,
              "calib25": load("fusion_poc_calib25.json")}
    for pname, d in passes.items():
        if d is None:
            print(f"WARNING: missing sensitivity pass {pname}")
            continue
        sens[pname] = {}
        for arm, cfgs in ARM_CONFIGS.items():
            for cfg in cfgs:
                res = d[arm]["configs"][cfg]["results"]
                none = res["none"]["rmse"]
                cand = {m: none / res[m]["rmse"] for m in MAPS if m in res}
                bm = max(cand, key=cand.get)
                sens[pname][f"{arm}/{cfg}"] = {
                    "best_map": bm, "best_gain": cand[bm],
                    "retrain_gain": (none / res["retrain_decoder"]["rmse"]
                                     if "retrain_decoder" in res else None),
                    "none_rmse": none,
                }
    out["sensitivity"] = sens

    # ---- global checks for the paper claims ----
    all_map_gains = []
    for key, rec in out["configs"].items():
        for m in MAPS:
            if m in rec["methods"]:
                all_map_gains.extend(rec["methods"][m]["gain_per_seed"].values())
    best_means = [np.mean([v["gain"] for v in rec["best_map_per_seed"].values()])
                  for rec in out["configs"].values()]
    retrain_means = [rec["methods"]["retrain_decoder"]["gain_mean"]
                     for rec in out["configs"].values()
                     if "retrain_decoder" in rec["methods"]]
    out["summary"] = {
        "all_map_variant_gains_gt1": bool(min(all_map_gains) > 1.0),
        "min_map_variant_gain": float(min(all_map_gains)),
        "best_map_gain_mean_range": [float(min(best_means)), float(max(best_means))],
        "retrain_gain_mean_max": float(max(retrain_means)),
        "n_tests_holm": len(pvals),
        "n_sig_holm_005": sum(1 for v in adj.values() if v < 0.05),
    }

    dst = os.path.join(HERE, "sim_stats.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", dst)

    print("\n== per-config gain mean±sd across seeds (best map, retrain) ==")
    for key, rec in out["configs"].items():
        bm = rec["best_map_per_seed"]
        g = np.array([v["gain"] for v in bm.values()])
        rt = rec["methods"].get("retrain_decoder", {})
        print(f"{key:14s} best-map {g.mean():.2f}±{g.std(ddof=1):.2f} "
              f"[{g.min():.2f},{g.max():.2f}]  retrain "
              f"{rt.get('gain_mean', float('nan')):.2f}±{rt.get('gain_sd', 0):.2f}")
    print("\n== summary ==", json.dumps(out["summary"], indent=1))
    print("\n== LaTeX rows: config & best-map gain & retrain gain & min Holm p ==")
    for key, rec in out["configs"].items():
        bm = np.array([v["gain"] for v in rec["best_map_per_seed"].values()])
        rt = rec["methods"].get("retrain_decoder", {})
        mp = [rec["methods"][m].get("wilcoxon_p_holm", 1.0) for m in MAPS
              if m in rec["methods"]]
        print(f"{key} & {bm.mean():.2f}$\\pm${bm.std(ddof=1):.2f} & "
              f"{rt.get('gain_mean', 0):.2f}$\\pm${rt.get('gain_sd', 0):.2f} & "
              f"{min(mp):.1e} \\\\")


if __name__ == "__main__":
    main()