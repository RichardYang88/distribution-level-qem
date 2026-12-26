"""
diag_hw.py -- zero-quota diagnostics for the E8 hardware run.

(1) coincidence audit: recompute the fold-1 none RMSE straight from the raw
    counts (independent bin mapping) and compare full precision against the
    simulator strong-config aggregate; print per-row residuals and the
    simulator strong kernel's per-row observable on the same 8 rows.
(2) contraction vs depth: mean |2*Z2Z3| per fold for hw / exact / dm refs.
(3) per-bin offset pattern: mean 4-bin distribution per fold, hw vs exact.
(4) in-sample vs out-of-sample: stack trained on hw calib, scored on the
    calib rows themselves vs the held-out science rows.
(5) chunk drift: mean TV(hw, exact) per submitted 16-circuit chunk.
"""
import json
import os

import numpy as np

import fusion_lib as fl
import hw_analyze as ha
import qrann_ref as qr
import run_fusion_poc as rp
import task_qrann as tq

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "hw_qrann_raw.json")
CIRC = os.path.join(HERE, "results", "hw_qrann_circuits.json")
HW = os.path.join(HERE, "results", "hw_qrann.json")


def main():
    raw = json.load(open(RAW))
    circ = json.load(open(CIRC))
    hw = json.load(open(HW))
    ents = circ["circuits"]
    decode, _ = ha.derive_keymap(raw, circ, verbose=False)
    G = ha._group(raw, ents, decode)
    sci, cal = G["science"], G["calib"]
    dec = fl.dec_linear(qr.OBS_COEF, name="observable_2Z2Z3")

    print("== (1) coincidence audit ==")
    # independent fold-1 none recomputation from raw counts
    idx = sorted({int(ents[r["i"]]["index"]) for r in raw["results"]
                  if ents[r["i"]]["purpose"] == "science"})
    res = []
    for r in sorted([r for r in raw["results"]
                     if ents[r["i"]]["purpose"] == "science"
                     and int(r["fold"]) == 1],
                    key=lambda r: int(ents[r["i"]]["index"])):
        e = ents[r["i"]]
        p = ha.counts_to_dist(r["counts"], decode)
        res.append(float(p @ qr.OBS_COEF) - float(e["y"]))
    rec = float(np.sqrt(np.mean(np.square(res))))
    print(f"recomputed fold-1 none RMSE = {rec!r}")
    print(f"hw_analyze  fold-1 none RMSE = {hw['results']['none']['rmse']!r}")
    print(f"sim strong  none (8 trials)  = 0.861017078115766  "
          f"(13 test rows, full 17/13 split)")
    print(f"|hw - sim| = {abs(rec - 0.861017078115766):.3e}")
    X_test = sci["X"]
    pm_sim = qr.probs_batch(X_test, tq.load_model()["weights"],
                            p_gate=0.03, q=0.05, fold=1)
    print("row  y_true   obs_hw(f1)  obs_sim_strong_kernel(f1)")
    for i in range(len(sci["y"])):
        print(f"{sci['rows'][i]:>3}  {sci['y'][i]:+.4f}  "
              f"{sci['pm'][1][i] @ qr.OBS_COEF:+.4f}  "
              f"{pm_sim[i] @ qr.OBS_COEF:+.4f}")

    print("== (2) contraction vs depth: mean |obs| per fold ==")
    for tag, get in (("hw", lambda f, i: sci["pm"][f][i]),
                     ("exact", lambda f, i: sci["p_exact"][i]),
                     ("dm p.002 q.02", lambda f, i: sci["p_dm_ref"][i])):
        vals = [np.mean([abs(get(f, i) @ qr.OBS_COEF)
                         for i in range(len(sci["y"]))])
                for f in sci["folds"]]
        print(f"{tag:>14}: " + "  ".join(f"fold {f}: {v:.3f}"
                                         for f, v in zip(sci["folds"], vals)))

    print("== (3) per-bin mean distribution (science) ==")
    dm = {f: np.array([ents[r["i"]]["p_dm_ref"] for r in sorted(
        [r for r in raw["results"] if ents[r["i"]]["purpose"] == "science"
         and int(r["fold"]) == f],
        key=lambda r: int(ents[r["i"]]["index"]))])
        for f in sci["folds"]}
    for f in sci["folds"]:
        mh = sci["pm"][f].mean(axis=0)
        me = sci["p_exact"].mean(axis=0)
        md = dm[f].mean(axis=0)
        print(f"fold {f}: hw   = {np.round(mh, 3)}")
        print(f"         exact= {np.round(me, 3)}  dm= {np.round(md, 3)}")
        print(f"         hw-exact = {np.round(mh - me, 3)}")

    print("== (4) in-sample (calib) vs out-of-sample (science) ==")
    truth_c, truth_s = cal["y"], sci["y"]
    for tag, P, truth, pm_noisy, pm_clean in (
            ("calib (in-sample) ", cal["pm"][1], truth_c, cal["pm"],
             cal["p_exact"]),
            ("science (held-out)", sci["pm"][1], truth_s, cal["pm"],
             cal["p_exact"])):
        data = {"probes": cal["y"], "pm_clean": cal["p_exact"],
                "pm_noisy": cal["pm"], "test_probes": truth,
                "pm_test_clean": pm_clean if tag.startswith("calib")
                else sci["p_exact"],
                "pm_test_noisy": cal["pm"] if tag.startswith("calib")
                else sci["pm"], "K": qr.K_OUT, "folds": tuple(sci["folds"])}
        r = {"none": fl.eval_task(P, truth, dec, None, shots=None,
                                  n_trials=1, seed=0)}
        r["linv_calib"] = fl.eval_task(
            P, truth, dec, fl.mitigator_linv_calib(cal["pm"][1],
                                                   cal["p_exact"]),
            shots=None, n_trials=1, seed=0)
        rp.add_dvaqem_maps(r, data, data["probes"], P, truth, dec, None,
                           1, 0, iters=400)
        rp.add_retrain(r, data, data["probes"], P, truth, dec, None, 1, 0)
        line = "  ".join(f"{k}={v['rmse']:.4f}" for k, v in r.items()
                         if k in ("none", "linv_calib", "dvaqem_linear_ce",
                                  "dvaqem_mlp_l2", "retrain_decoder"))
        print(f"{tag}: {line}")

    print("== (5) chunk drift: mean TV(hw, exact) per 16-circuit chunk ==")
    order = [r for r in raw["results"] if ents[r["i"]]["purpose"] != "keymap"]
    for off in range(0, len(order), 16):
        part = order[off:off + 16]
        tvs = []
        for r in part:
            e = ents[r["i"]]
            p = ha.counts_to_dist(r["counts"], decode)
            tvs.append(0.5 * np.abs(p - np.array(e["p_exact"])).sum())
        print(f"chunk {off // 16 + 1} (entries {off + 4}-{off + 4 + len(part) - 1}"
              f"): mean TV = {np.mean(tvs):.3f}  n={len(tvs)}")


if __name__ == "__main__":
    main()
