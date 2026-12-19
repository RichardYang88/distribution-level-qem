"""
scan_tvstar.py -- zero-quota simulator noise scan on the *identical* E8
protocol (same 8 calib / 8 science rows, folds {1,3}, S=1024), analysed by
the very same hw_analyze.py pipeline that scored the hardware counts.

For each (p_gate, q_read) point the exact density-matrix noisy distributions
are sampled into synthetic count dicts (plus deterministic key-map counts),
written as a raw json, and fed to hw_analyze.analyze().  This yields, per
noise point: TV(noisy, noiseless) per fold and the RMSE of every method, so
the flip point TV* (best distribution-level map gain drops below 1) can be
located and compared with the hardware position TV = 0.380 / 0.393.
"""
import json
import os

import numpy as np

import hw_analyze as ha
import qrann_ref as qr
import task_qrann as tq

HERE = os.path.dirname(os.path.abspath(__file__))
CIRC = os.path.join(HERE, "results", "hw_qrann_circuits.json")
OUTDIR = os.path.join(HERE, "results", "scan")

GRID = [(0.02, 0.05), (0.03, 0.05), (0.04, 0.05), (0.05, 0.05),
        (0.06, 0.05), (0.08, 0.05), (0.05, 0.02), (0.08, 0.02),
        (0.12, 0.02)]


def synth_raw(circ, p, q, seed=0):
    ents = circ["circuits"]
    man = circ["manifest"]
    W = tq.load_model()["weights"]
    rng = np.random.default_rng(seed)
    results = []
    for i, e in enumerate(ents):
        if e["purpose"] == "keymap":
            key = e["label"]   # char0 = c1(q3) = b3, char1 = c0(q2) = b2
            results.append({"i": i, "purpose": "keymap",
                            "fold": e.get("fold", 1),
                            "shots": 200, "counts": {key: 200}})
            continue
        pm = qr.probs_batch(np.array([e["features"]]), W, p_gate=p, q=q,
                            fold=int(e["fold"]))[0]
        pm = np.asarray(pm, dtype=float)
        pm = pm / pm.sum()
        n = rng.multinomial(1024, pm)
        counts = {}
        for b, c in enumerate(n):
            if c:
                b2, b3 = b % 2, b // 2
                counts[b3_str(b3) + b2_str(b2)] = int(c)
        results.append({"i": i, "purpose": e["purpose"], "fold": e["fold"],
                        "row": e.get("row"), "shots": 1024, "counts": counts})
    meta = {"mode": "scan", "backend": f"sim p={p} q={q}", "shots": 1024,
            "keymap_shots": 200, "mapping": True,
            "model_subset": man["model"]["subset_idx"]}
    return {"meta": meta, "results": results}


def b3_str(b):
    return str(b)


def b2_str(b):
    return str(b)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0,
                    help="multinomial sampling seed for the synthetic counts")
    ap.add_argument("--suffix", default="",
                    help="filename suffix, e.g. _s1 (default: none = seed-0 set)")
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    circ = json.load(open(CIRC))
    rows = []
    for (p, q) in GRID:
        rawp = os.path.join(OUTDIR, f"raw_p{p}_q{q}{args.suffix}.json")
        outp = os.path.join(OUTDIR, f"ana_p{p}_q{q}{args.suffix}.json")
        json.dump(synth_raw(circ, p, q, seed=args.seed), open(rawp, "w"))
        out = ha.analyze(raw_path=rawp, circ_path=CIRC, out_path=outp,
                         verbose=False)
        tv = out["meta"]["tv_hw_vs_exact_by_fold"]
        r = out["results"]
        gain = lambda k: r["none"]["rmse"] / r[k]["rmse"]
        rows.append({"p": p, "q": q, "tv1": tv[0], "tv3": tv[1],
                     "none": r["none"]["rmse"],
                     "zne": r["zne_richardson"]["rmse"],
                     "lin_ce": r["dvaqem_linear_ce"]["rmse"],
                     "mlp_l2": r["dvaqem_mlp_l2"]["rmse"],
                     "gain_mlp_l2": gain("dvaqem_mlp_l2"),
                     "gain_lin_ce": gain("dvaqem_linear_ce"),
                     "gain_best": max(gain(k) for k in
                                      ("dvaqem_linear_ce", "dvaqem_linear_l2",
                                       "dvaqem_mlp_ce", "dvaqem_mlp_l2",
                                       "dvaqem_linear_mse"))})
        print(f"p={p:<5} q={q:<5} TV={tv[0]:.3f}/{tv[1]:.3f} "
              f"none={r['none']['rmse']:.4f} zne={r['zne_richardson']['rmse']:.4f} "
              f"gain lin_ce={gain('dvaqem_linear_ce'):.2f} "
              f"mlp_l2={gain('dvaqem_mlp_l2'):.2f} "
              f"best={rows[-1]['gain_best']:.2f}", flush=True)
    json.dump(rows, open(os.path.join(
        OUTDIR, f"scan_summary{args.suffix}.json"), "w"), indent=1)
    print("hardware: TV=0.380/0.393 none=0.8610 all gains < 1")


if __name__ == "__main__":
    main()
