"""
hw_analyze.py -- analyse the E8 QRANN hardware (or local-sim) counts.

Runs in the main environment (needs ``autograd`` via fusion_lib).

Steps
-----
1. Derive the vendor's bit-string convention from the four deterministic
   key-map circuits (|00>,|01>,|10>,|11> on the measured pair) -- measured,
   never assumed.
2. Convert every circuit's counts into the 4-bin distribution of the pooled
   pair (q2,q3) and compare with the exact Aer reference (total variation).
3. Run *exactly* the mitigation stack of the simulator PoC on the hardware
   data (no re-sampling: the counts are the data), scored against the true
   standardized alloy property of each held-out row.
4. Write ``results/hw_qrann.json``.

Usage:
    python3 hw_analyze.py [--raw results/hw_qrann_raw.json]
"""

import argparse
import json
import os
import time

import numpy as np

import fusion_lib as fl
import qrann_ref as qr
import run_fusion_poc as rp
import task_qrann as tq

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "hw_qrann_raw.json")
CIRC = os.path.join(HERE, "results", "hw_qrann_circuits.json")
OUT = os.path.join(HERE, "results", "hw_qrann.json")


def derive_keymap(raw, circuits, verbose=True):
    """Return a decoder key(bitstring) -> bin index in {0,1,2,3}.

    bin = b2 + 2*b3 with b2 = q2 (classical bit 0) and b3 = q3 (bit 1), which is
    exactly the ordering of ``qr.OBS_COEF``.  The character positions of the two
    classical bits inside the vendor's key string are read off the deterministic
    key-map circuits.
    """
    ents = circuits["circuits"]
    pos = {}
    detail = []
    for r in raw["results"]:
        if r["purpose"] != "keymap" or not r.get("counts"):
            continue
        lab = ents[r["i"]]["label"]            # 'b3b2'
        key = max(r["counts"].items(), key=lambda kv: kv[1])[0]
        ones = [i for i, ch in enumerate(key) if ch == "1"]
        detail.append({"label": lab, "key": key, "n_keys": len(r["counts"]),
                       "top_frac": max(r["counts"].values()) /
                       max(1, sum(r["counts"].values()))})
        if lab == "01" and len(ones) == 1:
            pos["c0"] = ones[0]
        elif lab == "10" and len(ones) == 1:
            pos["c1"] = ones[0]
        elif lab in ("00", "11") and len(ones) not in (0, 2):
            raise ValueError(f"key-map circuit {lab} returned '{key}' "
                             f"with {len(ones)} ones -- inconsistent")
    if len(pos) != 2:
        raise SystemExit(f"could not establish the bit convention from the "
                         f"key-map circuits (found {pos}); detail={detail}")
    if verbose:
        fl.stamp(f"vendor key convention: c0(q2) at char {pos['c0']}, "
                 f"c1(q3) at char {pos['c1']}  {detail}")

    def decode(key):
        b2 = int(key[pos["c0"]])
        b3 = int(key[pos["c1"]])
        return b2 + 2 * b3
    return decode, {"positions": pos, "keymap_detail": detail}


def counts_to_dist(counts, decode, K=4):
    v = np.zeros(K)
    for k, n in counts.items():
        v[decode(str(k).replace(" ", ""))] += float(n)
    return v / v.sum()


def _group(raw, ents, decode):
    """(purpose, fold) -> {index: distribution}, plus per-purpose label /
    feature / exact-reference tables in index order."""
    acc, meta = {}, {}
    for r in raw["results"]:
        if r["purpose"] == "keymap":
            continue
        c = ents[r["i"]]
        acc.setdefault((r["purpose"], int(r["fold"])), {})[int(c["index"])] = \
            counts_to_dist(r["counts"], decode)
        meta.setdefault(r["purpose"], {})[int(c["index"])] = c
    out = {}
    for purpose in {p for p, _ in acc}:
        folds = sorted(f for p, f in acc if p == purpose)
        idx = sorted(meta[purpose])
        out[purpose] = {
            "folds": folds,
            "pm": {f: np.array([acc[(purpose, f)][i] for i in idx])
                   for f in folds if (purpose, f) in acc},
            "y": np.array([meta[purpose][i]["y"] for i in idx]),
            "X": np.array([meta[purpose][i]["features"] for i in idx]),
            "rows": [meta[purpose][i]["row"] for i in idx],
            "p_exact": np.array([meta[purpose][i]["p_exact"] for i in idx]),
            "p_dm_ref": (np.array([meta[purpose][i]["p_dm_ref"] for i in idx])
                         if "p_dm_ref" in meta[purpose][idx[0]] else None),
        }
    return out


def analyze(raw_path=RAW, circ_path=CIRC, out_path=OUT, map_iters=400,
            seed=0, verbose=True):
    """Hardware counts -> 4-bin distributions -> the PoC mitigation stack."""
    with open(raw_path) as f:
        raw = json.load(f)
    with open(circ_path) as f:
        circuits = json.load(f)
    man, ents = circuits["manifest"], circuits["circuits"]
    decode, kminfo = derive_keymap(raw, circuits, verbose=verbose)
    G = _group(raw, ents, decode)
    if "science" not in G:
        raise SystemExit("no science circuits in the raw file (did the "
                         "submission complete?)")
    dec = fl.dec_linear(qr.OBS_COEF, name="observable_2Z2Z3")
    sci, cal = G["science"], G.get("calib")
    tv_exact = [fl.total_variation(sci["pm"][f], sci["p_exact"])
                for f in sci["folds"]]
    shots_used = int(next((r.get("shots") for r in raw["results"]
                           if r["purpose"] == "science"), 0) or 0)
    per_row = []
    for i in range(len(sci["y"])):
        hw1 = sci["pm"][1][i]
        per_row.append({
            "row": int(sci["rows"][i]), "y_true": float(sci["y"][i]),
            "obs_hw": float(hw1 @ qr.OBS_COEF),
            "obs_exact": float(sci["p_exact"][i] @ qr.OBS_COEF),
            "obs_dm_ref": (None if sci["p_dm_ref"] is None else
                           float(sci["p_dm_ref"][i] @ qr.OBS_COEF)),
            "tv_hw_vs_exact": float(np.sum(np.abs(hw1 - sci["p_exact"][i])) / 2),
            "tv_hw_vs_dm_ref": (None if sci["p_dm_ref"] is None else
                                float(np.sum(np.abs(hw1 - sci["p_dm_ref"][i]))
                                      / 2))})

    data = {"probes": None if cal is None else cal["y"],
            "pm_clean": None if cal is None else cal["p_exact"],
            "pm_noisy": None if cal is None else cal["pm"],
            "test_probes": sci["y"], "pm_test_clean": sci["p_exact"],
            "pm_test_noisy": sci["pm"], "K": qr.K_OUT,
            "folds": tuple(sci["folds"])}
    P_test, truth = sci["pm"][1], sci["y"]
    res = {"none": fl.eval_task(P_test, truth, dec, None, shots=None,
                                n_trials=1, seed=seed)}
    if cal is not None:
        res["linv_calib"] = fl.eval_task(
            P_test, truth, dec,
            fl.mitigator_linv_calib(cal["pm"][1], cal["p_exact"]),
            shots=None, n_trials=1, seed=seed)
    if len(sci["folds"]) > 1:
        res["zne_richardson"] = rp.eval_zne_generic(
            sci["pm"], truth, dec, kind="richardson", shots=None,
            n_trials=1, seed=seed)
        res["zne_poly1"] = rp.eval_zne_generic(
            sci["pm"], truth, dec, kind="poly", degree=1, shots=None,
            n_trials=1, seed=seed)
    if cal is not None:
        rp.add_dvaqem_maps(res, data, data["probes"], P_test, truth, dec,
                           None, 1, seed, iters=map_iters)
        rp.add_retrain(res, data, data["probes"], P_test, truth, dec, None,
                       1, seed)
    floor = fl.eval_task(sci["p_exact"], truth, dec, None, shots=None,
                         n_trials=1, seed=seed)

    out = {"meta": {"analyzed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                   time.gmtime()),
                    "raw": os.path.basename(raw_path),
                    "hardware": raw["meta"], "keymap": kminfo,
                    "shots": shots_used,
                    "model": {k: man["model"][k] for k in
                              ("subset_idx", "criterion", "noiseless_test")},
                    "n_test_rows": int(len(truth)),
                    "n_calib_rows": 0 if cal is None else int(len(cal["y"])),
                    "folds": sci["folds"],
                    "tv_hw_vs_exact_by_fold": tv_exact,
                    "dm_ref": man.get("dm_ref", {})},
           "noiseless_floor": {k: float(floor[k])
                               for k in ("rmse", "mae", "max_ae")},
           "results": {k: {kk: vv for kk, vv in v.items() if kk != "pred"}
                       for k, v in res.items()},
           "per_row": per_row}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, default=fl._jsonable)
    if verbose:
        rp.print_table(f"E8 QRANN [{raw['meta'].get('backend')}] "
                       f"-- RMSE(property), S={shots_used}", res)
        fl.stamp(f"noiseless floor RMSE={floor['rmse']:.4f} | TV(hw, exact) "
                 f"by fold = " + ", ".join(f"{t:.3f}" for t in tv_exact))
        fl.stamp(f"wrote {out_path}")
    return out


def main():
    ap = argparse.ArgumentParser(description="analyse E8 QRANN hardware data")
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--circuits", default=CIRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--map-iters", dest="map_iters", type=int, default=400)
    args = ap.parse_args()
    analyze(args.raw, args.circuits, args.out, map_iters=args.map_iters)


if __name__ == "__main__":
    main()
