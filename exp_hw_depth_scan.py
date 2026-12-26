#!/usr/bin/env python3
"""
exp_hw_depth_scan.py -- Hardware depth scan for 5-qubit QRANN on WK_C180.

Three-phase workflow:
  Phase 1 (main env, Qiskit):  build circuits, train shallow/medium, save JSON
  Phase 2 (qenv, pyqpanda3):   submit to WK_C180 cloud, save raw JSON
  Phase 3 (main env):          analyse with full mitigation stack

Usage:
    # Phase 1: build circuits (main env)
    python3 exp_hw_depth_scan.py --mode build

    # Phase 2: submit to cloud (qenv)
    /home/yqc/github/QEC/qenv/bin/python exp_hw_depth_scan.py --mode submit \
        --chip-id WK_C180_2 --confirm

    # Phase 3: analyse (main env)
    python3 exp_hw_depth_scan.py --mode analyze
"""

import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
QEC_DIR = "/home/yqc/github/QEC"

import fusion_lib as fl
import qrann_ref as qr
import run_fusion_poc as rp
import task_qrann as tq

OUT_CIRCUITS = os.path.join(HERE, "results", "hw_depth_scan_circuits.json")
OUT_RAW      = os.path.join(HERE, "results", "hw_depth_scan_raw.json")
OUT_ANA      = os.path.join(HERE, "results", "hw_depth_scan.json")
TOKEN_FILE   = os.path.join(QEC_DIR, ".originq_token")

HW_BASIS = ["h", "x", "rx", "ry", "rz", "cx"]
N_CALIB, N_SCI = 8, 8
FOLDS = (1, 3)
DATA_SHOTS, KEYMAP_SHOTS = 1024, 200
SEED, MAP_ITERS = 42, 400

def stamp(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ========================== Phase 1: Build ============================

def _feature_map_circuit():
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import ZFeatureMap
    fm = ZFeatureMap(4)
    qc = QuantumCircuit(5, 2); qc.compose(fm, range(4), inplace=True)
    return qc, list(fm.parameters)

def build_qrann_shallow():
    from qiskit import QuantumCircuit
    fm_qc, ip = _feature_map_circuit()
    attn = qr.attention_layer(5, "a1")
    qc = QuantumCircuit(5, 2)
    qc.compose(fm_qc, range(5), inplace=True)
    qc.compose(attn, range(5), inplace=True)
    return qc, ip, list(attn.parameters)

def build_qrann_medium():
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
    full, ip, wp = qr.build_full_circuit()
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(5, 2); qc.compose(full, range(5), inplace=True)
    return qc, ip, wp

BUILDERS = {
    "QRANN-shallow": build_qrann_shallow,
    "QRANN-medium":  build_qrann_medium,
    "QRANN-full":    build_qrann_full,
}

def gate_list(qc):
    gates = []
    for inst in qc.data:
        name = inst.operation.name
        if name in ("barrier", "measure"): continue
        qs = [qc.find_bit(q).index for q in inst.qubits]
        ps = [float(p) for p in inst.operation.params]
        if name not in HW_BASIS:
            raise ValueError(f"gate '{name}' outside {HW_BASIS}")
        gates.append({"g": name, "q": qs, "p": ps})
    return gates

def transpiled_circuit(body, fold=1):
    from qiskit import QuantumCircuit, transpile
    for _ in range((int(fold) - 1) // 2):
        body = body.compose(body.inverse()).compose(body)
    qc = QuantumCircuit(qr.NQ, 2)
    qc.compose(body, inplace=True)
    qc.measure(qr.MEASURED[0], 0)
    qc.measure(qr.MEASURED[1], 1)
    return transpile(qc, basis_gates=HW_BASIS + ["measure"], optimization_level=1)

def exact_probs(body):
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    be = AerSimulator(method="statevector")
    tpl = transpile(body, be, optimization_level=1)
    tpl.save_probabilities(qr.MEASURED)
    res = be.run(tpl).result()
    payload = res.data()["probabilities"]
    if isinstance(payload, dict):
        return np.array([float(payload.get("0x%x" % b, 0.0)) for b in range(qr.K_OUT)])
    return np.asarray(payload, dtype=float)

def train_variant(builder, calib_X, calib_y, maxiter=200, ftol=1e-7):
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
            p = exact_probs(body)
            pred = float(p @ qr.OBS_COEF)
            sq_err += (pred - float(calib_y[i])) ** 2
        return np.sqrt(sq_err / len(calib_y))
    w0 = np.random.RandomState(SEED).uniform(-0.01, 0.01, n_wp)
    r = minimize(loss, w0, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": ftol})
    return {"weights": r.x, "train_rmse": float(r.fun), "success": bool(r.success),
            "nit": int(r.nit), "nfev": int(r.nfev), "n_params": n_wp}

def keymap_circuits():
    from qiskit import QuantumCircuit, transpile
    out = []
    for b3, b2 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        qc = QuantumCircuit(qr.NQ, 2)
        if b2: qc.x(qr.MEASURED[0])
        if b3: qc.x(qr.MEASURED[1])
        qc.measure(qr.MEASURED[0], 0)
        qc.measure(qr.MEASURED[1], 1)
        qt = transpile(qc, basis_gates=HW_BASIS + ["measure"], optimization_level=1)
        out.append({"purpose": "keymap", "label": f"{b3}{b2}", "expect_bin": int(b2 + 2 * b3),
                    "fold": 1, "row": None, "variant": None,
                    "features": None, "y": None, "gates": gate_list(qt),
                    "depth": int(qt.depth()), "size": int(qt.size())})
    return out

def build_all_circuits():
    global OUT_CIRCUITS
    stamp("BUILD phase: depth-variant hardware circuits")
    model = tq.load_model(criterion="median_r2")
    W_full = model["weights"]
    pr = tq.select_probes(N_CALIB, N_SCI, model["trained_rows"])
    stamp(f"probes: {len(pr['Prop_cal'])} calib + {len(pr['Prop_test'])} sci")
    calib_X, calib_y = pr["Elem_cal"], pr["Prop_cal"]
    sci_X, sci_y = pr["Elem_test"], pr["Prop_test"]
    calib_rows, sci_rows = pr["idx_cal"], pr["idx_test"]

    variant_weights = {"QRANN-full": W_full}
    variant_info = {"QRANN-full": {"n_params": qr.N_WEIGHTS,
        "train_rmse": float(model["noiseless"]["own_subset"]["rmse"]), "from": "frozen_fewshot"}}
    for name in ("QRANN-shallow", "QRANN-medium"):
        stamp(f"  training {name} on {N_CALIB} calib rows...")
        t0 = time.time()
        tr = train_variant(BUILDERS[name], calib_X, calib_y)
        variant_weights[name] = tr["weights"]
        variant_info[name] = {"n_params": tr["n_params"], "train_rmse": tr["train_rmse"],
                              "nit": tr["nit"], "nfev": tr["nfev"], "seconds": round(time.time()-t0,1)}
        stamp(f"  {name}: train_rmse={tr['train_rmse']:.6f}, nit={tr['nit']}, {time.time()-t0:.0f}s")

    circuits = keymap_circuits()
    for vname in ("QRANN-shallow", "QRANN-medium", "QRANN-full"):
        W = variant_weights[vname]
        builder = BUILDERS[vname]
        qc_template, ip_list, wp_list = builder()
        stamp(f"  building {vname} circuits...")
        for purpose, Xe, ye, rows in (("calib", calib_X, calib_y, calib_rows),
                                       ("science", sci_X, sci_y, sci_rows)):
            for i in range(len(ye)):
                for fold in FOLDS:
                    d = {p: float(v) for p, v in zip(ip_list, Xe[i])}
                    d.update({p: float(v) for p, v in zip(wp_list, W)})
                    body = qc_template.assign_parameters(d)
                    qt = transpiled_circuit(body, fold=fold)
                    p_ex = exact_probs(body).tolist()
                    circuits.append({"purpose": purpose, "fold": int(fold),
                        "row": int(rows[i]), "index": int(i), "variant": vname,
                        "features": [float(v) for v in Xe[i]], "y": float(ye[i]),
                        "gates": gate_list(qt), "depth": int(qt.depth()),
                        "size": int(qt.size()), "p_exact": p_ex})

    n_cal = sum(1 for c in circuits if c["purpose"] == "calib")
    n_sci = sum(1 for c in circuits if c["purpose"] == "science")
    n_km = sum(1 for c in circuits if c["purpose"] == "keymap")
    budget = {"keymap": {"circuits": n_km, "shots_each": KEYMAP_SHOTS, "total_shots": n_km*KEYMAP_SHOTS},
              "calib": {"circuits": n_cal, "shots_each": DATA_SHOTS, "total_shots": n_cal*DATA_SHOTS},
              "science": {"circuits": n_sci, "shots_each": DATA_SHOTS, "total_shots": n_sci*DATA_SHOTS}}
    budget["total_shots"] = sum(v["total_shots"] for v in budget.values())
    manifest = {"built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": "qrann", "arm": "E8 hardware depth scan",
        "variants": list(BUILDERS), "variant_info": variant_info,
        "model": {"subset_idx": model["subset_idx"], "criterion": model["criterion"],
                  "trained_rows": list(model["trained_rows"])},
        "circuit": {"n_qubits": qr.NQ, "measured": qr.MEASURED,
                    "measure_map": {str(q): i for i, q in enumerate(qr.MEASURED)},
                    "basis": HW_BASIS, "folds": list(FOLDS),
                    "observable": "2*Z_2 Z_3 == 4-bin parity functional"},
        "budget": budget, "n_circuits": len(circuits),
        "shots": DATA_SHOTS, "keymap_shots": KEYMAP_SHOTS}
    os.makedirs(os.path.dirname(OUT_CIRCUITS), exist_ok=True)
    with open(OUT_CIRCUITS, "w") as f:
        json.dump({"manifest": manifest, "circuits": circuits}, f, indent=1)
    stamp(f"wrote {OUT_CIRCUITS}: {len(circuits)} circuits")
    stamp(f"quota: ~{budget['total_shots']:,} shots ({n_km} km + {n_cal} cal + {n_sci} sci)")
    for vname in BUILDERS:
        ds = sorted([c["depth"] for c in circuits if c.get("variant") == vname
                     and c["purpose"] != "keymap" and c["fold"] == 1])
        stamp(f"  {vname} transpiled depth: min={min(ds)}, max={max(ds)}, median={np.median(ds):.0f}")
    return manifest

# ========================== Phase 2: Submit ===========================

def get_token(cli=None):
    if cli: return cli.strip()
    env = os.environ.get("ORIGINQ_TOKEN")
    if env: return env.strip()
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE) as f: return f.read().strip()
    raise SystemExit("no token")

def to_qprog(gates, measured):
    from pyqpanda3.core import QProg, H, X, RX, RY, RZ, CNOT
    try: from pyqpanda3.core import measure as QMEASURE
    except ImportError: from pyqpanda3.core import Measure as QMEASURE
    prog = QProg()
    for g in gates:
        n, qs, ps = g["g"], g["q"], g.get("p", [])
        if n == "h": prog << H(qs[0])
        elif n == "x": prog << X(qs[0])
        elif n == "rx": prog << RX(qs[0], ps[0])
        elif n == "ry": prog << RY(qs[0], ps[0])
        elif n == "rz": prog << RZ(qs[0], ps[0])
        elif n == "cx": prog << CNOT(qs[0], qs[1])
        else: raise ValueError(f"unsupported gate '{n}'")
    for i, qb in enumerate(measured): prog << QMEASURE(qb, i)
    return prog

def submit_group(token, chip_id, entries, shots, measured, tag="",
                 chunk=16, job_timeout=7200, mapping=True):
    if QEC_DIR not in sys.path: sys.path.insert(0, QEC_DIR)
    import qcloud_vscr_new as q
    nq = len(measured) + 3
    service = q._make_qcloud_service(token)
    try: backend = service.backend(chip_id)
    except TypeError: backend = service.backend(chip_id=chip_id)
    options = q._build_options(None, mapping=mapping)
    if options is not None:
        try:
            bb = backend.best_qubit_blocks(nq)
            blocks = list(bb.qubit_blocks) if bb.qubit_blocks else []
            if blocks:
                block = [int(x) for x in blocks[0]]
                options.set_specified_block(block)
                stamp(f"pinned qubit block {block}")
        except Exception as exc:
            stamp(f"best_qubit_blocks unavailable ({exc}); server chooses")
    counts = []
    for off in range(0, len(entries), chunk):
        part = entries[off:off+chunk]
        progs = [to_qprog(c["gates"], measured) for c in part]
        stamp(f"{tag} batch {off//chunk+1}: {len(part)} x {shots} shots")
        job = q._run_job(backend, progs, shots, options=options)
        q._wait_job(job, timeout=job_timeout)
        res = job.result()
        got = q._extract_counts_list(res, len(part), shots)
        counts.extend(got)
        stamp(f"{tag} batch {off//chunk+1}: {len(got)} results received")
    return counts

def _dump_raw(path, meta, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=1, default=str)
    os.replace(tmp, path)

def submit_all(args):
    global OUT_CIRCUITS, OUT_RAW
    OUT_CIRCUITS = args.circuits; OUT_RAW = args.raw
    if not args.confirm: raise SystemExit("refusing real-chip quota: re-run with --confirm")
    if not args.chip_id: raise SystemExit("--chip-id required")
    with open(OUT_CIRCUITS) as f: qc = json.load(f)
    man, ents = qc["manifest"], qc["circuits"]
    measured = man["circuit"]["measured"]
    shots = args.shots or man["shots"]
    kshots = args.keymap_shots or man["keymap_shots"]
    stamp(f"SUBMIT phase: {len(ents)} circuits, ~{man['budget']['total_shots']:,} shots")
    token = get_token(args.token)
    src = ("--token" if args.token else ("$ORIGINQ_TOKEN" if os.environ.get("ORIGINQ_TOKEN") else TOKEN_FILE))
    stamp(f"token: {len(token)} chars from {src}")

    km = [c for c in ents if c["purpose"] == "keymap"]
    results = []
    meta = {"mode": "run", "backend": args.chip_id, "shots": shots,
            "keymap_shots": kshots, "mapping": True}
    if km:
        stamp(f"submitting {len(km)} keymap circuits...")
        cnts = submit_group(token, args.chip_id, km, kshots, measured, tag="keymap")
        for j, c in enumerate(km):
            idx = ents.index(c)
            results.append({"i": idx, "purpose": "keymap", "fold": 1,
                "variant": c.get("variant"), "label": c["label"],
                "shots": kshots, "counts": cnts[j]})
        stamp(f"keymap: {len(cnts)} received")
        _dump_raw(OUT_RAW, meta, results)

    data = [c for c in ents if c["purpose"] != "keymap"]
    stamp(f"submitting {len(data)} data circuits...")
    cnts = submit_group(token, args.chip_id, data, shots, measured, tag="data")
    for j, c in enumerate(data):
        idx = ents.index(c)
        results.append({"i": idx, "purpose": c["purpose"], "fold": c["fold"],
            "variant": c.get("variant"), "row": c.get("row"),
            "index": c.get("index"), "label": c.get("label"),
            "shots": shots, "counts": cnts[j]})
    meta["submitted_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["n_results"] = len(results)
    _dump_raw(OUT_RAW, meta, results)
    stamp(f"wrote {OUT_RAW} ({len(results)} results)")
    return meta

# ========================== Phase 3: Analyze ===========================

def derive_keymap(raw_results, circuits):
    pos, detail = {}, []
    ents = circuits["circuits"]
    for r in raw_results:
        if r["purpose"] != "keymap" or not r.get("counts"): continue
        lab = ents[r["i"]]["label"]
        key = max(r["counts"].items(), key=lambda kv: kv[1])[0]
        ones = [i for i, ch in enumerate(key) if ch == "1"]
        detail.append({"label": lab, "key": key, "n_keys": len(r["counts"]),
                       "top_frac": max(r["counts"].values()) / max(1, sum(r["counts"].values()))})
        if lab == "01" and len(ones) == 1: pos["c0"] = ones[0]
        elif lab == "10" and len(ones) == 1: pos["c1"] = ones[0]
        elif lab in ("00", "11") and len(ones) not in (0, 2):
            raise ValueError(f"keymap {lab} -> '{key}' with {len(ones)} ones")
    if len(pos) != 2:
        raise SystemExit(f"could not derive bit convention: {pos}  {detail}")
    stamp(f"vendor key convention: c0(q2) at char {pos['c0']}, c1(q3) at char {pos['c1']}  {detail}")
    def decode(key): return int(key[pos["c0"]]) + 2 * int(key[pos["c1"]])
    return decode, {"positions": pos, "keymap_detail": detail}

def counts_to_dist(counts, decode, K=4):
    v = np.zeros(K)
    for k, n in counts.items(): v[decode(str(k).replace(" ", ""))] += float(n)
    return v / v.sum()

def group_by_variant(raw, ents, decode):
    acc, meta = {}, {}
    for r in raw["results"]:
        if r["purpose"] == "keymap": continue
        c = ents[r["i"]]
        vname = c.get("variant", "unknown")
        key = (vname, r["purpose"], int(r["fold"]))
        acc.setdefault(key, {})[int(c["index"])] = counts_to_dist(r["counts"], decode)
        meta.setdefault((vname, r["purpose"]), {})[int(c["index"])] = c
    out = {}
    variant_names = sorted(set(v for (v, _, _) in acc))
    for vname in variant_names:
        for purpose in ("calib", "science"):
            key_pref = (vname, purpose)
            if key_pref not in meta: continue
            folds = sorted(set(f for (vv, pp, f) in acc if vv == vname and pp == purpose))
            idx = sorted(meta[key_pref])
            out.setdefault(vname, {})[purpose] = {
                "folds": folds,
                "pm": {f: np.array([acc[(vname, purpose, f)][i] for i in idx])
                       for f in folds if (vname, purpose, f) in acc},
                "y": np.array([meta[key_pref][i]["y"] for i in idx]),
                "X": np.array([meta[key_pref][i]["features"] for i in idx]),
                "rows": [meta[key_pref][i]["row"] for i in idx],
                "p_exact": np.array([meta[key_pref][i]["p_exact"] for i in idx]),
            }
    return out

def analyze_variant(vname, sci, cal, seed=0):
    dec = fl.dec_linear(qr.OBS_COEF, name="observable_2Z2Z3")
    P_test, truth = sci["pm"][1], sci["y"]
    res = {"none": fl.eval_task(P_test, truth, dec, None, shots=None, n_trials=1, seed=seed)}
    if cal is not None:
        res["linv_calib"] = fl.eval_task(P_test, truth, dec,
            fl.mitigator_linv_calib(cal["pm"][1], cal["p_exact"]),
            shots=None, n_trials=1, seed=seed)
    if len(sci["folds"]) > 1:
        res["zne_richardson"] = rp.eval_zne_generic(sci["pm"], truth, dec,
            kind="richardson", shots=None, n_trials=1, seed=seed)
        res["zne_poly1"] = rp.eval_zne_generic(sci["pm"], truth, dec,
            kind="poly", degree=1, shots=None, n_trials=1, seed=seed)
    if cal is not None:
        data = {"probes": cal["y"], "pm_clean": cal["p_exact"],
                "pm_noisy": cal["pm"], "test_probes": sci["y"],
                "pm_test_clean": sci["p_exact"], "pm_test_noisy": sci["pm"],
                "K": qr.K_OUT, "folds": tuple(sci["folds"])}
        rp.add_dvaqem_maps(res, data, data["probes"], P_test, truth, dec,
                           None, 1, seed, iters=MAP_ITERS)
        rp.add_retrain(res, data, data["probes"], P_test, truth, dec, None, 1, seed)
    floor = fl.eval_task(sci["p_exact"], truth, dec, None, shots=None, n_trials=1, seed=seed)

    rmse_none = res["none"]["rmse"]
    # Best mitigator excluding the unmitigated baseline (no fallback): gain<1
    # then quantifies how much even the best mitigator worsens the estimate.
    best_name = min((k for k in res if k != "none"), key=lambda k: res[k]["rmse"])
    best_rmse = res[best_name]["rmse"]
    gain = rmse_none / best_rmse if best_rmse > 1e-12 else float("inf")
    recovery = best_rmse / floor["rmse"]
    return {"rmse_none": float(rmse_none), "rmse_best_mitigated": float(best_rmse),
            "best_mit_method": best_name, "gain": round(gain, 4),
            "recovery_ratio": round(recovery, 4),
            "noiseless_floor": {k: float(floor[k]) for k in ("rmse", "mae", "max_ae")},
            "mitigation": {k: {kk: vv for kk, vv in v.items() if kk != "pred"}
                           for k, v in res.items()}}

def analyze_results():
    global OUT_RAW, OUT_CIRCUITS, OUT_ANA
    stamp("ANALYZE phase: hardware depth scan")
    with open(OUT_RAW) as f: raw = json.load(f)
    with open(OUT_CIRCUITS) as f: circuits = json.load(f)
    man, ents = circuits["manifest"], circuits["circuits"]
    decode, kminfo = derive_keymap(raw["results"], circuits)
    G = group_by_variant(raw, ents, decode)
    variant_names = sorted(G.keys())
    stamp(f"variants found: {variant_names}")

    all_results = {}
    summary_rows = []
    for vname in variant_names:
        grp = G[vname]
        if "science" not in grp:
            stamp(f"  {vname}: no science data, skipping"); continue
        sci, cal = grp["science"], grp.get("calib")
        tv_exact = [fl.total_variation(sci["pm"][f], sci["p_exact"]) for f in sci["folds"]]
        stamp(f"  {vname}: TV(hw,exact) fold1={tv_exact[0]:.4f}, fold3={tv_exact[1]:.4f}")
        vr = analyze_variant(vname, sci, cal, seed=SEED)
        vr["tv_noisy_vs_exact_by_fold"] = {int(f): float(v) for f, v in zip(sci["folds"], tv_exact)}
        all_results[vname] = vr

        depths = [c["depth"] for c in ents if c.get("variant") == vname
                  and c["purpose"] != "keymap" and c.get("fold") == 1]
        depth = int(np.median(depths)) if depths else 0
        n_params = man["variant_info"].get(vname, {}).get("n_params", "?")
        summary_rows.append({
            "variant": vname, "depth": depth, "n_params": n_params,
            "floor_rmse": vr["noiseless_floor"]["rmse"],
            "rmse_none": vr["rmse_none"], "rmse_best": vr["rmse_best_mitigated"],
            "best_method": vr["best_mit_method"], "gain": vr["gain"],
            "recovery": vr["recovery_ratio"]})
        stamp(f"  => RMSE none={vr['rmse_none']:.4f}, best={vr['rmse_best_mitigated']:.4f} "
              f"({vr['best_mit_method']}), gain={vr['gain']:.2f}x, recovery={vr['recovery_ratio']:.2f}x")

    print("\n" + "=" * 95)
    print("HW DEPTH SCAN -- 5-qubit QRANN, WK_C180 real hardware")
    print(f"{'Variant':<20} {'Depth':>6} {'#Prm':>5}  {'Floor':>8} {'RMSE_none':>10} "
          f"{'RMSE_best':>10}  {'Gain':>6} {'Recovery':>8}  {'BestMethod'}")
    print("-" * 95)
    for r in summary_rows:
        print(f"{r['variant']:<20} {str(r['depth']):>6} {str(r['n_params']):>5}  "
              f"{r['floor_rmse']:>8.4f} {r['rmse_none']:>10.4f} {r['rmse_best']:>10.4f}  "
              f"{r['gain']:>6.2f} {r['recovery']:>8.2f}  {r['best_method']}")
    print("=" * 95)
    print("Gain = RMSE_none / RMSE_best_mitigated  (>1 = mitigation helps)")
    print("Recovery = RMSE_best_mitigated / RMSE_noiseless_floor  (1.0 = perfect)\n")

    out = {"meta": {"analyzed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "experiment": "QRANN 5-qubit hardware depth scan",
                     "backend": raw["meta"].get("backend"),
                     "shots": raw["meta"].get("shots"), "keymap": kminfo,
                     "variants": variant_names},
            "summary": summary_rows, "results": all_results}
    os.makedirs(os.path.dirname(OUT_ANA), exist_ok=True)
    with open(OUT_ANA, "w") as f:
        json.dump(out, f, indent=1, default=fl._jsonable)
    stamp(f"wrote {OUT_ANA}")

# ========================== Main ===========================

def main():
    global OUT_CIRCUITS, OUT_RAW, OUT_ANA
    ap = argparse.ArgumentParser(description="Hardware depth scan for 5-qubit QRANN on WK_C180")
    ap.add_argument("--mode", default="build", choices=("build", "submit", "analyze"))
    ap.add_argument("--chip-id", dest="chip_id", default=None)
    ap.add_argument("--token", default=None)
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--keymap-shots", dest="keymap_shots", type=int, default=None)
    ap.add_argument("--confirm", action="store_true", help="required for cloud submission")
    ap.add_argument("--circuits", default=OUT_CIRCUITS)
    ap.add_argument("--raw", default=OUT_RAW)
    ap.add_argument("--out", default=OUT_ANA)
    args = ap.parse_args()
    OUT_CIRCUITS, OUT_RAW, OUT_ANA = args.circuits, args.raw, args.out

    if args.mode == "build":
        build_all_circuits()
    elif args.mode == "submit":
        submit_all(args)
    elif args.mode == "analyze":
        analyze_results()
    return 0

if __name__ == "__main__":
    sys.exit(main())
