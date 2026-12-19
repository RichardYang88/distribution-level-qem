#!/home/yqc/github/QEC/qenv/bin/python
"""
shallow_demo.py -- shallow 2-qubit distribution-level mitigation demo on WK_C180_2.

Demonstrates that D-VAQEM works on real hardware when the circuit is shallow enough
that device noise approximates a faithful (depolarising-like) contraction.

Circuit (2 qubits, depth ~7):
    H(q0), H(q1)
    RZ(f[0], q0), RZ(f[1], q1)      # feature encoding
    RY(p[0], q0), RY(p[1], q1)      # variational layer 1
    CX(q0, q1)                       # entangle
    RY(p[2], q0), RY(p[3], q1)      # variational layer 2
    measure q0->c0, q1->c1           # 4-bin distribution

Shot budget: ~3,400 (4 keymap x 200 + 8 calib x 200 + 8 science x 200).

Run:
    /home/yqc/github/QEC/qenv/bin/python shallow_demo.py --mode sim        # dry-run
    /home/yqc/github/QEC/qenv/bin/python shallow_demo.py --mode keymap     # verify
        --chip-id WK_C180_2 --confirm
    /home/yqc/github/QEC/qenv/bin/python shallow_demo.py --mode run        # full
        --chip-id WK_C180_2 --confirm
"""

import argparse
import json
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
QEC_DIR = "/home/yqc/github/QEC"
TOKEN_FILE = os.path.join(QEC_DIR, ".originq_token")
OUT_RAW = os.path.join(HERE, "results", "shallow_demo_raw.json")
OUT_ANA = os.path.join(HERE, "results", "shallow_demo_ana.json")

if QEC_DIR not in sys.path:
    sys.path.insert(0, QEC_DIR)


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# token
# ---------------------------------------------------------------------------
def get_token(cli=None):
    if cli:
        return cli.strip()
    env = os.environ.get("ORIGINQ_TOKEN")
    if env:
        return env.strip()
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE) as f:
            return f.read().strip()
    raise SystemExit(f"no token")


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
N_FEATURES = 2
N_PARAMS = 4
K_BINS = 4
SEED = 42
CALIB_N = 8
SCIENCE_N = 8
KEYMAP_SHOTS = 200
DATA_SHOTS = 200  # lower than main experiment to save quota

# fixed variational parameters (arbitrary, but chosen to give diverse distributions)
PARAMS = [0.314, 1.257, -0.628, 0.471]

# ---------------------------------------------------------------------------
# exact probability computation (numpy, no qiskit needed)
# ---------------------------------------------------------------------------
def exact_probs(features, params):
    """Exact 4-bin measurement probability for the shallow 2-qubit circuit."""
    features = np.asarray(features, dtype=float)
    params = np.asarray(params, dtype=float)
    sv = np.zeros(4, dtype=complex)
    sv[0] = 1.0

    def _h(sv, q):
        h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        sv2 = sv.reshape(2, 2)
        return (h @ sv2).reshape(-1) if q == 0 else (sv2 @ h.T).reshape(-1)

    def _rz(sv, q, theta):
        t = theta / 2.0
        rz = np.diag([np.exp(-1j * t), np.exp(1j * t)])
        sv2 = sv.reshape(2, 2)
        return (rz @ sv2).reshape(-1) if q == 0 else (sv2 @ rz.T).reshape(-1)

    def _ry(sv, q, theta):
        t = theta / 2.0
        c, s = np.cos(t), np.sin(t)
        ry = np.array([[c, -s], [s, c]], dtype=complex)
        sv2 = sv.reshape(2, 2)
        return (ry @ sv2).reshape(-1) if q == 0 else (sv2 @ ry.T).reshape(-1)

    sv = _h(sv, 0)
    sv = _h(sv, 1)
    sv = _rz(sv, 0, features[0])
    sv = _rz(sv, 1, features[1])
    sv = _ry(sv, 0, params[0])
    sv = _ry(sv, 1, params[1])

    # CX(q0, q1): |a,b> -> |a, a⊕b>; rows=q0 (control), cols=q1 (target)
    sv = sv.reshape(2, 2)
    sv[1] = np.roll(sv[1], 1)   # swap the two elements of row 1 (q0=1 -> flip q1)
    sv = sv.reshape(-1)

    sv = _ry(sv, 0, params[2])
    sv = _ry(sv, 1, params[3])

    return np.abs(sv) ** 2


# ---------------------------------------------------------------------------
# gate list builder  (same portable format as hw_build.py)
# ---------------------------------------------------------------------------
def build_gate_list(features, params):
    """Depth-7 2-qubit circuit as portable gate list."""
    return [
        {"g": "h",  "q": [0]},
        {"g": "h",  "q": [1]},
        {"g": "rz", "q": [0], "p": [float(features[0])]},
        {"g": "rz", "q": [1], "p": [float(features[1])]},
        {"g": "ry", "q": [0], "p": [float(params[0])]},
        {"g": "ry", "q": [1], "p": [float(params[1])]},
        {"g": "cx", "q": [0, 1]},
        {"g": "ry", "q": [0], "p": [float(params[2])]},
        {"g": "ry", "q": [1], "p": [float(params[3])]},
    ]


# ---------------------------------------------------------------------------
# pyqpanda3 conversion  (replicated from run_hw_qrann.py)
# ---------------------------------------------------------------------------
def to_qprog(gates, measured):
    from pyqpanda3.core import QProg, H, X, RX, RY, RZ, CNOT
    try:
        from pyqpanda3.core import measure as QMEASURE
    except ImportError:
        from pyqpanda3.core import Measure as QMEASURE
    prog = QProg()
    for g in gates:
        n, qs, ps = g["g"], g["q"], g.get("p", [])
        if n == "h":
            prog << H(qs[0])
        elif n == "x":
            prog << X(qs[0])
        elif n == "rx":
            prog << RX(qs[0], ps[0])
        elif n == "ry":
            prog << RY(qs[0], ps[0])
        elif n == "rz":
            prog << RZ(qs[0], ps[0])
        elif n == "cx":
            prog << CNOT(qs[0], qs[1])
        else:
            raise ValueError(f"unsupported gate '{n}'")
    for i, qb in enumerate(measured):
        prog << QMEASURE(qb, i)
    return prog


def local_sample(prog, shots):
    from pyqpanda3.core import CPUQVM
    qvm = CPUQVM()
    try:
        qvm.run(prog, shots=shots)
    except TypeError:
        qvm.run(prog, shot=shots)
    res = qvm.result()
    raw = res.get_counts() if hasattr(res, "get_counts") else res
    out = {}
    for k, v in dict(raw).items():
        k = str(k).replace(" ", "")
        out[k] = out.get(k, 0) + int(v)
    return out


# ---------------------------------------------------------------------------
# cloud submission (reused from run_hw_qrann.py / QEC project)
# ---------------------------------------------------------------------------
def submit_group(token, chip_id, entries, shots, measured, tag="",
                 chunk=16, job_timeout=7200, mapping=True):
    import qcloud_vscr_new as q
    nq = 2  # 2-qubit circuit
    service = q._make_qcloud_service(token)
    try:
        backend = service.backend(chip_id)
    except TypeError:
        backend = service.backend(chip_id=chip_id)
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
        part = entries[off:off + chunk]
        progs = [to_qprog(c["gates"], measured) for c in part]
        stamp(f"{tag} batch {off // chunk + 1}: {len(part)} circuits x "
              f"{shots} shots")
        job = q._run_job(backend, progs, shots, options=options)
        q._wait_job(job, timeout=job_timeout)
        res = job.result()
        got = q._extract_counts_list(res, len(part), shots)
        counts.extend(got)
        stamp(f"{tag} batch {off // chunk + 1}: received {len(got)} results")
    return counts


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# linear D-VAQEM (numpy only, no autograd needed)
# ---------------------------------------------------------------------------
def train_linear_dvaqem(noisy_dists, ideal_dists):
    """Learn a linear map M: noisy -> ideal minimising ||M @ noisy - ideal||_2^2.

    noisy_dists, ideal_dists: (N, 4) arrays.
    Returns (4, 4) matrix M, applied as ideal_hat = noisy @ M^T.
    """
    M = np.empty((K_BINS, K_BINS))
    for j in range(K_BINS):
        M[j], _, _, _ = np.linalg.lstsq(noisy_dists, ideal_dists[:, j],
                                         rcond=None)
    return M


def apply_linear_dvaqem(noisy_dists, M):
    """Apply the learned linear map; clip negative probabilities to 0."""
    return np.clip(noisy_dists @ M.T, 0, None)


def total_variation(p, q):
    """Total variation distance between two probability vectors."""
    return 0.5 * np.sum(np.abs(np.asarray(p) - np.asarray(q)))


# ---------------------------------------------------------------------------
# derive keymap (vendor bit-string convention)
# ---------------------------------------------------------------------------
def derive_keymap(raw_results, circuits):
    """Return decoder: key(string) -> bin {0,1,2,3} (b0 + 2*b1)."""
    pos = {}
    detail = []
    for r in raw_results:
        if r["purpose"] != "keymap" or not r.get("counts"):
            continue
        lab = r["label"]  # 'b1b0' convention
        key = max(r["counts"].items(), key=lambda kv: kv[1])[0]
        ones = [i for i, ch in enumerate(key) if ch == "1"]
        detail.append({"label": lab, "key": key, "n_keys": len(r["counts"]),
                       "top_frac": max(r["counts"].values()) /
                       max(1, sum(r["counts"].values()))})
        if lab == "01" and len(ones) == 1:
            pos["c0"] = ones[0]  # q0 = c0
        elif lab == "10" and len(ones) == 1:
            pos["c1"] = ones[0]  # q1 = c1
        elif lab in ("00", "11") and len(ones) not in (0, 2):
            raise ValueError(f"keymap {lab} -> '{key}' with {len(ones)} ones")
    if len(pos) != 2:
        raise SystemExit(f"could not derive bit convention: {pos}  {detail}")
    stamp(f"vendor key convention: c0(q0) at char {pos['c0']}, "
          f"c1(q1) at char {pos['c1']}  {detail}")

    def decode(key):
        return int(key[pos["c0"]]) + 2 * int(key[pos["c1"]])
    return decode


def counts_to_dist(counts, decode, shots):
    """Convert {bitstring: count} to 4-bin probability vector."""
    dist = np.zeros(K_BINS)
    for k, v in counts.items():
        dist[decode(k)] += v
    return dist / max(1, sum(dist))



# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="shallow 2Q D-VAQEM hardware demo")
    ap.add_argument("--mode", default="sim", choices=("sim", "keymap", "run"))
    ap.add_argument("--chip-id", dest="chip_id", default="WK_C180_2")
    ap.add_argument("--token", default=None)
    ap.add_argument("--shots", type=int, default=DATA_SHOTS)
    ap.add_argument("--keymap-shots", dest="keymap_shots", type=int,
                    default=KEYMAP_SHOTS)
    ap.add_argument("--confirm", action="store_true",
                    help="required for real-chip submission")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------
    # 1. Build circuit set
    # ------------------------------------------------------------------
    # generate feature vectors
    feat_cal = rng.uniform(-np.pi, np.pi, (CALIB_N, N_FEATURES))
    feat_sci = rng.uniform(-np.pi, np.pi, (SCIENCE_N, N_FEATURES))

    # compute exact (noiseless) distributions
    ideal_cal = np.array([exact_probs(f, PARAMS) for f in feat_cal])
    ideal_sci = np.array([exact_probs(f, PARAMS) for f in feat_sci])

    # build circuit entries
    circuits = []

    # keymap circuits (|00>, |01>, |10>, |11>)
    for b0, b1, label in [(0, 0, "00"), (1, 0, "01"),
                           (0, 1, "10"), (1, 1, "11")]:
        gates = []
        if b0:
            gates.append({"g": "x", "q": [0]})
        if b1:
            gates.append({"g": "x", "q": [1]})
        circuits.append({
            "purpose": "keymap", "label": label, "fold": 1,
            "row": None, "features": None, "y": None,
            "gates": gates, "ideal_probs": None,
        })

    # calibration circuits
    for i in range(CALIB_N):
        circuits.append({
            "purpose": "calib", "label": None, "fold": 1,
            "row": int(i), "features": feat_cal[i].tolist(), "y": None,
            "gates": build_gate_list(feat_cal[i], PARAMS),
            "ideal_probs": ideal_cal[i].tolist(),
        })

    # science circuits
    for i in range(SCIENCE_N):
        circuits.append({
            "purpose": "science", "label": None, "fold": 1,
            "row": int(i), "features": feat_sci[i].tolist(), "y": None,
            "gates": build_gate_list(feat_sci[i], PARAMS),
            "ideal_probs": ideal_sci[i].tolist(),
        })

    manifest = {
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "circuit": {
            "n_qubits": 2, "measured": [0, 1],
            "measure_map": {"0": 0, "1": 1},
            "depth": 7, "n_params": N_PARAMS, "params": PARAMS,
            "observable": "4-bin distribution (q0,q1)",
        },
        "budget": {
            "keymap": {"circuits": 4, "shots_each": args.keymap_shots,
                       "total_shots": 4 * args.keymap_shots},
            "calib": {"circuits": CALIB_N, "shots_each": args.shots,
                      "total_shots": CALIB_N * args.shots},
            "science": {"circuits": SCIENCE_N, "shots_each": args.shots,
                        "total_shots": SCIENCE_N * args.shots},
            "total_shots": (4 * args.keymap_shots +
                            (CALIB_N + SCIENCE_N) * args.shots),
        },
        "n_circuits": len(circuits),
    }

    qc = {"manifest": manifest, "circuits": circuits}
    measured = manifest["circuit"]["measured"]
    total_shots = manifest["budget"]["total_shots"]

    stamp(f"built {len(circuits)} circuits ({CALIB_N} calib + "
          f"{SCIENCE_N} science + 4 keymap), total ~{total_shots} shots")

    # ------------------------------------------------------------------
    # 2. Execute
    # ------------------------------------------------------------------
    if args.mode == "sim":
        results = []
        for i, c in enumerate(circuits):
            sh = (args.keymap_shots if c["purpose"] == "keymap"
                  else args.shots)
            prog = to_qprog(c["gates"], measured)
            counts = local_sample(prog, sh)
            results.append({
                "i": i, "purpose": c["purpose"], "fold": 1,
                "row": c.get("row"), "label": c.get("label"),
                "shots": sh, "counts": counts,
            })
            if c["purpose"] == "keymap":
                stamp(f"  keymap {c['label']} -> {counts}")
        meta = {"mode": "sim", "backend": "pyqpanda3 CPUQVM (local)",
                "shots": args.shots, "keymap_shots": args.keymap_shots}

    else:
        if not args.confirm:
            raise SystemExit("refusing to spend real-chip quota: "
                             "re-run with --confirm")
        if not args.chip_id:
            raise SystemExit("--chip-id is required for real-chip submission")

        token = get_token(args.token)
        src = ("--token" if args.token else
               ("$ORIGINQ_TOKEN" if os.environ.get("ORIGINQ_TOKEN")
                else TOKEN_FILE))
        stamp(f"token: {len(token)} chars from {src}")
        stamp(f"chip: {args.chip_id}, total ~{total_shots} shots")

        results = []
        meta = {"mode": args.mode, "backend": args.chip_id,
                "shots": args.shots, "keymap_shots": args.keymap_shots,
                "mapping": True}

        # --- keymap ---
        km_ents = [c for c in circuits if c["purpose"] == "keymap"]
        cnts = submit_group(token, args.chip_id, km_ents,
                            args.keymap_shots, measured, tag="keymap")
        for j, c in enumerate(km_ents):
            idx = circuits.index(c)
            results.append({
                "i": idx, "purpose": "keymap", "fold": 1,
                "row": None, "label": c["label"],
                "shots": args.keymap_shots, "counts": cnts[j],
            })
        stamp(f"keymap: {len(cnts)} circuits received")
        _dump(OUT_RAW, {"meta": meta, "results": results})

        # --- calib + science ---
        if args.mode == "run":
            data_ents = [c for c in circuits if c["purpose"] != "keymap"]
            cnts = submit_group(token, args.chip_id, data_ents,
                                args.shots, measured, tag="data")
            for j, c in enumerate(data_ents):
                idx = circuits.index(c)
                results.append({
                    "i": idx, "purpose": c["purpose"], "fold": 1,
                    "row": c.get("row"), "label": None,
                    "shots": args.shots, "counts": cnts[j],
                })
            stamp(f"data: {len(cnts)} circuits received")

        _dump(OUT_RAW, {"meta": meta, "results": results})

    # ------------------------------------------------------------------
    # 3. Analyse (skip for keymap-only mode)
    # ------------------------------------------------------------------
    if args.mode == "keymap":
        stamp("keymap-only mode: analysis skipped (no calib/science data)")
        _dump(OUT_RAW, {"meta": meta, "results": results})
        stamp(f"wrote {OUT_RAW}")
        return 0
    meta["submitted_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["n_results"] = len(results)

    # derive keymap
    decode = derive_keymap(results, qc)

    # extract distributions
    calib_noisy, calib_ideal = [], []
    sci_noisy, sci_ideal = [], []

    for r in results:
        c = circuits[r["i"]]
        if c["purpose"] == "keymap":
            continue
        dist = counts_to_dist(r["counts"], decode, r["shots"])
        ideal = np.array(c["ideal_probs"])
        if c["purpose"] == "calib":
            calib_noisy.append(dist)
            calib_ideal.append(ideal)
        elif c["purpose"] == "science":
            sci_noisy.append(dist)
            sci_ideal.append(ideal)

    calib_noisy = np.array(calib_noisy)
    calib_ideal = np.array(calib_ideal)
    sci_noisy = np.array(sci_noisy)
    sci_ideal = np.array(sci_ideal)

    # raw TV
    tvs_raw = np.array([total_variation(sci_noisy[i], sci_ideal[i])
                        for i in range(SCIENCE_N)])
    tv_raw_mean = float(np.mean(tvs_raw))
    tv_raw_std = float(np.std(tvs_raw))

    # linear D-VAQEM
    M = train_linear_dvaqem(calib_noisy, calib_ideal)
    sci_mitigated = apply_linear_dvaqem(sci_noisy, M)
    # re-normalise
    for i in range(SCIENCE_N):
        s = sci_mitigated[i].sum()
        if s > 0:
            sci_mitigated[i] /= s

    tvs_mit = np.array([total_variation(sci_mitigated[i], sci_ideal[i])
                        for i in range(SCIENCE_N)])
    tv_mit_mean = float(np.mean(tvs_mit))
    tv_mit_std = float(np.std(tvs_mit))

    gain = tv_raw_mean / tv_mit_mean if tv_mit_mean > 1e-12 else float("inf")

    stamp(f"TV raw  = {tv_raw_mean:.4f} +- {tv_raw_std:.4f}  "
          f"(per sc: {np.round(tvs_raw, 4).tolist()})")
    stamp(f"TV mit  = {tv_mit_mean:.4f} +- {tv_mit_std:.4f}  "
          f"(per sc: {np.round(tvs_mit, 4).tolist()})")
    stamp(f"TV gain = {gain:.4f}")
    if gain > 1.0:
        stamp("PASS: mitigation works on shallow HW (gain > 1)")
    else:
        stamp("NULL: even shallow depth exceeds device structural threshold")

    ana = {
        "meta": meta,
        "circuit": manifest["circuit"],
        "params": PARAMS,
        "n_calib": CALIB_N,
        "n_science": SCIENCE_N,
        "shots": args.shots,
        "results": {
            "tv_raw_mean": tv_raw_mean,
            "tv_raw_std":  tv_raw_std,
            "tv_raw_per_circuit": tvs_raw.tolist(),
            "tv_mit_mean": tv_mit_mean,
            "tv_mit_std":  tv_mit_std,
            "tv_mit_per_circuit": tvs_mit.tolist(),
            "tv_gain": gain,
            "conclusion": ("positive" if gain > 1.0 else "null_or_negative"),
        },
    }
    _dump(OUT_ANA, ana)
    stamp(f"wrote {OUT_RAW}  and  {OUT_ANA}")

    # also save circuit manifest for reproducibility
    _dump(os.path.join(HERE, "results", "shallow_demo_circuits.json"), qc)

    return 0 if gain > 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
