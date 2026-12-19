"""
run_hw_qrann.py -- E8: submit (or locally sample) the QRANN hardware circuit set.

Run this inside the pyqpanda3 environment:

    /home/yqc/github/QEC/qenv/bin/python run_hw_qrann.py --mode sim
    /home/yqc/github/QEC/qenv/bin/python run_hw_qrann.py --mode keymap \
        --chip-id WK_C180_2 --confirm
    /home/yqc/github/QEC/qenv/bin/python run_hw_qrann.py --mode run \
        --chip-id WK_C180_2 --confirm

Modes
-----
``sim``     local pyqpanda3 CPUQVM sampling of every circuit.  No account, no
            quota: it validates the gate-list -> QProg conversion, the
            measurement map and the key convention end-to-end.
``keymap``  submits ONLY the 4 deterministic key-map circuits (|00>,|01>,|10>,
            |11> on the measured pair) -- the cheapest possible real-chip call
            (4 x --keymap-shots).  The vendor's bit-string convention is
            *measured*, never assumed: the QEC hardware notes document that
            guessing it silently selects the complement analysis window.
``run``     submits the full set (keymap + calibration + science), chunked, with
            incremental raw dumps so a quota death mid-run keeps the data
            already received.  Requires --chip-id and --confirm.

Token: --token, else $ORIGINQ_TOKEN, else /home/yqc/github/QEC/.originq_token.
Cloud plumbing (service/options/job-wait/counts extraction) is reused from the
QEC project's proven ``qcloud_vscr_new`` module rather than re-implemented.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
QEC_DIR = "/home/yqc/github/QEC"
TOKEN_FILE = os.path.join(QEC_DIR, ".originq_token")
CIRCUITS = os.path.join(HERE, "results", "hw_qrann_circuits.json")
RAW = os.path.join(HERE, "results", "hw_qrann_raw.json")

if QEC_DIR not in sys.path:
    sys.path.insert(0, QEC_DIR)


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_set(path=CIRCUITS):
    with open(path) as f:
        return json.load(f)


def get_token(cli=None):
    if cli:
        return cli.strip()
    env = os.environ.get("ORIGINQ_TOKEN")
    if env:
        return env.strip()
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE) as f:
            return f.read().strip()
    raise SystemExit("no token: pass --token, set $ORIGINQ_TOKEN, or create "
                     f"{TOKEN_FILE}")


# ----------------------------------------------------------------------
# gate list -> pyqpanda3 QProg
# ----------------------------------------------------------------------
def to_qprog(gates, measured):
    """Emit a QProg from the portable gate list; measure ``measured`` onto
    classical bits 0..len-1 (c0 <- measured[0] = q2, c1 <- measured[1] = q3)."""
    from pyqpanda3.core import QProg, H, X, RX, RY, RZ, CNOT
    try:
        from pyqpanda3.core import measure as QMEASURE
    except ImportError:                                  # pragma: no cover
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
    """pyqpanda3 CPUQVM sampling -> {bitstring: count} (native key order)."""
    from pyqpanda3.core import CPUQVM
    qvm = CPUQVM()
    try:
        qvm.run(prog, shots=shots)
    except TypeError:                                    # pragma: no cover
        qvm.run(prog, shot=shots)
    res = qvm.result()
    raw = res.get_counts() if hasattr(res, "get_counts") else res
    out = {}
    for k, v in dict(raw).items():
        k = str(k).replace(" ", "")
        out[k] = out.get(k, 0) + int(v)
    return out


def _dump(path, meta, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=1,
                  default=str)
    os.replace(tmp, path)


# ----------------------------------------------------------------------
# real-chip submission (cloud plumbing reused from the QEC project)
# ----------------------------------------------------------------------
def submit_group(qc, entries, shots, token, chip_id, chunk=16,
                 job_timeout=7200, mapping=True, block=None, tag=""):
    """Submit one shot-homogeneous group of circuits; returns a counts list."""
    import qcloud_vscr_new as q
    measured = qc["manifest"]["circuit"]["measured"]
    nq = int(qc["manifest"]["circuit"]["n_qubits"])
    service = q._make_qcloud_service(token)
    try:
        backend = service.backend(chip_id)
    except TypeError:                                    # pragma: no cover
        backend = service.backend(chip_id=chip_id)
    options = q._build_options(block, mapping=mapping)
    if options is not None and block is None:
        try:
            bb = backend.best_qubit_blocks(nq)
            blocks = list(bb.qubit_blocks) if bb.qubit_blocks else []
            if blocks:
                block = [int(x) for x in blocks[0]]
                options.set_specified_block(block)
                stamp(f"pinned qubit block {block}")
        except Exception as exc:                          # noqa: BLE001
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


def main():
    ap = argparse.ArgumentParser(description="E8 QRANN hardware runner")
    ap.add_argument("--mode", default="sim", choices=("sim", "keymap", "run"))
    ap.add_argument("--circuits", default=CIRCUITS)
    ap.add_argument("--out", default=RAW)
    ap.add_argument("--chip-id", dest="chip_id", default=None)
    ap.add_argument("--token", default=None)
    ap.add_argument("--shots", type=int, default=None,
                    help="override the science/calibration shot count")
    ap.add_argument("--keymap-shots", dest="keymap_shots", type=int,
                    default=None)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--job-timeout", dest="job_timeout", type=int, default=7200)
    ap.add_argument("--no-mapping", dest="mapping", action="store_false")
    ap.add_argument("--confirm", action="store_true",
                    help="required for any mode that spends real-chip quota")
    args = ap.parse_args()

    qc = load_set(args.circuits)
    man, ents = qc["manifest"], qc["circuits"]
    shots = args.shots or man["budget"]["science"]["shots_each"]
    kshots = args.keymap_shots or man["budget"]["keymap"]["shots_each"]
    stamp(f"circuit set: {len(ents)} circuits "
          f"({man['budget']['keymap']['circuits']} keymap, "
          f"{man['budget']['calib']['circuits']} calib, "
          f"{man['budget']['science']['circuits']} science), "
          f"built {man['built_utc']}")

    if args.mode == "sim":
        results = []
        for i, c in enumerate(ents):
            sh = kshots if c["purpose"] == "keymap" else shots
            prog = to_qprog(c["gates"], man["circuit"]["measured"])
            counts = local_sample(prog, sh)
            results.append({"i": i, "purpose": c["purpose"], "fold": c["fold"],
                            "row": c.get("row"), "label": c.get("label"),
                            "index": c.get("index"), "shots": sh,
                            "counts": counts})
            if c["purpose"] == "keymap":
                stamp(f"  keymap {c['label']} -> {counts}")
        meta = {"mode": "sim", "backend": "pyqpanda3 CPUQVM (local)",
                "shots": shots, "keymap_shots": kshots}
    else:
        if not args.confirm:
            raise SystemExit("refusing to spend real-chip quota: re-run with "
                             "--confirm and --chip-id")
        if not args.chip_id:
            raise SystemExit("--chip-id is required for real-chip submission")
        token = get_token(args.token)
        src = ("--token" if args.token else
               ("$ORIGINQ_TOKEN" if os.environ.get("ORIGINQ_TOKEN")
                else TOKEN_FILE))
        stamp(f"token: {len(token)} chars from {src}")
        groups = [([c for c in ents if c["purpose"] == "keymap"], kshots,
                   "keymap")]
        if args.mode == "run":
            groups.append(([c for c in ents if c["purpose"] != "keymap"],
                           shots, "science+calib"))
        results = []
        meta = {"mode": args.mode, "backend": args.chip_id, "shots": shots,
                "keymap_shots": kshots, "mapping": bool(args.mapping)}
        for group, sh, tag in groups:
            if not group:
                continue
            idx = [ents.index(c) for c in group]
            counts = submit_group(qc, group, sh, token, args.chip_id,
                                  chunk=args.chunk,
                                  job_timeout=args.job_timeout,
                                  mapping=args.mapping, tag=tag)
            for j, cnt in zip(idx, counts):
                c = ents[j]
                results.append({"i": j, "purpose": c["purpose"],
                                "fold": c["fold"], "row": c.get("row"),
                                "label": c.get("label"),
                                "index": c.get("index"), "shots": sh,
                                "counts": cnt})
            stamp(f"{tag}: {len(counts)} circuits ({len(counts) * sh} shots)")
            _dump(args.out, meta, results)          # keep data if quota dies
    meta["submitted_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["n_results"] = len(results)
    meta["model_subset"] = man["model"]["subset_idx"]
    _dump(args.out, meta, results)
    stamp(f"wrote {args.out} ({len(results)} circuit results)")


if __name__ == "__main__":
    main()
