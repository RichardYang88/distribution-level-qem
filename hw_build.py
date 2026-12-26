"""
hw_build.py -- build the real-hardware circuit set (E8) for the QRANN arm.

The submission step has to run inside the pyqpanda3 environment
(``/home/yqc/github/QEC/qenv``, which has no ``autograd``), while the circuit
must be built by exactly the same qiskit code path as the simulator PoC.  This
script therefore emits a portable, environment-independent JSON gate list:

    results/hw_qrann_circuits.json

Contents per circuit: ``purpose`` ('keymap' | 'calib' | 'science'), ``fold``,
``row`` (dataset index), the 4-dim composition features, the true standardized
property label, the gate list in the basis {h,x,rx,ry,rz,cx} with explicit
measurement map (q2->c0, q3->c1: the pair carrying the paper's observable
2*Z_2 Z_3), and the exact Aer reference distribution (noiseless and, if
requested, with a device-like depolarizing model) for later hardware-vs-exact
comparison.

Usage (main environment):
    python3 hw_build.py                       # plan + build, no submission
    python3 hw_build.py --n-calib 8 --n-test 8 --folds 1,3
    python3 hw_build.py --dm-ref              # also add exact-dm references
"""

import argparse
import json
import os
import time

import numpy as np

import fusion_lib as fl
import qrann_ref as qr
import task_qrann as tq

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "hw_qrann_circuits.json")
HW_BASIS = ["h", "x", "rx", "ry", "rz", "cx"]


def gate_list(qc):
    """Bound+transpiled qiskit circuit -> portable gate list (no save instrs)."""
    gates = []
    for inst in qc.data:
        name = inst.operation.name
        if name in ("barrier", "measure"):
            continue
        qs = [qc.find_bit(q).index for q in inst.qubits]
        ps = [float(p) for p in inst.operation.params]
        if name not in HW_BASIS:
            raise ValueError(f"gate '{name}' outside the hardware basis "
                             f"{HW_BASIS}; transpile again")
        gates.append({"g": name, "q": qs, "p": ps})
    return gates


def build_circuit_qiskit(X_row, W, fold=1, measure=True):
    """The authors' QRANN circuit for one sample, bound, folded, measured on
    the observable pair (q2->c0, q3->c1)."""
    from qiskit import QuantumCircuit
    full, ip, wp = qr.build_full_circuit()
    d = {p: float(v) for p, v in zip(ip, np.asarray(X_row, dtype=float))}
    d.update({p: float(v) for p, v in zip(wp, np.asarray(W, dtype=float))})
    body = full.assign_parameters(d)
    for _ in range((int(fold) - 1) // 2):
        body = body.compose(body.inverse()).compose(body)
    qc = QuantumCircuit(qr.NQ, 2)
    qc.compose(body, inplace=True)
    if measure:
        qc.measure(qr.MEASURED[0], 0)
        qc.measure(qr.MEASURED[1], 1)
    return qc


def transpiled(X_row, W, fold=1):
    from qiskit import transpile
    qc = build_circuit_qiskit(X_row, W, fold=fold)
    return transpile(qc, basis_gates=HW_BASIS + ["measure"],
                     optimization_level=1)


def keymap_circuits():
    """Deterministic probes that fix the vendor's bit-string convention.

    Four circuits whose exact outcome is known: |00>, |01>, |10>, |11> on the
    measured pair (q2,q3).  The returned keys tell us which classical bit is
    the most/least significant one -- the QEC hardware notes document that
    guessing this silently selects the wrong analysis window, so it is measured,
    never assumed.
    """
    from qiskit import QuantumCircuit, transpile
    out = []
    for b3, b2 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        qc = QuantumCircuit(qr.NQ, 2)
        if b2:
            qc.x(qr.MEASURED[0])
        if b3:
            qc.x(qr.MEASURED[1])
        qc.measure(qr.MEASURED[0], 0)
        qc.measure(qr.MEASURED[1], 1)
        qt = transpile(qc, basis_gates=HW_BASIS + ["measure"],
                       optimization_level=1)
        out.append({"purpose": "keymap", "label": f"{b3}{b2}",
                    "expect_bin": int(b2 + 2 * b3),
                    "fold": 1, "row": None, "features": None, "y": None,
                    "gates": gate_list(qt),
                    "depth": int(qt.depth()), "size": int(qt.size())})
    return out


def main():
    ap = argparse.ArgumentParser(description="build the E8 hardware circuit set")
    ap.add_argument("--n-calib", dest="n_calib", type=int, default=8)
    ap.add_argument("--n-test", dest="n_test", type=int, default=8)
    ap.add_argument("--folds", default="1,3")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--keymap-shots", dest="keymap_shots", type=int,
                    default=200)
    ap.add_argument("--pick", default="median_r2")
    ap.add_argument("--dm-ref", dest="dm_ref", action="store_true",
                    help="also add exact density-matrix references at --p-gate")
    ap.add_argument("--p-gate", dest="p_gate", type=float, default=0.002,
                    help="device-like per-gate depolarizing for the dm reference")
    ap.add_argument("--q-read", dest="q_read", type=float, default=0.02,
                    help="device-like readout flip for the dm reference")
    ap.add_argument("--chip-id", dest="chip_id", default=None,
                    help="recorded in the manifest (submission uses it too)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    folds = tuple(int(f) for f in args.folds.split(",") if f.strip())

    fl.stamp("loading the frozen QRANN model (authors' weights, cached)")
    model = tq.load_model(criterion=args.pick)
    W = model["weights"]
    pr = tq.select_probes(args.n_calib, args.n_test, model["trained_rows"])
    fl.stamp(f"probes: {len(pr['Prop_cal'])} calibration rows "
             f"(Elem_train, outside the model's own subset {model['subset_idx'] + 1})"
             f" + {len(pr['Prop_test'])} held-out test rows (Elem_test)")

    circuits = keymap_circuits()
    for purpose, Xe, ye, rows in (("calib", pr["Elem_cal"], pr["Prop_cal"],
                                   pr["idx_cal"]),
                                  ("science", pr["Elem_test"], pr["Prop_test"],
                                   pr["idx_test"])):
        for i in range(len(ye)):
            for f in folds:
                qt = transpiled(Xe[i], W, fold=f)
                ent = {"purpose": purpose, "fold": int(f),
                       "row": int(rows[i]), "index": int(i),
                       "features": [float(v) for v in Xe[i]],
                       "y": float(ye[i]),
                       "gates": gate_list(qt),
                       "depth": int(qt.depth()), "size": int(qt.size()),
                       "p_exact": [float(v) for v in
                                   qr.probs_batch(Xe[i:i + 1], W)[0]]}
                if args.dm_ref:
                    ent["p_dm_ref"] = [float(v) for v in qr.probs_batch(
                        Xe[i:i + 1], W, p_gate=args.p_gate, q=args.q_read,
                        fold=f)[0]]
                circuits.append(ent)

    n_science = sum(1 for c in circuits if c["purpose"] == "science")
    n_calib = sum(1 for c in circuits if c["purpose"] == "calib")
    budget = {
        "keymap": {"circuits": len(circuits) - n_science - n_calib,
                   "shots_each": args.keymap_shots,
                   "total_shots": (len(circuits) - n_science - n_calib)
                                  * args.keymap_shots},
        "calib": {"circuits": n_calib, "shots_each": args.shots,
                  "total_shots": n_calib * args.shots},
        "science": {"circuits": n_science, "shots_each": args.shots,
                    "total_shots": n_science * args.shots},
    }
    budget["total_shots"] = sum(v["total_shots"] for v in budget.values())
    manifest = {
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": "qrann", "arm": "E8 real-hardware QRANN regression",
        "model": {"subset_idx": model["subset_idx"],
                  "criterion": model["criterion"],
                  "n_subsets": model["n_subsets"],
                  "trained_rows": list(model["trained_rows"]),
                  "noiseless_test": model["noiseless"],
                  "weights": [float(v) for v in W]},
        "circuit": {"n_qubits": qr.NQ, "measured": qr.MEASURED,
                    "measure_map": {str(q): i for i, q in
                                    enumerate(qr.MEASURED)},
                    "basis": HW_BASIS, "folds": list(folds),
                    "observable": "2*Z_2 Z_3 == 4-bin parity functional"},
        "chip_id": args.chip_id,
        "budget": budget,
        "dm_ref": {"enabled": bool(args.dm_ref), "p_gate": args.p_gate,
                   "q_read": args.q_read},
        "n_circuits": len(circuits),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"manifest": manifest, "circuits": circuits}, f, indent=1)
    fl.stamp(f"wrote {args.out}: {len(circuits)} circuits")
    fl.stamp(f"quota budget: keymap {budget['keymap']['circuits']} x "
             f"{args.keymap_shots} shots; calib {n_calib} x {args.shots}; "
             f"science {n_science} x {args.shots} -> "
             f"TOTAL {budget['total_shots']} shots")
    d = [c["depth"] for c in circuits if c["purpose"] != "keymap"]
    s = [c["size"] for c in circuits if c["purpose"] != "keymap"]
    fl.stamp(f"transpiled depth min/max = {min(d)}/{max(d)}, "
             f"size min/max = {min(s)}/{max(s)} (basis {HW_BASIS})")
    return manifest


if __name__ == "__main__":
    main()
