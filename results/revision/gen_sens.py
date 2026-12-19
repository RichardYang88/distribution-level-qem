"""Regenerate the tab:sens sensitivity rows + sign-flip audit from sim_stats.json.

    python3 results/revision/gen_sens.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = json.load(open(os.path.join(ROOT, "results/revision/sim_stats.json")))
sens = d["sensitivity"]
configs = ["qrann/mild", "qrann/strong", "aeqip/readout_only",
           "aeqip/depol_plus_readout", "aeqip/exact_dm_pgate", "vqcnni/depol_readout"]
labels = {"qrann/mild": "QRANN mild", "qrann/strong": "QRANN strong",
          "aeqip/readout_only": "AE-QIP readout-only",
          "aeqip/depol_plus_readout": "AE-QIP depol+readout",
          "aeqip/exact_dm_pgate": "AE-QIP exact-dm",
          "vqcnni/depol_readout": "VQ-CNNI depol+readout"}
iters = ["iters200", "iters400", "iters800"]
calib = ["calib9", "calib17", "calib25"]
passes = iters + calib

print("== best-map gain table (rows=config, cols=iters200/400/800,calib9/17/25) ==")
allbm, allrt = [], []
for c in configs:
    row = [labels[c]]
    for p in passes:
        g = sens[p][c]["best_gain"]
        allbm.append(g)
        row.append(f"{g:.2f}")
    print(" & ".join(row) + r" \\")
print()
print("== retrain gain table ==")
for c in configs:
    row = [labels[c]]
    for p in passes:
        g = sens[p][c]["retrain_gain"]
        if g is not None:
            allrt.append(g)
        row.append(f"{g:.2f}" if g is not None else "--")
    print(" & ".join(row) + r" \\")

print()
print(f"best-map: n={len(allbm)} min={min(allbm):.3f} max={max(allbm):.3f} "
      f"all>1={all(g>1 for g in allbm)} n<=1={sum(g<=1 for g in allbm)}")
print(f"retrain:  n={len(allrt)} min={min(allrt):.3f} max={max(allrt):.3f} "
      f"all>1={all(g>1 for g in allrt)} n<=1={sum(g<=1 for g in allrt)}")
# per-pass best-map min/max
for p in passes:
    gs = [sens[p][c]["best_gain"] for c in configs]
    print(f"  {p}: best-map range [{min(gs):.2f},{max(gs):.2f}]")