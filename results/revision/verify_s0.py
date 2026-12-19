"""Verify submission s0 raw: A1 shot counts, A2 keymap, A4 full-stack RMSEs.

    python3 results/revision/verify_s0.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import hw_analyze as ha

p = os.path.join(ROOT, "results/hw_rep/raw_s0.json")
d = json.load(open(p))
res = d["results"]
pur = {}
for r in res:
    pur[r["purpose"]] = pur.get(r["purpose"], 0) + 1
print("n_results:", len(res), "by purpose:", pur)
bad = []
for r in res:
    if r["purpose"] == "keymap":
        continue
    s = sum(r["counts"].values())
    if r["shots"] != 1024 or abs(s - 1024) > 1:
        bad.append((r["i"], r["purpose"], r["shots"], s))
print("A1 bad shot/count entries (tol 1024+-1):", bad if bad else "NONE")
# keymap decode
circ = os.path.join(ROOT, "results/hw_qrann_circuits.json")
km = ha.derive_keymap(d, json.load(open(circ)), verbose=False)
print("A2 keymap derived OK:", km is not None)
# single-submission full-stack analyze
out = ha.analyze(p, circ,
                 os.path.join(ROOT, "results/revision/hw_rep/analyzed_s0_check.json"),
                 map_iters=400, seed=0, verbose=False)
rmse = {m: round(v["rmse"], 4) for m, v in out["results"].items()}
print("A4 s0 RMSEs:", rmse)
print("s0 noiseless floor:", round(out["noiseless_floor"]["rmse"], 5))
print("meta submitted_utc:", d["meta"].get("submitted_utc"))
print("S0_VERIFY_DONE")
