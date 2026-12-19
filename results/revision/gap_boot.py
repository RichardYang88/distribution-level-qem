"""Paired bootstrap of the ZNE-vs-none hardware RMSE gap (P0 supplement).

Reproduces the within-submission gap CI quoted in app:stats: B=2000, seed 10000,
full-stack refit per replicate (hw_bootstrap.one_rep).  Run from anywhere:
    python3 results/revision/gap_boot.py
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import hw_bootstrap as hb

B = 2000
SEED = 10000
hb._init()
with Pool(8, initializer=hb._init) as pool:
    reps = pool.map(hb.one_rep, [SEED + b for b in range(B)], chunksize=4)
none = np.array([r['none'] for r in reps])
zne = np.array([r['zne_richardson'] for r in reps])
gap = none - zne   # negative: zne worse than none
lo, hi = np.percentile(gap, [2.5, 97.5])
print(f'observed gap (point) = {hb.one_rep(None)["none"] - hb.one_rep(None)["zne_richardson"]:.4f}')
print(f'paired RMSE gap: boot_mean={gap.mean():.4f} SD={gap.std(ddof=1):.4f}')
print(f'percentile CI95 = [{lo:.4f}, {hi:.4f}]  width={hi-lo:.4f}')
print(f'|gap| mean={np.abs(gap).mean():.4f}')