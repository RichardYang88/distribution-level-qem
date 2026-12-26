import json
import os
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'hw_bootstrap.json')))
print('B=', d['meta']['B'])
for k, v in d['summary'].items():
    print(f"{k:<22} {v['point']:.4f} [{v['ci95'][0]:.4f},{v['ci95'][1]:.4f}]")
print('GAINS:')
for k, v in d['gain_vs_none'].items():
    print(f"{k:<22} {v['point']:.3f} [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] P(g>=1)={v['p_boot_ge1']:.3f}")