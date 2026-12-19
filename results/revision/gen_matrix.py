"""Regenerate the app:matrix long-table rows from the seed-0 artifact.

    python3 results/revision/gen_matrix.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
n = json.load(open(os.path.join(ROOT, 'results/revision/fusion_poc_seed0.json')))
disp = {'readout_only': 'aeqip readout\\_only',
        'depol_plus_readout': 'aeqip depol+readout',
        'exact_dm_pgate': 'aeqip exact\\_dm'}
order = ['none', 'linv_known', 'linv_calib', 'mle_ideal', 'mle_oracle',
         'dvaqem_linear_ce', 'dvaqem_linear_l2', 'dvaqem_mlp_ce',
         'dvaqem_mlp_l2', 'dvaqem_linear_mse', 'retrain_decoder']
bs = '\\\\'
for cfg in ['readout_only', 'depol_plus_readout', 'exact_dm_pgate']:
    res = n['aeqip']['configs'][cfg]['results']
    none = res['none']['rmse']
    for m in order:
        if m not in res:
            continue
        r = res[m]
        g = none / r['rmse']
        sd = r.get('rmse_std', 0.0)
        mm = m.replace('_', '\\_')
        print(f"{disp[cfg]} & {mm} & {r['rmse']:.4f}\\,({sd:.4f}) & {g:.2f} {bs}")