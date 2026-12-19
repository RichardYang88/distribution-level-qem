# Summary -- none vs best mitigation per config

| arm | config | noise | shots | n_trials | rmse_none | best_method | rmse_best | gain_best |
|---|---|---|---|---|---|---|---|---|
| aeqip | readout_only | analytic eps=0.0, q=0.03 | 4096 | 8 | 0.0309 | mle_oracle | 0.0047 | 6.63 |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | 4096 | 8 | 0.0683 | mle_oracle | 0.0237 | 2.89 |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | 4096 | 8 | 0.0381 | dvaqem_linear_mse | 0.0139 | 2.74 |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | 1024 | 8 | 0.4509 | dvaqem_mlp_l2 | 0.1613 | 2.80 |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | 1024 | 8 | 0.8610 | dvaqem_mlp_l2 | 0.2573 | 3.35 |
| vqcnni | depol_readout | depol p=0.01, readout q=0.02 | 1024 | 8 | 0.5133 | retrain_decoder | 0.0608 | 8.44 |
