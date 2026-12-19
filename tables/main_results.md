# Main results -- all arms / configs / methods

| arm | config | noise | method | shots | rmse | rmse_std | mae | gain_vs_none | swpe_db_median |
|---|---|---|---|---|---|---|---|---|---|
| aeqip | readout_only | analytic eps=0.0, q=0.03 | none | 4096 | 0.0309 | 0.0021 | 0.0210 | 1.00 |  |
| aeqip | readout_only | analytic eps=0.0, q=0.03 | linv_known | 4096 | 0.0161 | 0.0034 | 0.0106 | 1.91 |  |
| aeqip | readout_only | analytic eps=0.0, q=0.03 | linv_calib | 4096 | 0.0162 | 0.0034 | 0.0107 | 1.91 |  |
| aeqip | readout_only | analytic eps=0.0, q=0.03 | mle_ideal | 4096 | 0.0552 | 0.0005 | 0.0335 | 0.56 |  |
| aeqip | readout_only | analytic eps=0.0, q=0.03 | mle_oracle | 4096 | 0.0047 | 0.0021 | 0.0031 | 6.63 |  |
| aeqip | readout_only | analytic eps=0.0, q=0.03 | dvaqem_linear_ce | 4096 | 0.0218 | 0.0028 | 0.0178 | 1.42 |  |
| aeqip | readout_only | analytic eps=0.0, q=0.03 | dvaqem_linear_l2 | 4096 | 0.0162 | 0.0038 | 0.0108 | 1.91 |  |
| aeqip | readout_only | analytic eps=0.0, q=0.03 | dvaqem_mlp_ce | 4096 | 0.0205 | 0.0020 | 0.0139 | 1.51 |  |
| aeqip | readout_only | analytic eps=0.0, q=0.03 | dvaqem_mlp_l2 | 4096 | 0.0259 | 0.0020 | 0.0171 | 1.19 |  |
| aeqip | readout_only | analytic eps=0.0, q=0.03 | dvaqem_linear_mse | 4096 | 0.0388 | 0.0016 | 0.0258 | 0.80 |  |
| aeqip | readout_only | analytic eps=0.0, q=0.03 | retrain_decoder | 4096 | 0.0267 | 0.0047 | 0.0217 | 1.16 |  |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | none | 4096 | 0.0683 | 0.0027 | 0.0518 | 1.00 |  |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | linv_calib | 4096 | 0.0250 | 0.0049 | 0.0155 | 2.73 |  |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | mle_ideal | 4096 | 0.1300 | 0.0005 | 0.0904 | 0.53 |  |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | mle_oracle | 4096 | 0.0237 | 0.0121 | 0.0105 | 2.89 |  |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | dvaqem_linear_ce | 4096 | 0.0512 | 0.0038 | 0.0366 | 1.33 |  |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | dvaqem_linear_l2 | 4096 | 0.0251 | 0.0048 | 0.0154 | 2.72 |  |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | dvaqem_mlp_ce | 4096 | 0.0261 | 0.0025 | 0.0179 | 2.62 |  |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | dvaqem_mlp_l2 | 4096 | 0.0239 | 0.0024 | 0.0150 | 2.86 |  |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | dvaqem_linear_mse | 4096 | 0.0382 | 0.0022 | 0.0288 | 1.79 |  |
| aeqip | depol_plus_readout | analytic eps=0.25, q=0.03 | retrain_decoder | 4096 | 0.0366 | 0.0040 | 0.0300 | 1.87 |  |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | none | 4096 | 0.0381 | 0.0023 | 0.0311 | 1.00 |  |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | linv_calib | 4096 | 0.0886 | 0.0319 | 0.0601 | 0.43 |  |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | mle_ideal | 4096 | 0.0680 | 0.0007 | 0.0534 | 0.56 |  |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | mle_oracle | 4096 | 0.0578 | 0.0013 | 0.0329 | 0.66 |  |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | dvaqem_linear_ce | 4096 | 0.0301 | 0.0024 | 0.0215 | 1.27 |  |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | dvaqem_linear_l2 | 4096 | 0.0300 | 0.0023 | 0.0208 | 1.27 |  |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | dvaqem_mlp_ce | 4096 | 0.0189 | 0.0021 | 0.0128 | 2.02 |  |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | dvaqem_mlp_l2 | 4096 | 0.0188 | 0.0024 | 0.0137 | 2.02 |  |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | dvaqem_linear_mse | 4096 | 0.0139 | 0.0039 | 0.0102 | 2.74 |  |
| aeqip | exact_dm_pgate | exact dm, p=1e-05/gate, q=0.02 | retrain_decoder | 4096 | 0.0245 | 0.0042 | 0.0202 | 1.56 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | none | 1024 | 0.4509 | 0.0133 | 0.4099 | 1.00 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | linv_known_readout | 1024 | 0.3993 | 0.0150 | 0.3659 | 1.13 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | linv_calib | 1024 | 0.1825 | 0.0365 | 0.1449 | 2.47 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | zne_richardson | 1024 | 0.2919 | 0.0324 | 0.2459 | 1.55 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | zne_poly1 | 1024 | 0.3327 | 0.0233 | 0.3112 | 1.36 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | dvaqem_linear_ce | 1024 | 0.1783 | 0.0319 | 0.1362 | 2.53 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | dvaqem_linear_l2 | 1024 | 0.1766 | 0.0324 | 0.1341 | 2.55 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | dvaqem_mlp_ce | 1024 | 0.1646 | 0.0206 | 0.1177 | 2.74 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | dvaqem_mlp_l2 | 1024 | 0.1613 | 0.0213 | 0.1158 | 2.80 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | dvaqem_linear_mse | 1024 | 0.1808 | 0.0329 | 0.1343 | 2.49 |  |
| qrann | mild | exact dm, p_gate=0.01, q_read=0.02 | retrain_decoder | 1024 | 0.1912 | 0.0369 | 0.1378 | 2.36 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | none | 1024 | 0.8610 | 0.0168 | 0.7756 | 1.00 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | linv_known_readout | 1024 | 0.8083 | 0.0212 | 0.7241 | 1.07 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | linv_calib | 1024 | 0.5216 | 0.0749 | 0.4429 | 1.65 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | zne_richardson | 1024 | 0.7026 | 0.0461 | 0.6246 | 1.23 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | zne_poly1 | 1024 | 0.8427 | 0.0206 | 0.7529 | 1.02 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | dvaqem_linear_ce | 1024 | 0.3403 | 0.0692 | 0.2735 | 2.53 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | dvaqem_linear_l2 | 1024 | 0.3376 | 0.0704 | 0.2709 | 2.55 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | dvaqem_mlp_ce | 1024 | 0.2575 | 0.0543 | 0.1881 | 3.34 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | dvaqem_mlp_l2 | 1024 | 0.2573 | 0.0517 | 0.1849 | 3.35 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | dvaqem_linear_mse | 1024 | 0.3192 | 0.0682 | 0.2564 | 2.70 |  |
| qrann | strong | exact dm, p_gate=0.03, q_read=0.05 | retrain_decoder | 1024 | 0.4086 | 0.0853 | 0.3385 | 2.11 |  |
| vqcnni | depol_readout | depol p=0.01, readout q=0.02 | none | 1024 | 0.5133 | 0.0432 | 0.3867 | 1.00 | -10.67 |
| vqcnni | depol_readout | depol p=0.01, readout q=0.02 | linv_known_fit | 1024 | 0.0797 | 0.0098 | 0.0668 | 6.44 | -25.20 |
| vqcnni | depol_readout | depol p=0.01, readout q=0.02 | linv_calib | 1024 | 0.0643 | 0.0052 | 0.0510 | 7.98 | -27.62 |
| vqcnni | depol_readout | depol p=0.01, readout q=0.02 | zne_richardson | 1024 | 0.1758 | 0.0260 | 0.1344 | 2.92 | -20.40 |
| vqcnni | depol_readout | depol p=0.01, readout q=0.02 | dvaqem_linear_ce | 1024 | 0.0715 | 0.0106 | 0.0592 | 7.18 | -25.64 |
| vqcnni | depol_readout | depol p=0.01, readout q=0.02 | dvaqem_mlp_ce | 1024 | 0.0664 | 0.0086 | 0.0544 | 7.73 | -26.79 |
| vqcnni | depol_readout | depol p=0.01, readout q=0.02 | dvaqem_linear_mse | 1024 | 0.0640 | 0.0051 | 0.0508 | 8.02 | -27.59 |
| vqcnni | depol_readout | depol p=0.01, readout q=0.02 | retrain_decoder | 1024 | 0.0608 | 0.0061 | 0.0499 | 8.44 | -27.65 |
