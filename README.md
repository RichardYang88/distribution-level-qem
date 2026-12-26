# Distribution-level quantum error mitigation — fusion proof-of-concept

Experiment code and data accompanying the manuscript *"Distribution-level
quantum error mitigation across variational model families"* (Physical Review
A). This repository is a minimal reproduction package: it contains only the
experiment scripts and result data needed to reproduce the paper's numbers.
Manuscript sources and figure/table generators are not included.

The study compares distribution-level (D-VAQEM) readout mitigation against
readout inversion, folded zero-noise extrapolation (ZNE), task-native maximum
likelihood (MLE) and decoder retraining across three variational model families
(AE-QIP, QRANN, VQ-CNNI), on exact density-matrix simulators and on a
superconducting QPU.

## Layout

| Path | Contents |
|------|----------|
| `results/` | Raw and analysed JSON for every experiment (see index below). |
| `run_fusion_poc.py` | Main fusion protocol runner (three arms, finite-shot). |
| `task_aeqip.py`, `task_qrann.py`, `task_vqcnni.py` | Per-arm adapters. |
| `fusion_lib.py` | Shared finite-shot / bootstrap / evaluation helpers. |
| `hw_build.py`, `run_hw_qrann.py`, `hw_analyze.py` | Hardware pipeline (build / submit / analyse). |
| `hw_bootstrap.py`, `hw_replicate.py` | P0 count-bootstrap and P1 multi-submission aggregation. |
| `shallow_demo.py`, `depth_scan.py`, `analyze_merged.py` | Two-qubit control and chip depth scan. |
| `exp_depth_scan.py`, `exp_hw_depth_scan.py` | QRANN-variant depth scans (simulator / hardware). |
| `scan_tvstar.py`, `qrann_ref.py` | Strength-matched family scan; verified QRANN reference model. |
| `diag_hw.py`, `p2_diagnostics.py` | Hardware mechanism and noise-family diagnostics. |
| `run_revision_sims.sh`, `results/revision/` | Multi-seed / sensitivity sweeps and revision statistics. |

## Requirements

Python 3 with `qiskit` (2.5.2), `qiskit-aer`, `numpy`, `scipy`.
Real-hardware submission scripts (`run_hw_qrann.py`, `shallow_demo.py`,
`depth_scan.py`, `exp_hw_depth_scan.py --mode submit`) additionally require
`pyqpanda3` and an OriginQ token; all `--mode sim` / analysis paths are
zero-quota. The VQ-CNNI arm loads a frozen decoder checkpoint from the companion
D-VAQEM repository (`task_vqcnni.MODEL_DIR`); the AE-QIP and QRANN adapters
likewise reference their original model code. Set those paths before
reproducing the corresponding arms.

## Reproduction

```bash
# 1. Run the fusion protocol (reference seed); --quick for a fast smoke run.
python3 run_fusion_poc.py --arms aeqip,qrann,vqcnni

# 2. Hardware pipeline (QRANN arm, Sec. V).  $PY = python of the pyqpanda3
#    environment (OriginQ token needed for real runs; sim modes are zero-quota).
python3 hw_build.py --n-calib 8 --n-test 8 --folds 1,3 --shots 1024 --dm-ref
$PY run_hw_qrann.py --mode sim --out results/hw_qrann_raw_sim.json   # pre-validation
python3 hw_analyze.py --raw results/hw_qrann_raw_sim.json --out results/hw_qrann_sim.json
$PY run_hw_qrann.py --mode keymap --chip-id <CHIP> --confirm         # real: 800-shot probe
$PY run_hw_qrann.py --mode run    --chip-id <CHIP> --confirm         # real: full 36-circuit set
python3 hw_analyze.py --raw results/hw_qrann_raw.json                # -> results/hw_qrann.json
python3 hw_bootstrap.py --B 2000 --seed 10000                        # P0 count-bootstrap
python3 hw_replicate.py --raws results/hw_rep/raw_s*.json            # P1 aggregation (archived raws)
#    fresh P1 submissions (real quota): bash results/revision/run_p1_replication.sh

# 3. Depth / structure experiments (Sec. V.B) and the family scan.
$PY shallow_demo.py --mode sim        # 2-qubit control; real: --mode run --chip-id <CHIP> --confirm
$PY depth_scan.py --mode run --confirm            # 2-qubit multi-depth chip scan (real quota)
python3 analyze_merged.py results/depth_scan_merged_raw.json results/depth_scan_ana.json
python3 exp_depth_scan.py                         # QRANN-variant simulator depth scan
python3 exp_hw_depth_scan.py --mode build         # QRANN-variant hardware ablation: build
$PY exp_hw_depth_scan.py --mode submit --chip-id <CHIP> --confirm   #   submit (real quota)
python3 exp_hw_depth_scan.py --mode analyze       #   analyze
python3 scan_tvstar.py                            # strength-matched family scan -> results/scan/

# 4. Revision statistics (zero quota; all numbers quoted in Appendix B).
bash run_revision_sims.sh                         # multi-seed + sensitivity sweeps
python3 results/revision/stats_report.py          # -> revision/sim_stats.json
python3 results/revision/dump_boot.py             # print archived P0 bootstrap CIs
python3 results/revision/gap_boot.py              # recompute ZNE-vs-none paired gap CI
python3 diag_hw.py                                # hardware mechanism diagnostics

# 5. P2 noise-family diagnostics on the current hardware run (zero quota;
#    reads results/hw_qrann_raw.json + hw_qrann_circuits.json).  Run in order:
python3 p2_diagnostics.py                            # -> revision/p2_diagnostics.json
python3 results/revision/p2_extended.py --fit --rich # -> revision/p2_extended.json
```

## Data index (`results/`)

- `fusion_poc.json` — reference-run headline results, all six configurations,
  per-method RMSE/MAE (per-row MAE included), noise settings and shot budgets.
- `fusion_poc_seed{0..3}/` — four-seed replication of the protocol.
- `scan/` — strength-matched simulator family scan (`ana_*.json`).
- `hw_qrann_raw.json` — current hardware submission (WK_C180_3, 2026-12-15,
  36 circuits, 1024 shots); `hw_qrann.json` analysed; `hw_qrann_circuits.json`
  frozen circuit package; `hw_qrann_raw_sim.json` / `hw_qrann_sim.json` zero-quota
  pipeline pre-validation (Appendix C); `hw_rep/` five-submission replication
  (WK_C180_2).
- `shallow_demo_*.json` — two-qubit positive control (WK_C180_3, depth 7,
  200 shots; Sec. V.B).
- `hw_depth_scan*.json`, `exp_depth_scan.json`, `depth_scan_*.json` — depth scans.
- `qrann_ref/` — verified QRANN reference model and equivalence checks.
- `revision/` — sensitivity sweeps (calibration size, iteration count);
  `hw_bootstrap.json` (P0 paired count-bootstrap, B=2000, seed 10000);
  `hw_replication.json` (P1); `p2_diagnostics.json` + `p2_extended.json`
  (P2 noise-family membership and extended-family fits, current WK_C180_3 run).
- `*_WKC180_2.json` — archived artifacts of the earlier 2026-10-25 WK_C180_2
  submission (`hw_qrann_raw_WKC180_2.json`, `hw_bootstrap_WKC180_2.json`,
  `p2_diagnostics_WKC180_2.json`, `p2_extended_WKC180_2.json`), kept for
  provenance; the manuscript quotes the current WK_C180_3 run.

## License

Apache License 2.0. See the manuscript Data Availability statement.