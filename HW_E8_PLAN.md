# E8 -- real-hardware experiment plan (QRANN arm)

**Status: executed.  The single-realization submission ran 2026-10-25
(`results/hw_qrann_raw.json`); the P1 repeated-submission replication ran
2026-12-09 (R=5, WK_C180_2, ~169k shots; `results/hw_rep/raw_s{0..4}.json`,
`results/revision/hw_replication.json` mode=real).  See `P1_EXECUTION_PLAN.md`
for the step/shots/command/acceptance breakdown and results.**

The E8 experiment puts the **authors' QRANN model** (the same frozen weights used
by the simulator PoC, few-shot subset chosen by `median_r2`) on a real
superconducting QPU through the OriginQ quantum cloud
(`http://qcloud.originqc.com.cn/`, pyqpanda3), replacing the simulated noise
(per-gate depolarizing + analytic readout flip) with hardware noise, and then runs
the *identical* mitigation stack on the hardware counts.

## Why the QRANN arm

* It is the only arm whose circuit is now bit-identical to a published,
  independently verified implementation (unitary diff `0.0` vs the authors'
  qiskit-1.0.2 build; model output diff `9.4e-16` vs their `EstimatorQNN`).
* It needs only **5 qubits** and measures **2 classical bits per circuit** (the
  pooled pair q2,q3 that carries the observable `2*Z_2 Z_3`).
* It has a well-defined accuracy floor: the noiseless model's RMSE on the same
  rows, so "how much of the real model's accuracy does mitigation recover on
  hardware?" is a directly answerable question.

## Pipeline (three steps, each in the environment that has what it needs)

```bash
cd /home/yqc/github/VAQEM/fusion_experiments

# 1. BUILD the circuit set (main env: qiskit 2.5.2 + qiskit-aer 0.17.2).
#    Emits a portable JSON gate list + exact Aer references + quota budget.
python3 hw_build.py --n-calib 8 --n-test 8 --folds 1,3 --shots 1024 --dm-ref

# 2. RUN.  Two ways:
#    (a) no quota -- local pyqpanda3 CPUQVM sampling of the *same* circuits
/home/yqc/github/QEC/qenv/bin/python run_hw_qrann.py --mode sim \
    --out results/hw_qrann_raw_sim.json
#    (b) real chip -- cheapest possible probe first (4 circuits x 200 shots),
#        then the full set.  BOTH need --confirm.
/home/yqc/github/QEC/qenv/bin/python run_hw_qrann.py --mode keymap \
    --chip-id WK_C180_2 --confirm
/home/yqc/github/QEC/qenv/bin/python run_hw_qrann.py --mode run \
    --chip-id WK_C180_2 --confirm

# 3. ANALYSE (main env: needs autograd via fusion_lib).
python3 hw_analyze.py --raw results/hw_qrann_raw.json      # or ..._raw_sim.json
```

## Quota budget at the current default size

| group | circuits | shots each | shots |
|---|---|---|---|
| key-map (deterministic \|00>,\|01>,\|10>,\|11> on the measured pair) | 4 | 200 | 800 |
| calibration rows (Elem_train, **excluding** the model's own training subset) x folds {1,3} | 16 | 1024 | 16 384 |
| science rows (held-out Elem_test) x folds {1,3} | 16 | 1024 | 16 384 |
| **total** | **36** | | **33 568** |

Scale with `--n-calib/--n-test/--folds/--shots`; the printed budget line in
`hw_build.py` is always the authoritative number. Circuit sizes after
transpilation to `{h,x,rx,ry,rz,cx}`: depth 38 (fold 1) to 107 (fold 3),
size 60 to 152.

## Design decisions (and why)

1. **Measure only the observable pair (q2, q3).** The paper's output
   `2*Z_2 Z_3` is a linear functional of that pair's 4-bin distribution, so
   2 classical bits per circuit carry the complete model output -- no extra
   readout cost, no information loss.
2. **The bit convention is measured, never assumed.** Four deterministic
   key-map circuits are submitted in the same job family; `hw_analyze.py`
   reads off which character position of the vendor's key string carries c0
   (q2) and which carries c1 (q3). The QEC project's hardware notes document
   that guessing this silently selects the *complement* analysis window, so it
   is derived from data every run. In the local-simulation validation the
   convention came out as `c0 -> char 1, c1 -> char 0`.
3. **Calibration rows exclude the model's own training subset**, so the
   mitigation maps are not fitted on data the frozen model memorised.
4. **Hardware counts are analysed directly** (`shots=None` in the harness):
   the counts *are* the data, so there is no second round of multinomial
   resampling on top of the device's own sampling.
5. **Server-side qubit mapping is ON by default** (`--no-mapping` plus a pinned
   block is available). If an in-job readout calibration is wanted, follow the
   QEC lesson: disable mapping *and* pin one block so every circuit of the job
   runs on the same physical qubits.
6. **Cloud plumbing is reused, not re-implemented**: `qcloud_vscr_new`'s
   `_make_qcloud_service` / `_build_options` / `_run_job` / `_wait_job`
   (which logs queue status so a long wait is a recorded fact, not a guess) /
   `_extract_counts_list`, all of which ran successfully on this account
   today. Raw counts are dumped incrementally after every chunk, so a quota
   death mid-run keeps everything already received.

## What is already validated (zero quota spent)

* `hw_build.py` produced 36 circuits from the frozen authors' weights, with
  exact Aer references per circuit (noiseless, and device-like density-matrix at
  `--p-gate 0.002 --q-read 0.02` when `--dm-ref` is passed).
* `run_hw_qrann.py --mode sim` converted every gate list to a pyqpanda3 `QProg`
  and sampled it locally: the four key-map circuits returned exactly
  `{'00':200}, {'01':200}, {'10':200}, {'11':200}` -- i.e. the conversion and
  the measurement map are correct.
* `hw_analyze.py` derived the convention, rebuilt the 4-bin distributions, and
  ran the full stack (none / linv_calib / ZNE richardson+poly1 / D-VAQEM
  linear+mlp x ce,l2,shot-aware mse / decoder retraining) on those counts:
  `TV(sampled, exact) = 0.034` (fold 1) and `0.041` (fold 3), i.e. pure
  1024-shot multinomial noise, with no conversion bias. Output:
  `results/hw_qrann_sim.json`.

## Go / no-go for the real submission

Needed from you before `--mode run` is executed:

1. **explicit confirmation** to spend real-chip quota;
2. the **chip id** to use (the QEC runs today used `WK_C180` / `WK_C180_2`;
   any device with >= 5 usable qubits works);
3. confirmation that the account has >= ~34k shots of real-chip quota
   (the token file `/home/yqc/github/QEC/.originq_token` exists and worked
   today, but quota, not the token, is the binding constraint).

Recommended sequence once confirmed: `--mode keymap` (800 shots) to re-verify
quota and the convention on the actual device, then `--mode run`.

**Executed 2026-12-09 (P1):** confirmation given (user instruction); chip
`WK_C180_2`; quota verified by the 800-shot keymap probe (|00>/|01>/|10>
200/200, |11> 192/200).  R=5 full submissions ran via
`results/revision/run_p1_replication.sh` (skip-existing + 3× retry; one transient
vendor `DbRetryConfig` Java error on s1 retried successfully).  Result: the
negative result reproduces (every mean gain < 1; ZNE paired p=0.009, mlp_l2
p=0.034), measured between-submission drift SD 0.052, MDE 0.086 at R=5; the
submissions span 18 min (one calibration window → drift SD is a lower bound).
Total ~169 440 shots.  Artifacts: `results/hw_rep/raw_s{0..4}.json`,
`results/revision/hw_replication.json` (mode=real, timestamps + window_note).

## Known risks

* **Queueing**: the QEC log records a 1000-shot probe sitting in the vendor
  queue for over an hour on 2026-10-15. `_wait_job` polls and logs; the
  incremental dump means an interrupted wait loses nothing already returned.
* **Fold-3 depth**: 107 transpiled gates on hardware may attenuate the
  observable close to zero, which weakens the ZNE extrapolation. That is a
  *result*, not a bug -- it is exactly the deep-circuit regime where the
  distribution-level D-VAQEM maps are expected to beat ZNE, and the simulator
  PoC shows the same ordering.
* **Drift between chunks**: with mapping ON, different chunks may land on
  different physical qubits. If the analysis shows chunk-dependent TV, re-run
  with `--no-mapping` and a pinned block.

## Follow-ups (separate budgets, not part of E8)

* AE-QIP arm on hardware: `GQAE_layer(4, h)` needs `h + 4 = 7` qubits for
  `h=3` (4 oracle + 3 auxiliary) and transpiles to ~35k gates including `ccx`
  -- far beyond a single-shot-friendly budget, so it would need circuit
  cutting or a smaller `h`. The platform does support mid-circuit measurement,
  which the GQAE protocol requires.
* VQ-CNNI arm on hardware: `N+1 = 5` qubits, but its decoder is trained on the
  D-VAQEM exact simulator, so the calibration set must be shipped too.

