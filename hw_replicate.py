"""
hw_replicate.py -- P1 repeated-submission hardware replication (QRANN arm).

The count-bootstrap of hw_bootstrap.py (P0) bounds shot noise and
calibration-fit variability within ONE submission, but not device drift
BETWEEN submissions.  This script implements the repeated-submission protocol
of the paper: the identical 36-circuit package is submitted R >= 5 times in
different device calibration windows, each submission is analyzed independently
(full mitigation stack refit per submission), and the method ordering is tested
on the R per-submission RMSEs with a paired test across submissions, so drift
becomes a measured variance component.

Two modes
---------
* real (default): consume R raw-count JSON files, one per independent device
  submission, produced by ``run_hw_qrann.py --mode run`` in different windows:
      python3 hw_replicate.py --raws results/hw_rep/raw_s*.json
  Producing these raws spends device quota; the paper's R=5 replication raws
  are archived in results/hw_rep/raw_s{0..4}.json (WK_C180_2, 2026-12-09).
* --dry-run R: zero-quota validation of the aggregation / test / power code.
  Synthesizes R pseudo-submissions by multinomial-resampling the single
  existing raw file at the observed shot budget.  This captures shot noise
  ONLY (between-submission SD collapses to the shot-noise scale); it does NOT
  measure device drift.  The output is flagged ``mode=dry_run`` so it can never
  be mistaken for a real replication.

Output: results/revision/hw_replication.json
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy import stats

import fusion_lib as fl
import hw_analyze as ha

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "hw_qrann_raw.json")
CIRC = os.path.join(HERE, "results", "hw_qrann_circuits.json")
OUT = os.path.join(HERE, "results", "revision", "hw_replication.json")


def _resample_raw(raw, rng):
    """Multinomial-resample every circuit's counts at its observed shot budget."""
    out = json.loads(json.dumps(raw))  # deep copy
    for r in out["results"]:
        counts = r.get("counts")
        if not counts:
            continue
        keys = list(counts.keys())
        n = np.array([counts[k] for k in keys], dtype=float)
        total = int(n.sum())
        if total <= 0:
            continue
        draw = rng.multinomial(total, n / n.sum())
        r["counts"] = {k: int(v) for k, v in zip(keys, draw) if v > 0}
    out.setdefault("meta", {})["replication_resampled"] = True
    return out


def _mde(sd_between, R, alpha=0.05, power=0.80):
    """Min detectable mean gap, one-sample t, two-sided alpha, given power."""
    df = R - 1
    t_a = stats.t.ppf(1 - alpha / 2, df)
    t_b = stats.t.ppf(power, df)
    return float((t_a + t_b) * sd_between / np.sqrt(R))


def main():
    ap = argparse.ArgumentParser(description="P1 repeated-submission replication")
    ap.add_argument("--raws", nargs="*", default=None,
                    help="raw-count JSON files, one per device submission")
    ap.add_argument("--glob", default=None, help="glob for raw files")
    ap.add_argument("--circuits", default=CIRC)
    ap.add_argument("--dry-run", dest="dry_run", type=int, default=0,
                    help="synthesize R pseudo-submissions (shot noise only)")
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--drift-sd", dest="drift_sd", type=float, default=0.03,
                    help="conservative between-submission SD for the power calc")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    workdir = os.path.join(os.path.dirname(args.out), "hw_rep")
    os.makedirs(workdir, exist_ok=True)

    if args.dry_run > 0:
        mode = "dry_run"
        base = json.load(open(RAW))
        rng = np.random.default_rng(args.seed)
        raw_paths = []
        for k in range(args.dry_run):
            p = os.path.join(workdir, f"raw_dryrun_s{k}.json")
            with open(p, "w") as f:
                json.dump(_resample_raw(base, rng), f)
            raw_paths.append(p)
        fl.stamp(f"dry-run: synthesized {args.dry_run} pseudo-submissions "
                 f"(shot noise only, NOT device drift)")
    else:
        mode = "real"
        raw_paths = args.raws or (sorted(glob.glob(args.glob)) if args.glob else [])
        if len(raw_paths) < 2:
            raise SystemExit("need >= 2 submission raw files (--raws/--glob); "
                             "real replication is pending machine quota -- use "
                             "--dry-run R to validate the pipeline without quota")

    R = len(raw_paths)
    per_sub = []
    stamps = []
    for k, rp in enumerate(raw_paths):
        outp = os.path.join(workdir, f"analyzed_s{k}.json")
        res = ha.analyze(rp, args.circuits, outp, map_iters=400, seed=0,
                         verbose=False)
        rmse = {m: float(v["rmse"]) for m, v in res["results"].items()}
        ts = json.load(open(rp)).get("meta", {}).get("submitted_utc")
        stamps.append(ts)
        per_sub.append({"raw": os.path.basename(rp), "submitted_utc": ts,
                        "rmse": rmse,
                        "floor": float(res["noiseless_floor"]["rmse"])})
        fl.stamp(f"submission {k}: none={rmse['none']:.4f} "
                 f"zne={rmse.get('zne_richardson', float('nan')):.4f}")

    methods = sorted(set().union(*(set(s["rmse"]) for s in per_sub)))
    none = np.array([s["rmse"]["none"] for s in per_sub])
    agg = {}
    for m in methods:
        vals = np.array([s["rmse"].get(m, np.nan) for s in per_sub])
        ok = ~np.isnan(vals)
        gains = none[ok] / vals[ok]
        entry = {"rmse_per_submission": vals.tolist(),
                 "rmse_mean": float(np.nanmean(vals)),
                 "rmse_sd_between": float(np.nanstd(vals, ddof=1)) if ok.sum() > 1 else 0.0,
                 "gain_mean": float(gains.mean()),
                 "gain_sd_between": float(gains.std(ddof=1)) if len(gains) > 1 else 0.0}
        if m != "none" and ok.sum() > 1:
            diff = none[ok] - vals[ok]   # >0 means mitigator beats none
            entry["paired_t_p"] = float(stats.ttest_1samp(diff, 0.0).pvalue)
            entry["mean_rmse_reduction"] = float(diff.mean())
        agg[m] = entry

    gap = np.array([s["rmse"]["none"] - s["rmse"]["zne_richardson"]
                    for s in per_sub if "zne_richardson" in s["rmse"]])
    gap_sd = float(gap.std(ddof=1)) if len(gap) > 1 else 0.0
    gap_mean = float(gap.mean()) if len(gap) else 0.0
    sd_power = max(args.drift_sd, gap_sd)
    power = {"R": R, "gap_mean": gap_mean,
             "gap_sd_between_measured": gap_sd,
             "drift_sd_assumed": args.drift_sd, "sd_used_for_power": sd_power,
             "mde_80pct_alpha005": _mde(sd_power, R),
             "mde_at_measured_sd": _mde(gap_sd, R) if gap_sd > 0 else None}

    # window span (real mode): independent queue jobs; if within one device
    # calibration window the between-submission SD is a lower bound on drift.
    span_min, window_note = None, ""
    if mode == "real":
        import datetime
        dts = []
        for ts in stamps:
            if ts:
                try:
                    dts.append(datetime.datetime.fromisoformat(
                        ts.replace("Z", "+00:00")))
                except ValueError:
                    pass
        if len(dts) > 1:
            span_min = round((max(dts) - min(dts)).total_seconds() / 60.0, 1)
            window_note = (
                f"{R} independent submissions spanning {span_min} min "
                f"({min(stamps)} .. {max(stamps)}); likely within one device "
                "calibration window, so the measured between-submission SD "
                "captures run-to-run variability and is a LOWER BOUND on full "
                "calibration drift.")
    out = {"meta": {"mode": mode, "R": R, "seed": args.seed,
                    "circuits": os.path.basename(args.circuits),
                    "submission_timestamps_utc": stamps,
                    "span_minutes": span_min,
                    "note": ("real repeated-submission replication" if mode == "real"
                             else "DRY RUN: shot-noise resampling of one submission; "
                                  "between-submission SD is the shot-noise scale, "
                                  "NOT device drift -- real replication pending quota"),
                    "window_note": window_note,
                    "protocol": "identical 36-circuit package resubmitted R>=5 times "
                                "as independent queue jobs; full stack refit "
                                "per submission; paired one-sample t-test across "
                                "submissions on per-method RMSE vs none"},
           "per_submission": per_sub, "methods": agg, "zne_gap_power": power}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    fl.stamp(f"wrote {args.out} (mode={mode}, R={R})")
    print(f"\n== ZNE-vs-none gap: mean={gap_mean:.4f} "
          f"between-submission SD={gap_sd:.4f} ==")
    print(f"== MDE(80% power, alpha=0.05): assumed-drift SD {sd_power:.3f} "
          f"-> {power['mde_80pct_alpha005']:.4f}; "
          f"measured SD {gap_sd:.4f} -> {power['mde_at_measured_sd']} ==")
    for m in ("none", "linv_calib", "zne_richardson", "dvaqem_mlp_l2", "retrain_decoder"):
        if m in agg:
            a = agg[m]
            print(f"{m:<22} gain {a['gain_mean']:.3f} "
                  f"(between-sub SD {a['gain_sd_between']:.3f}) "
                  f"p={a.get('paired_t_p', float('nan')):.3f}")


if __name__ == "__main__":
    main()
