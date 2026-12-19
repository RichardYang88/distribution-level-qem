"""
run_fusion_poc.py -- proof-of-concept runner for the D-VAQEM x QRANN x
AE-QIP fusion study.

For each arm the same protocol is executed:

  1. a frozen *noiseless* decoder is trained once (task-specific target);
  2. noisy calibration + test distributions are generated (analytic kernels
     for AE-QIP, exact Aer density-matrix simulation for QRANN, D-VAQEM's own
     exact simulator for VQ-CNNI);
  3. every mitigation method -- none, readout inversion (known / calibrated),
     ZNE (folded arms), D-VAQEM maps (linear / mlp, ce / l2 / shot-aware mse),
     decoder retraining, and the task-native MLE baselines (AE-QIP) -- is
     evaluated under multinomial finite-shot sampling and reported as
     RMSE / MAE on a held-out, half-offset probe grid.

Usage:
    python3 run_fusion_poc.py --arms aeqip,qrann,vqcnni [--quick]
Results are written to results/fusion_poc.json.
"""

import argparse
import json
import time

import numpy as np

import fusion_lib as fl
import vaqem_lib as vl
import vaqem_methods as vm
import task_aeqip as ta
import task_qrann as tq
import task_vqcnni as tv


# ----------------------------------------------------------------------
# shared evaluation helpers
# ----------------------------------------------------------------------
def _e(v):
    """Format an equivalence-check magnitude (None -> 'n/a')."""
    return "n/a" if v is None else f"{float(v):.1e}"


def eval_mle(P_rows, truth, mle_fn, shots=None, n_trials=8, seed=0):
    """Finite-shot evaluation of a direct probe estimator (AE-QIP MLE)."""
    rng = np.random.RandomState(seed)
    P_rows = np.asarray(P_rows, dtype=float)
    errs, maes, preds = [], [], []
    for _ in range(max(1, n_trials)):
        Y = P_rows if not shots else vm.sample_dist(P_rows, shots, rng)
        p = np.asarray(mle_fn(Y), dtype=float)
        preds.append(p)
        errs.append(float(np.sqrt(np.mean((p - truth) ** 2))))
        maes.append(float(np.mean(np.abs(p - truth))))
    return {"rmse": float(np.mean(errs)), "rmse_std": float(np.std(errs)),
            "mae": float(np.mean(maes)), "method": "mle",
            "shots": shots, "n_trials": int(n_trials),
            "rmse_trials": list(errs),
            "pred": np.mean(np.stack(preds), axis=0)}


def eval_zne_generic(pm_test_by_fold, truth, decoder, kind="richardson",
                     degree=1, shots=1024, n_trials=8, seed=0):
    """Finite-shot distribution-level ZNE: all folds sampled per trial."""
    rng = np.random.RandomState(seed)
    folds = sorted(pm_test_by_fold)
    errs, preds = [], []
    for _ in range(max(1, n_trials)):
        Y = {f: (np.asarray(pm_test_by_fold[f], dtype=float) if not shots
                 else vm.sample_dist(pm_test_by_fold[f], shots, rng))
             for f in folds}
        Z, _ = vm.zne_extrapolate(Y, kind=kind, degree=degree)
        p = fl.dec_predict(decoder, vm._renorm(Z))
        errs.append(float(np.sqrt(np.mean((p - truth) ** 2))))
        preds.append(p)
    return {"rmse": float(np.mean(errs)),
            "rmse_std": float(np.std(errs)),
            "mae": float(np.mean(np.abs(np.mean(preds, 0) - truth))),
            "method": f"zne_{kind}", "shots": shots,
            "n_trials": int(n_trials), "rmse_trials": list(errs),
            "pred": np.mean(preds, axis=0)}


def add_dvaqem_maps(results, data, probes, P_test, truth, decoder, shots,
                    n_trials, seed, kinds=("linear", "mlp"),
                    losses=("ce", "l2"), iters=400, lam_mse=1.0):
    """Train + evaluate the transferred D-VAQEM maps (ce/l2 and shot-aware
    mse warm-started from l2, exactly as in run_experiments.py)."""
    psi_l2_lin = None
    for kind in kinds:
        for loss in losses:
            mp, psi, info = fl.train_task_map(data, kind, probes, loss=loss,
                                              iters=iters, decoder=decoder,
                                              seed=seed)
            if kind == "linear" and loss == "l2":
                psi_l2_lin = psi
            res = fl.eval_task(P_test, truth, decoder,
                               fl.mitigator_learned_task(mp, psi),
                               shots=shots, n_trials=n_trials, seed=seed)
            res["n_map_params"] = info["n_params"]
            results[f"dvaqem_{kind}_{loss}"] = res
    # shot-aware MSE fine-tune of the linear map (D-VAQEM's 'mse' objective)
    mp, psi, info = fl.train_task_map(data, "linear", probes, loss="mse",
                                      iters=iters, shots=shots, lam=lam_mse,
                                      decoder=decoder, seed=seed,
                                      psi0=psi_l2_lin)
    res = fl.eval_task(P_test, truth, decoder,
                       fl.mitigator_learned_task(mp, psi),
                       shots=shots, n_trials=n_trials, seed=seed)
    res["n_map_params"] = info["n_params"]
    results["dvaqem_linear_mse"] = res
    return results


def add_retrain(results, data, probes, P_test, truth, decoder, shots,
                n_trials, seed):
    dec_rt = fl.retrain_task_decoder(data, decoder, probes, seed=seed)
    res = fl.eval_task(P_test, truth, dec_rt, None, shots=shots,
                       n_trials=n_trials, seed=seed)
    res["method"] = "retrain_decoder"
    res["retrain_train_rmse"] = dec_rt["train_rmse"]
    results["retrain_decoder"] = res
    return results


def print_table(title, results):
    fl.stamp(title)
    print(f"  {'method':<24}{'RMSE':>10}{'+-std':>9}{'MAE':>10}")
    for name, r in results.items():
        print(f"  {name:<24}{r['rmse']:>10.4f}{r.get('rmse_std', 0.0):>9.4f}"
              f"{r.get('mae', float('nan')):>10.4f}")



# ----------------------------------------------------------------------
# arm 1: AE-QIP inner-product readout (analytic kernels + dm validation)
# ----------------------------------------------------------------------
def run_aeqip(args):
    h = args.h
    shots, n_trials = args.shots_aeqip, args.trials
    fl.stamp(f"AE-QIP arm: h={h} (K={2 ** h}), shots={shots}, "
             f"trials={n_trials}")
    s_cal = ta.s_probe_grid(args.n_calib)
    s_test = ta.s_probe_grid(args.n_test, offset=True)
    dec = ta.build_decoder(h, n_train=args.dec_train, verbose=False)
    fl.stamp(f"frozen decoder trained (noiseless train RMSE "
             f"{dec['train_rmse']:.4f})")
    g1, g2, g3 = ta.dm_gate_count(h)
    out = {"task": "aeqip", "h": h, "K": 2 ** h,
           "gate_counts": {"g1": int(g1), "g2": int(g2), "g3": int(g3)},
           "G_gates": int(g1 + g2 + g3),
           "shots": shots, "n_trials": n_trials,
           "decoder_train_rmse": float(dec["train_rmse"]),
           "n_calib": args.n_calib, "n_test": args.n_test, "configs": {}}

    if not args.no_validate:
        fl.stamp(f"validating eps surrogate: fit eps at s=0.5 from exact dm "
                 f"(p_gate={args.aeqip_p_gate:.1e}), check at s=0.2, 0.95")
        ver = ta.validate_eps_model(h, args.aeqip_p_gate, s_ref=0.5,
                                    s_vals=(0.2, 0.95))
        out["eps_validation"] = [
            {"s": r["s"], "role": r["role"], "eps_fit": r["eps_fit"],
             "tv": r["tv"],
             **({"eps_pred": r["eps_pred"]} if "eps_pred" in r else {})}
            for r in ver]

    configs = [("readout_only", "analytic", 0.0, 0.03),
               ("depol_plus_readout", "analytic", 0.25, 0.03)]
    if not args.no_dm_config:
        configs.append(("exact_dm_pgate", "dm", args.aeqip_p_gate,
                        args.aeqip_dm_q))
    for name, mode, a, b in configs:
        if mode == "analytic":
            eps, q, tag = a, b, f"eps={a} q={b}"
            data = ta.build_case(s_cal, s_test, h, eps, q)
        else:
            eps, q = None, b
            tag = f"p_gate={a:.1e} q={b}"
            fl.stamp(f"building exact-dm data ({tag}) -- ~4 s/probe x "
                     f"{args.n_calib + args.n_test} probes")
            data = ta.build_case_dm(s_cal, s_test, h, a, b)
            fl.stamp("exact-dm data built")
        truth = data["test_probes"]
        P_test = data["pm_test_noisy"][1]
        results = {}
        results["none"] = fl.eval_task(P_test, truth, dec, None,
                                       shots=shots, n_trials=n_trials,
                                       seed=args.seed)
        if q > 0 and eps == 0.0:
            Kc = fl.readout_confusion(h, q)
            results["linv_known"] = fl.eval_task(
                P_test, truth, dec, fl.mitigator_linv_known(Kc),
                shots=shots, n_trials=n_trials, seed=args.seed)
        results["linv_calib"] = fl.eval_task(
            P_test, truth, dec,
            fl.mitigator_linv_calib(data["pm_noisy"][1], data["pm_clean"]),
            shots=shots, n_trials=n_trials, seed=args.seed)
        results["mle_ideal"] = eval_mle(
            P_test, truth, lambda Y: ta.mle_s(Y, h, 0.0, 0.0),
            shots=shots, n_trials=n_trials, seed=args.seed)
        eps_or = eps
        if eps_or is None:                      # dm arm: fitted surrogate
            eps_or, _ = ta.fit_eps(0.5, h, a)
        results["mle_oracle"] = eval_mle(
            P_test, truth, lambda Y: ta.mle_s(Y, h, eps_or, q),
            shots=shots, n_trials=n_trials, seed=args.seed)
        add_dvaqem_maps(results, data, s_cal, P_test, truth, dec, shots,
                        n_trials, args.seed, iters=args.map_iters)
        add_retrain(results, data, s_cal, P_test, truth, dec, shots,
                    n_trials, args.seed)
        print_table(f"AE-QIP [{name}] {tag} -- RMSE(s), S={shots}", results)
        cfg = {"mode": mode, "eps": eps, "q": q,
               "p_gate": (a if mode == "dm" else None)}
        if mode == "dm":
            cfg["eps_fit_dm"] = float(eps_or)
            cfg["eps_pred"] = ta.eps_predictions(g1, g2, g3, a)
        cfg["results"] = {k: {kk: vv for kk, vv in v.items() if kk != "pred"}
                          for k, v in results.items()}
        out["configs"][name] = cfg
    return out


# ----------------------------------------------------------------------
# arm 2: QRANN alloy-property regression (authors' model, exact Aer dm)
# ----------------------------------------------------------------------
def run_qrann(args):
    shots, n_trials = args.shots_qrann, args.trials
    fl.stamp(f"QRANN arm (authors' model: 5 qubits, K=4 on the pooled pair "
             f"(q2,q3)): shots={shots}, trials={n_trials}")
    model = tq.load_model(n_batches=args.qrann_subsets, part=args.qrann_part,
                          maxiter=args.qrann_maxiter,
                          criterion=args.qrann_pick, force=args.qrann_retrain)
    W = model["weights"]
    agg = model["few_agg"]
    fl.stamp(f"frozen model = few-shot subset {model['subset_idx'] + 1}/"
             f"{model['n_subsets']} ({args.qrann_pick}); noiseless test "
             f"R^2={model['noiseless']['test']['r2']:.4f} "
             f"RMSE={model['noiseless']['test']['rmse']:.4f} "
             f"MAE={model['noiseless']['test']['mae']:.4f}")
    fl.stamp(f"few-shot reproduction over {agg['n_batches']} subsets: "
             f"R^2={agg['test_r2'][0]:.4f}+-{agg['test_r2'][1]:.4f} "
             f"RMSE={agg['test_rmse'][0]:.4f}+-{agg['test_rmse'][1]:.4f} "
             f"MAE={agg['test_mae'][0]:.4f}+-{agg['test_mae'][1]:.4f} "
             f"(paper Table 4: R^2=0.984+-0.010 RMSE=0.127+-0.036 "
             f"MAE=0.086+-0.017)")
    fl.stamp("verifying the re-execution against the authors' environment")
    prov = tq.provenance(model, verbose=False)
    sc = prov["equivalence_checks"]
    fl.stamp("  dist-vs-observable "
             f"{_e(sc.get('max_abs_diff_dist_vs_observable'))}"
             " | unitary-vs-qiskit1.0.2 "
             f"{_e(sc.get('max_abs_diff_unitary_vs_qiskit102'))}"
             " | forward-vs-authors-EstimatorQNN "
             f"{_e(sc.get('max_abs_diff_vs_authors_EstimatorQNN'))}")
    xchk = prov["authors_stack_crosscheck"]
    if xchk:
        fl.stamp(f"  authors'-stack training cross-check "
                 f"({xchk['n_subsets_compared']} subsets): max abs diff "
                 f"R^2={xchk['max_abs_diff']['r2']:.1e} "
                 f"RMSE={xchk['max_abs_diff']['rmse']:.1e}")
    pr = tq.select_probes(args.n_calib, args.n_test, model["trained_rows"])
    dec = tq.build_decoder(W)
    folds = (1, 3, 5)
    P_test_clean = tq.exact_probs(pr["Elem_test"], W)
    floor = fl.eval_task(P_test_clean, pr["Prop_test"], dec, None, shots=None,
                         n_trials=1, seed=args.seed)
    fl.stamp(f"noiseless QRANN on the {len(pr['Prop_test'])} held-out test "
             f"rows: RMSE={floor['rmse']:.4f} MAE={floor['mae']:.4f} "
             f"(this is the accuracy floor mitigation is trying to recover)")
    out = {"task": "qrann", "surrogate": False,
           "implementation": prov,
           "K": tq.K_OUT, "NQ": tq.NQ, "measured": tq.MEASURED,
           "folds": folds, "shots": shots, "n_trials": n_trials,
           "decoder": {"kind": "linear", "name": dec["name"],
                       "coef": np.asarray(dec["coef"]).tolist()},
           "decoder_train_rmse": float(dec["train_rmse"]),
           "noiseless_floor": {k: float(floor[k])
                               for k in ("rmse", "mae", "max_ae")},
           "model": {"subset_idx": model["subset_idx"],
                     "criterion": model["criterion"],
                     "n_subsets": model["n_subsets"], "part": model["part"],
                     "trained_rows": list(model["trained_rows"]),
                     "noiseless": model["noiseless"],
                     "weights": np.asarray(W).tolist()},
           "probes": {"labels": "standardized alloy property (Prop)",
                      "features_dim": int(pr["Elem_cal"].shape[1]),
                      "calib_rows": [int(i) for i in pr["idx_cal"]],
                      "test_rows": [int(i) for i in pr["idx_test"]],
                      "calib_excludes_training_subset": True},
           "n_calib": args.n_calib, "n_test": args.n_test, "configs": {}}
    configs = [("mild", 0.01, 0.02), ("strong", 0.03, 0.05)]
    for name, p, q in configs:
        t0 = time.time()
        data = tq.build_case(pr["Elem_cal"], pr["Prop_cal"], pr["Elem_test"],
                             pr["Prop_test"], W, p, q, folds=folds)
        fl.stamp(f"exact dm data built in {time.time() - t0:.1f}s "
                 f"(p_gate={p}, q_read={q}, folds={folds})")
        truth = data["test_probes"]
        P_test = data["pm_test_noisy"][1]
        results = {}
        results["none"] = fl.eval_task(P_test, truth, dec, None,
                                       shots=shots, n_trials=n_trials,
                                       seed=args.seed)
        if q > 0:
            Kc = fl.readout_confusion(2, q)
            results["linv_known_readout"] = fl.eval_task(
                P_test, truth, dec, fl.mitigator_linv_known(Kc),
                shots=shots, n_trials=n_trials, seed=args.seed)
        results["linv_calib"] = fl.eval_task(
            P_test, truth, dec,
            fl.mitigator_linv_calib(data["pm_noisy"][1], data["pm_clean"]),
            shots=shots, n_trials=n_trials, seed=args.seed)
        results["zne_richardson"] = eval_zne_generic(
            data["pm_test_noisy"], truth, dec, kind="richardson",
            shots=shots, n_trials=n_trials, seed=args.seed)
        results["zne_poly1"] = eval_zne_generic(
            data["pm_test_noisy"], truth, dec, kind="poly", degree=1,
            shots=shots, n_trials=n_trials, seed=args.seed)
        add_dvaqem_maps(results, data, data["probes"], P_test, truth, dec,
                        shots, n_trials, args.seed, iters=args.map_iters)
        add_retrain(results, data, data["probes"], P_test, truth, dec, shots,
                    n_trials, args.seed)
        print_table(f"QRANN [{name}] p_gate={p} q_read={q} -- RMSE(y), "
                    f"S={shots}", results)
        out["configs"][name] = {
            "p_gate": p, "q_read": q,
            "rmse_noiseless_floor": float(floor["rmse"]),
            "results": {k: {kk: vv for kk, vv in v.items() if kk != "pred"}
                        for k, v in results.items()}}
    out["test_labels"] = np.asarray(pr["Prop_test"], dtype=float).tolist()
    out["test_features"] = np.asarray(pr["Elem_test"], dtype=float).tolist()
    out["calib_labels"] = np.asarray(pr["Prop_cal"], dtype=float).tolist()
    return out



# ----------------------------------------------------------------------
# arm 3: VQ-CNNI phase estimation (original D-VAQEM code path)
# ----------------------------------------------------------------------
def run_vqcnni(args):
    shots, n_trials = args.shots_vqcnni, args.trials
    N = args.N
    fl.stamp(f"VQ-CNNI arm: N={N}, depol p={args.p} readout q={args.q}, "
             f"shots={shots}, trials={n_trials}")
    model = tv.load_model(N, 0)
    cal, test = tv.phi_grids(args.n_calib, args.n_test)
    noise = tv.noise_depol(args.p, args.q)
    data_cal = tv.build_case(model, cal, noise, folds=(1,),
                             workers=args.workers)
    data_test = tv.build_case(model, test, noise, folds=(1, 3, 5),
                              workers=args.workers)
    fl.stamp(f"exact dm data built ({data_cal['time_s']:.1f}s + "
             f"{data_test['time_s']:.1f}s)")
    out = {"task": "vqcnni", "N": N, "K": N + 1, "noise": noise,
           "shots": shots, "n_trials": n_trials,
           "n_calib": args.n_calib, "n_test": args.n_test, "configs": {}}

    phi_test = np.asarray(data_test["phis"], dtype=float)

    def _tag(res):
        """Unit-honest metrics: recompute per-trial WRAPPED rmse/mae/std from
        pred_all (the raw vm.evaluate aggregates mix dB medians into 'std')."""
        res = dict(res)
        pa = res.get("pred_all")
        if pa is not None and np.asarray(pa).ndim == 2:
            pa = np.asarray(pa, dtype=float)
            d = np.stack([vl.wrapped_err(pa[t], phi_test)
                          for t in range(pa.shape[0])])
            per = np.sqrt((d ** 2).mean(axis=1))
            res["rmse"] = float(per.mean())
            res["rmse_median"] = float(np.median(per))
            res["rmse_std"] = float(per.std())
            res["rmse_trials"] = per.tolist()
            res["mae"] = float(np.abs(d).mean())
        else:
            if "rmse" not in res and "mse_db" in res:
                res["rmse"] = float(10.0 ** (res["mse_db"] / 20.0))
            if "rmse_std" not in res and "swpe_db_std" in res:
                res["rmse_std"] = float(res["swpe_db_std"])
        res.pop("pred_all", None)
        return res

    results = {}
    results["none"] = _tag(tv.eval_case(data_test, model, None, shots,
                                        n_trials, args.seed))
    qhat, _ = vm.fit_flip_rate(data_cal, N)
    results["linv_known_fit"] = _tag(tv.eval_case(
        data_test, model, vm.mitigator_linv(vl.m_flip_kernel(N, qhat)),
        shots, n_trials, args.seed))
    results["linv_calib"] = _tag(tv.eval_case(
        data_test, model,
        fl.mitigator_linv_calib(data_cal["pm_noisy"][1],
                                data_cal["pm_clean"]),
        shots, n_trials, args.seed))
    results["zne_richardson"] = _tag(tv.eval_zne(
        data_test, model, kind="richardson", shots=shots,
        n_trials=n_trials, seed=args.seed))
    mp, psi, _ = vm.train_map(data_cal, "linear", cal, loss="ce",
                              iters=args.map_iters, decoder=model)
    results["dvaqem_linear_ce"] = _tag(tv.eval_case(
        data_test, model, vm.mitigator_learned(mp, psi), shots, n_trials,
        args.seed))
    mp2, psi2, _ = vm.train_map(data_cal, "mlp", cal, loss="ce",
                                iters=args.map_iters, decoder=model)
    results["dvaqem_mlp_ce"] = _tag(tv.eval_case(
        data_test, model, vm.mitigator_learned(mp2, psi2), shots, n_trials,
        args.seed))
    _, psi_l2, _ = vm.train_map(data_cal, "linear", cal, loss="l2",
                                iters=args.map_iters, decoder=model)
    mp3, psi3, _ = vm.train_map(data_cal, "linear", cal, loss="mse",
                                iters=args.map_iters, shots=shots,
                                decoder=model, psi0=psi_l2)
    results["dvaqem_linear_mse"] = _tag(tv.eval_case(
        data_test, model, vm.mitigator_learned(mp3, psi3), shots, n_trials,
        args.seed))
    dec_rt, _ = vm.retrain_decoder(data_cal, model, cal, iters=2000,
                                   lr=2e-3, shots=shots, seed=args.seed)
    results["retrain_decoder"] = _tag(tv.eval_case(
        data_test, dec_rt, None, shots, n_trials, args.seed))
    out["qhat_fit"] = float(qhat)
    print_table(f"VQ-CNNI N={N} depol p={args.p} q={args.q} -- RMSE(phi), "
                f"S={shots}", results)
    print(f"  {'method':<24}{'swpe_db(med)':>14}")
    for k, r in results.items():
        if "swpe_db_median" in r:
            print(f"  {k:<24}{r['swpe_db_median']:>14.4f}")
    out["configs"]["depol_readout"] = {
        "p": args.p, "q": args.q,
        "results": {k: {kk: vv for kk, vv in v.items()
                        if kk not in ("pred", "pred_all")}
                    for k, v in results.items()}}
    return out



# ----------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="D-VAQEM x QRANN x AE-QIP PoC")
    ap.add_argument("--arms", default="aeqip,qrann,vqcnni")
    ap.add_argument("--quick", action="store_true",
                    help="fewer trials / probes / map iters for a fast pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--n-calib", dest="n_calib", type=int, default=17)
    ap.add_argument("--n-test", dest="n_test", type=int, default=13)
    ap.add_argument("--map-iters", dest="map_iters", type=int, default=400)
    ap.add_argument("--dec-train", dest="dec_train", type=int, default=1600)
    # AE-QIP
    ap.add_argument("--h", type=int, default=3)
    ap.add_argument("--shots-aeqip", dest="shots_aeqip", type=int,
                    default=4096)
    ap.add_argument("--aeqip-p-gate", dest="aeqip_p_gate", type=float,
                    default=1e-5, help="per-gate depol for the exact-dm config")
    ap.add_argument("--aeqip-dm-q", dest="aeqip_dm_q", type=float,
                    default=0.02, help="readout flip for the exact-dm config")
    ap.add_argument("--no-validate", dest="no_validate", action="store_true",
                    help="skip the exact-dm eps-model validation")
    ap.add_argument("--no-dm-config", dest="no_dm_config",
                    action="store_true",
                    help="skip the exact-dm noise config (slowest arm)")
    # QRANN (authors' model; see qrann_ref.py)
    ap.add_argument("--qrann-subsets", dest="qrann_subsets", type=int,
                    default=26, help="few-shot subsets to train (paper: 26)")
    ap.add_argument("--qrann-part", dest="qrann_part", type=int, default=20,
                    help="few-shot subset size (paper: 20)")
    ap.add_argument("--qrann-maxiter", dest="qrann_maxiter", type=int,
                    default=200, help="L-BFGS-B maxiter (paper: 200)")
    ap.add_argument("--qrann-pick", dest="qrann_pick", default="median_r2",
                    choices=("median_r2", "best_r2", "first"),
                    help="which trained subset becomes the frozen model")
    ap.add_argument("--qrann-retrain", dest="qrann_retrain",
                    action="store_true",
                    help="ignore the cached few-shot weights and retrain")
    ap.add_argument("--shots-qrann", dest="shots_qrann", type=int,
                    default=1024)
    # VQ-CNNI
    ap.add_argument("--N", type=int, default=4)
    ap.add_argument("--p", type=float, default=0.01)
    ap.add_argument("--q", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shots-vqcnni", dest="shots_vqcnni", type=int,
                    default=1024)
    args = ap.parse_args()
    if args.quick:
        args.trials = 4
        args.n_calib = 13
        args.n_test = 9
        args.map_iters = 200
        args.dec_train = 500
        args.qrann_subsets = min(args.qrann_subsets, 6)
        args.qrann_maxiter = min(args.qrann_maxiter, 100)
        args.no_validate = True
        args.no_dm_config = True
        args.workers = 2
    return args


def main():
    args = parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    report = {"meta": {"args": vars(args),
                       "t_start": time.strftime("%Y-%m-%d %H:%M:%S")}}
    t0 = time.time()
    if "aeqip" in arms:
        report["aeqip"] = run_aeqip(args)
    if "qrann" in arms:
        report["qrann"] = run_qrann(args)
    if "vqcnni" in arms:
        report["vqcnni"] = run_vqcnni(args)
    report["meta"]["t_total_s"] = time.time() - t0
    path = fl.save_json("fusion_poc.json", report)
    fl.stamp(f"done in {report['meta']['t_total_s']:.1f}s -> {path}")


if __name__ == "__main__":
    main()

