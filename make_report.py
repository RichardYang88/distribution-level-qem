"""
make_report.py -- figures & tables for the fusion-PoC paper/report.

Reads results/fusion_poc.json (written by run_fusion_poc.py) and produces:
  tables/main_results.{csv,md,tex}   every (arm, config, method) metric row
  tables/summary.{csv,md,tex}        per-config headline (none vs best)
  tables/validation_caveats.md       quantitative backing for the 3 caveats
  figures/fig_rmse_panels.png        per-config RMSE bars (log scale)
  figures/fig_improvement_heat.png   gain-vs-none heatmap, methods x configs
  figures/fig_aeqip_ident.png        domain exactness / decoder calibration
  figures/fig_vqcnni_case.png        sector-prob heatmaps + swpe_db bars
  figures/fig_qrann_case.png         folded distributions + ZNE demo
  figures/fig_aeqip_eps.png          [--with-dm] eps-surrogate quality
  report.md                          assembled summary referencing the above

Usage:
    python3 make_report.py [--with-dm] [--results results/fusion_poc.json]
"""

import argparse
import csv
import json
import os
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
TABDIR = os.path.join(HERE, "tables")

import fusion_lib as fl        # noqa: E402  (bootstraps D-VAQEM sys.path)
import task_aeqip as ta        # noqa: E402
import task_qrann as tq        # noqa: E402
import task_vqcnni as tv       # noqa: E402
import vaqem_methods as vm     # noqa: E402

ARM_ORDER = ["aeqip", "qrann", "vqcnni"]
ARM_TITLE = {"aeqip": "AE-QIP inner product (K=8)",
             "qrann": "QRANN alloy-property regression (K=4, authors' model)",
             "vqcnni": "VQ-CNNI phase estimation (N=4)"}
METHOD_ORDER = ["none", "linv_known", "linv_known_readout", "linv_known_fit",
                "linv_calib", "zne_richardson", "zne_poly1",
                "mle_ideal", "mle_oracle",
                "dvaqem_linear_ce", "dvaqem_linear_l2", "dvaqem_mlp_ce",
                "dvaqem_mlp_l2", "dvaqem_linear_mse", "retrain_decoder"]
COLORS = {"none": "#7f7f7f",
          "linv_known": "#08519c", "linv_known_readout": "#08519c",
          "linv_known_fit": "#08519c", "linv_calib": "#6baed6",
          "zne_richardson": "#e6550d", "zne_poly1": "#fdae6b",
          "mle_ideal": "#238b45", "mle_oracle": "#74c476",
          "dvaqem_linear_ce": "#756bb1", "dvaqem_linear_l2": "#9e9ac8",
          "dvaqem_mlp_ce": "#d62728", "dvaqem_mlp_l2": "#ff9896",
          "dvaqem_linear_mse": "#e7298a", "retrain_decoder": "#8c564b"}


def mcolor(m):
    return COLORS.get(m, "#333333")


# ----------------------------------------------------------------------
# data shaping
# ----------------------------------------------------------------------
def config_list(rep):
    cfgs = []
    for arm in ARM_ORDER:
        if arm not in rep:
            continue
        for cname, c in rep[arm].get("configs", {}).items():
            cfgs.append((arm, cname, c))
    return cfgs


def noise_label(arm, c):
    if arm == "aeqip":
        if c.get("mode") == "dm":
            return f"exact dm, p={c['p_gate']:.0e}/gate, q={c['q']}"
        return f"analytic eps={c['eps']}, q={c['q']}"
    if arm == "qrann":
        return f"exact dm, p_gate={c['p_gate']}, q_read={c['q_read']}"
    return f"depol p={c['p']}, readout q={c['q']}"


def fmt(v, nd=4):
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _e(v):
    """Format an equivalence-check magnitude (None -> 'n/a')."""
    return "n/a" if v is None else f"{float(v):.1e}"


def main_rows(rep):
    rows = []
    for arm, cname, c in config_list(rep):
        res = c["results"]
        base = res.get("none", {}).get("rmse") or float("nan")
        for m in METHOD_ORDER + sorted(set(res) - set(METHOD_ORDER)):
            if m not in res:
                continue
            r = res[m]
            gain = (base / r["rmse"]) if r.get("rmse") else None
            rows.append({"arm": arm, "config": cname,
                         "noise": noise_label(arm, c), "method": m,
                         "shots": r.get("shots", ""),
                         "rmse": fmt(r.get("rmse")),
                         "rmse_std": fmt(r.get("rmse_std")),
                         "mae": fmt(r.get("mae")),
                         "gain_vs_none": fmt(gain, 2),
                         "swpe_db_median": fmt(r.get("swpe_db_median"), 2)})
    return rows


def summary_rows(rep):
    rows = []
    for arm, cname, c in config_list(rep):
        res = c["results"]
        base = res.get("none", {}).get("rmse")
        cands = {m: r["rmse"] for m, r in res.items()
                 if m != "none" and r.get("rmse")}
        bm = min(cands, key=cands.get) if cands else None
        rows.append({"arm": arm, "config": cname, "noise": noise_label(arm, c),
                     "shots": rep[arm].get("shots", ""),
                     "n_trials": rep[arm].get("n_trials", ""),
                     "rmse_none": fmt(base),
                     "best_method": bm or "",
                     "rmse_best": fmt(cands.get(bm)),
                     "gain_best": fmt((base / cands[bm]) if bm and base
                                      else None, 2)})
    return rows


# ----------------------------------------------------------------------
# table writers
# ----------------------------------------------------------------------
def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def md_table(rows):
    if not rows:
        return ""
    cols = list(rows[0].keys())
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


def tex_table(caption, label, rows, numeric_cols=()):
    if not rows:
        return ""
    cols = list(rows[0].keys())
    align = "".join("r" if c in numeric_cols else "l" for c in cols)
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{" + align + "}", r"\toprule",
             " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(tex_escape(r.get(c, "")) for c in cols)
                     + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def write_tables(rep):
    made = []
    main = main_rows(rep)
    summ = summary_rows(rep)
    write_csv(os.path.join(TABDIR, "main_results.csv"), main)
    write_csv(os.path.join(TABDIR, "summary.csv"), summ)
    with open(os.path.join(TABDIR, "main_results.md"), "w") as f:
        f.write("# Main results -- all arms / configs / methods\n\n")
        f.write(md_table(main) + "\n")
    with open(os.path.join(TABDIR, "summary.md"), "w") as f:
        f.write("# Summary -- none vs best mitigation per config\n\n")
        f.write(md_table(summ) + "\n")
    num = ("rmse", "rmse_std", "mae", "gain_vs_none", "swpe_db_median",
           "shots", "rmse_none", "rmse_best", "gain_best", "n_trials")
    with open(os.path.join(TABDIR, "main_results.tex"), "w") as f:
        f.write("% requires booktabs\n" + tex_table(
            "Fusion PoC: finite-shot RMSE/MAE per arm, noise configuration "
            "and mitigation method (gain = RMSE improvement over "
            "unmitigated).", "tab:fusion-main", main, num) + "\n")
    with open(os.path.join(TABDIR, "summary.tex"), "w") as f:
        f.write("% requires booktabs\n" + tex_table(
            "Fusion PoC headline: unmitigated vs best mitigation per "
            "configuration.", "tab:fusion-summary", summ, num) + "\n")
    made += ["tables/main_results.csv", "tables/summary.csv",
             "tables/main_results.md", "tables/summary.md",
             "tables/main_results.tex", "tables/summary.tex"]
    return made, main, summ


# ----------------------------------------------------------------------
# figures from the results JSON
# ----------------------------------------------------------------------
def fig_rmse_panels(rep, path):
    cfgs = config_list(rep)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (arm, cname, c) in zip(axes.ravel(), cfgs):
        ax.axis("on")
        res = c["results"]
        ms = [m for m in METHOD_ORDER if m in res] + \
             sorted(set(res) - set(METHOD_ORDER) - set(METHOD_ORDER))
        vals = [res[m]["rmse"] for m in ms]
        order = np.argsort(vals)          # best at top of barh
        ms = [ms[i] for i in order[::-1]]
        vals = [vals[i] for i in order[::-1]]
        base = res.get("none", {}).get("rmse")
        ax.barh(np.arange(len(ms)), vals, height=0.68,
                color=[mcolor(m) for m in ms], alpha=0.92)
        # gain label sits immediately to the right of each bar end
        for i, (m, v) in enumerate(zip(ms, vals)):
            if m != "none" and base:
                ax.text(v * 1.06, i, f"{base / v:.1f}-fold",
                        va="center", fontsize=7.0, color="#333333")
        ax.set_yticks(np.arange(len(ms)))
        ax.set_yticklabels(ms, fontsize=7.5)
        ax.set_xscale("log")
        ax.set_xlim(max(min(vals) / 3.0, 1e-4), max(vals) * 2.2)
        ax.set_xlabel("RMSE (log)")
        ax.set_title(f"{ARM_TITLE[arm]}\n({cname})  {noise_label(arm, c)}"
                     f"   S={rep[arm].get('shots', '')}", fontsize=9)
        ax.grid(axis="x", alpha=0.25, lw=0.5)
        ax.tick_params(axis="x", labelsize=7.5)
    fig.suptitle("Fusion PoC -- finite-shot RMSE by method "
                 "(bar labels: gain vs unmitigated)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_gain_heat(rep, path):
    cfgs = config_list(rep)
    methods = [m for m in METHOD_ORDER
               if any(m in c["results"] for _, _, c in cfgs)]
    M = np.full((len(methods), len(cfgs)), np.nan)
    for j, (_, _, c) in enumerate(cfgs):
        res = c["results"]
        base = res.get("none", {}).get("rmse")
        for i, m in enumerate(methods):
            if m in res and res[m].get("rmse") and base:
                M[i, j] = base / res[m]["rmse"]
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(methods) + 2.2))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#eceff1")
    vmax = max(8.0, float(np.nanmax(M)) * 1.05)
    norm = TwoSlopeNorm(vmin=0.25, vcenter=1.0, vmax=vmax)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm,
                   aspect="auto")
    cfg_short = {"readout_only": "readout only",
                 "depol_plus_readout": "depol+readout",
                 "exact_dm_pgate": "exact dm",
                 "depol_readout": "depol+readout"}
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels([f"{arm}\n{cfg_short.get(cname, cname)}"
                        for arm, cname, _ in cfgs], fontsize=8.0)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=8.5)
    for i in range(len(methods)):
        for j in range(len(cfgs)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        fontsize=7.6,
                        color="black" if M[i, j] > 0.6 else "white")
            else:
                ax.text(j, i, "\u2014", ha="center", va="center",
                        fontsize=8.0, color="#78909c")
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("RMSE gain vs unmitigated (factor)")
    ax.set_title("Mitigation gain by method and noise configuration "
                 "(grey \u2014 = method not applicable)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ----------------------------------------------------------------------
# task-illustration figures (regenerate the light task machinery)
# ----------------------------------------------------------------------
def fig_aeqip_ident(rep, path):
    arm = rep.get("aeqip", {})
    h = int(arm.get("h", 3))
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    # (a) UCRM loading exactness inside the native domain
    ax = axes[0]
    sg = np.linspace(ta.S_LO, ta.S_HI, 80)
    e = ta.af.x1 / np.linalg.norm(ta.af.x1)
    dots = np.array([float(np.dot(e, ta.x2_for_s(s))) for s in sg])
    ax.plot(sg, sg, "k--", lw=1.0, label="identity (exact loading)")
    ax.plot(sg, dots, ".", ms=5, color="#756bb1",
            label=r"$\hat{x}_1\cdot x_2(s)$")
    ax.set_xlabel("target inner product s")
    ax.set_ylabel("loaded inner product")
    ax.set_title("(a) UCRM state prep is exact on\n"
                 f"the native domain s in [{ta.S_LO}, {ta.S_HI}]", fontsize=9.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    # (b) clean analytic kernel p(m|s)
    ax = axes[1]
    s_cal = ta.s_probe_grid(17)
    P = np.asarray(ta.clean_hists(s_cal, h))
    im = ax.imshow(P.T, origin="lower", aspect="auto",
                   extent=(s_cal[0], s_cal[-1], -0.5, 2 ** h - 0.5),
                   cmap="viridis")
    ax.set_xlabel("s")
    ax.set_ylabel("GQAE outcome m")
    ax.set_title("(b) clean kernel p(m|s), K=8 bins", fontsize=9.5)
    fig.colorbar(im, ax=ax, shrink=0.85, label="p")
    # (c) frozen-decoder calibration (clean vs noisy input)
    ax = axes[2]
    dec = ta.build_decoder(h, n_train=600)
    s_test = ta.s_probe_grid(13, offset=True)
    Pc = np.asarray(ta.clean_hists(s_test, h))
    pred_c = fl.dec_predict(dec, Pc)
    pred_n = fl.dec_predict(dec, ta.noisy_hists(Pc, 0.25, 0.03))
    ax.plot(s_test, s_test, "k--", lw=1.0, label="identity")
    ax.plot(s_test, pred_c, "o-", ms=4, color="#238b45",
            label=f"clean (train RMSE {dec['train_rmse']:.3f})")
    ax.plot(s_test, pred_n, "s-", ms=4, color="#d62728",
            label="noisy eps=0.25 q=0.03 (biased)")
    ax.set_xlabel("true s")
    ax.set_ylabel("decoded s")
    ax.set_title("(c) frozen noiseless decoder:\ncalibration and noise bias",
                 fontsize=9.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _fold_arr(d, key, fold=1):
    v = d[key]
    if isinstance(v, dict):
        v = v[fold] if fold in v else v[min(v)]
    return np.asarray(v, dtype=float)


def fig_vqcnni_case(rep, path):
    arm = rep["vqcnni"]
    N = int(arm["N"])
    noise = arm["noise"]
    model = tv.load_model(N, 0)
    _, test = tv.phi_grids(arm.get("n_calib", 17), arm.get("n_test", 13))
    data = tv.build_case(model, test, noise, folds=(1,), workers=2)
    pc, pn = _fold_arr(data, "pm_clean"), _fold_arr(data, "pm_noisy")
    phis = np.asarray(data["phis"], dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    for ax, P, ttl in ((axes[0], pc, "(a) clean sector probs p(m|phi)"),
                       (axes[1], pn,
                        f"(b) noisy: depol p={noise['p']}, "
                        f"readout q={noise['readout_p']}")):
        im = ax.imshow(P.T, origin="lower", aspect="auto",
                       extent=(phis[0], phis[-1], -0.5, P.shape[1] - 0.5),
                       cmap="viridis")
        ax.set_xlabel("phi [rad]")
        ax.set_ylabel("excitation sector m")
        ax.set_title(ttl, fontsize=9.5)
        fig.colorbar(im, ax=ax, shrink=0.85, label="p")
    ax = axes[2]
    res = arm["configs"]["depol_readout"]["results"]
    ms = [m for m in METHOD_ORDER if m in res and "swpe_db_median" in res[m]]
    vals = [res[m]["swpe_db_median"] for m in ms]
    order = np.argsort(vals)
    ms = [ms[i] for i in order]
    vals = [vals[i] for i in order]
    ax.barh(np.arange(len(ms)), vals, color=[mcolor(m) for m in ms])
    ax.set_yticks(np.arange(len(ms)))
    ax.set_yticklabels(ms, fontsize=7.5)
    ax.set_xlabel("median SWPE [dB]  (lower = better)")
    ax.set_title("(c) VQ-CNNI robust angular error\n(finite-shot, all trials)",
                 fontsize=9.5)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_qrann_case(rep, path):
    """The authors' QRANN on their alloy dataset: (a) the noiseless model's own
    accuracy, (b,c) the pooled pair's 4-bin readout clean vs noisy, (d) the
    folding/ZNE behaviour under strong gate noise."""
    arm = rep["qrann"]
    W = np.asarray(arm["model"]["weights"], dtype=float)
    rows = tuple(arm["model"]["trained_rows"])
    c = arm["configs"]["strong"]
    p, q = float(c["p_gate"]), float(c["q_read"])
    pr = tq.select_probes(len(arm["calib_labels"]), len(arm["test_labels"]),
                          rows)
    Xe, ye = pr["Elem_test"], pr["Prop_test"]
    order = np.argsort(ye)
    Xe, ye = Xe[order], ye[order]
    dec = fl.dec_linear(tq.OBS_COEF)
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.2))

    # (a) noiseless model accuracy (the mitigation floor)
    ax = axes[0]
    pred_clean = tq.target(Xe, W)
    m = tq.metrics(pred_clean, ye)
    ax.plot([ye.min(), ye.max()], [ye.min(), ye.max()], "k-", lw=1.2,
            label="ideal")
    ax.plot(ye, pred_clean, "o", ms=5.5, color="#08519c",
            label="noiseless QRANN")
    ax.set_xlabel("true standardized property")
    ax.set_ylabel("model output  $\\langle 2 Z_2 Z_3\\rangle$")
    ax.set_title(f"(a) noiseless accuracy floor\nR$^2$={m['r2']:.3f}  "
                 f"RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}", fontsize=9.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)

    # (b,c) 4-bin readout of the pooled pair, clean vs noisy
    Pc = tq.exact_probs(Xe, W, 0.0, 0.0, 1)
    Pn = tq.exact_probs(Xe, W, p, q, 1)
    for ax, P, ttl in ((axes[1], Pc, "(b) clean $P$(bin | test row)"),
                       (axes[2], Pn, f"(c) noisy $p_{{gate}}$={p}, "
                                     f"$q_{{read}}$={q}")):
        im = ax.imshow(P.T, origin="lower", aspect="auto",
                       extent=(-0.5, len(ye) - 0.5, -0.5, P.shape[1] - 0.5),
                       cmap="viridis", vmin=0.0, vmax=max(Pc.max(), Pn.max()))
        ax.set_xlabel("held-out test row (sorted by property)")
        ax.set_ylabel("bin of measured pair (q2,q3)")
        ax.set_title(ttl, fontsize=9.5)
        fig.colorbar(im, ax=ax, shrink=0.85, label="p")
    tv = float(np.max(np.sum(np.abs(Pc - Pn), axis=-1) / 2.0))
    axes[2].set_title(f"(c) noisy $p_{{gate}}$={p}, $q_{{read}}$={q}\n"
                      f"max TV vs clean = {tv:.3f}", fontsize=9.5)

    # (d) folding / ZNE on the same rows
    ax = axes[3]
    Yf = {f: tq.exact_probs(Xe, W, p, q, f) for f in (1, 3, 5)}
    Z, _ = vm.zne_extrapolate(Yf, kind="richardson")
    ax.plot(range(len(ye)), ye, "k-", lw=1.4, label="true property")
    for f, col in ((1, "#6baed6"), (3, "#fd8d3c"), (5, "#e6550d")):
        ax.plot(range(len(ye)), fl.dec_predict(dec, Yf[f]), "o--", ms=3.5,
                color=col, lw=1.0, label=f"decoded fold {f}")
    ax.plot(range(len(ye)), fl.dec_predict(dec, vm._renorm(Z)), "s-", ms=4,
            color="#d62728", lw=1.4, label="Richardson ZNE")
    ax.set_xlabel("held-out test row (sorted by property)")
    ax.set_ylabel("decoded property")
    ax.set_title("(d) strong gate noise: folding shrinks the\nobservable "
                 "further, ZNE cannot restore it", fontsize=9.5)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_aeqip_eps(rep, path):
    """eps-surrogate quality: TV(eps) scan + fitted eps vs first-principle
    predictions.  Costs ~3 exact-dm probes (~40 s)."""
    arm = rep.get("aeqip", {})
    h = int(arm.get("h", 3))
    p_ref = float(rep["meta"]["args"].get("aeqip_p_gate", 1e-5))
    g1, g2, g3 = ta.dm_gate_count(h)
    grid = np.linspace(0.0, 0.999, 200)
    Pc = ta.clean_hists([0.5], h)

    def scan(exact):
        return np.array([fl.total_variation(exact[None, :],
                                            ta.noisy_hists(Pc, e, 0.0))
                         for e in grid])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    exact_ref = ta.dm_exact_hist(0.5, h, p_ref)
    tvs = scan(exact_ref)
    i = int(np.argmin(tvs))
    ax = axes[0]
    ax.plot(grid, tvs, color="#08519c")
    ax.plot(grid[i], tvs[i], "o", color="#d62728",
            label=f"eps_fit={grid[i]:.3f}, TV={tvs[i]:.2e}")
    for r in arm.get("eps_validation", []):
        if r.get("role") == "check":
            ax.axhline(r["tv"], ls=":", lw=1.0, color="#e6550d")
            ax.text(0.62, r["tv"], f"check s={r['s']}: TV={r['tv']:.1e}",
                    fontsize=7.5, color="#e6550d", va="bottom")
    ax.set_xlabel("surrogate eps")
    ax.set_ylabel("TV(exact dm, analytic kernel)")
    ax.set_title(f"(a) single-eps fit at s=0.5, p={p_ref:.0e}/gate\n"
                 "(dotted: held-out probes, same eps)", fontsize=9.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    # (b) eps_fit vs p with first-principle predictions
    ax = axes[1]
    ps = [3e-6, p_ref, 3e-5]
    fits = []
    for pp in ps:
        ex = exact_ref if pp == p_ref else ta.dm_exact_hist(0.5, h, pp)
        fits.append(float(grid[int(np.argmin(scan(ex)))]))
    pg = np.linspace(1e-7, 4e-5, 60)
    bern = 1.0 - (1.0 - pg) ** (g1 + g2 + g3)
    coh = 1.0 - ((1.0 - pg * 4 / 3) ** g1 * (1.0 - pg * 16 / 15) ** g2
                 * (1.0 - pg * 64 / 63) ** g3)
    ax.plot(pg * 1e5, bern * 100, "--", color="#7f7f7f",
            label=f"bernoulli 1-(1-p)^G, G={g1+g2+g3}")
    ax.plot(pg * 1e5, coh * 100, "--", color="#e6550d",
            label="coherence product bound")
    ax.plot(np.array(ps) * 1e5, np.array(fits) * 100, "o", ms=6,
            color="#08519c", label="eps_fit (exact-dm probe)")
    ax.set_xlabel(r"per-gate depolarizing $p$  ($\times 10^{-5}$)")
    ax.set_ylabel("effective eps [%]")
    ax.set_title("(b) fitted eps vs first-principle estimates\n"
                 "(oracle-register errors fold in only partially)",
                 fontsize=9.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ----------------------------------------------------------------------
# caveats & report assembly
# ----------------------------------------------------------------------
def qrann_model_md(rep):
    """Provenance + few-shot reproduction table for the QRANN arm."""
    arm = rep.get("qrann", {})
    imp = arm.get("implementation", {})
    if not imp:
        return ""
    mod = arm.get("model", {})
    agg = imp.get("our_fewshot_reproduction", {}) or {}
    paper = imp.get("paper_table4", {}) or {}
    sc = imp.get("equivalence_checks", {}) or {}
    xc = imp.get("authors_stack_crosscheck") or {}
    circ = imp.get("circuit", {}) or {}
    rt = imp.get("runtime", {}) or {}
    floor = arm.get("noiseless_floor", {}) or {}

    def pm(v, nd=4):
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return f"{v[0]:.{nd}f} +- {v[1]:.{nd}f}"
        return fmt(v, nd)

    rows = [
        {"quantity": "test R^2", "paper_table4": pm(paper.get("r2"), 3),
         "our_reexecution": pm(agg.get("test_r2"))},
        {"quantity": "test RMSE", "paper_table4": pm(paper.get("rmse"), 3),
         "our_reexecution": pm(agg.get("test_rmse"))},
        {"quantity": "test MAE", "paper_table4": pm(paper.get("mae"), 3),
         "our_reexecution": pm(agg.get("test_mae"))},
        {"quantity": "few-shot subsets (part)",
         "paper_table4": "26 (20)",
         "our_reexecution": f"{agg.get('n_batches')} ({agg.get('part')})"},
        {"quantity": "trainable params",
         "paper_table4": f"{paper.get('params')}",
         "our_reexecution": f"{circ.get('n_weight_params')}"},
        {"quantity": "circuit depth (full / ansatz, decomposed)",
         "paper_table4": f"{paper.get('depth')} (convention not reproducible; "
                         "see note)",
         "our_reexecution": f"{circ.get('depth')} / "
                            f"{circ.get('depth_ansatz_decomposed')} "
                            f"(size {circ.get('size')})"},
    ]
    L = ["## QRANN arm: provenance and reproduction of the authors' model", "",
         f"- Source code: `{imp.get('source_repo')}` "
         "(circuit builders copied verbatim; dataset `.npy` files unmodified).",
         f"- Circuit: {circ.get('n_qubits')} qubits -- {circ.get('ansatz')}; "
         f"{circ.get('n_input_params')} input + {circ.get('n_weight_params')} "
         f"weight parameters; measured pair {circ.get('measured_qubits')}.",
         f"- Observable/readout: {imp.get('observable')}",
         f"- Executed with qiskit {rt.get('qiskit')} + qiskit-aer "
         f"{rt.get('qiskit_aer')}; the authors pinned qiskit "
         f"{(rt.get('authors_pinned') or {}).get('qiskit')} with "
         f"qiskit-machine-learning "
         f"{(rt.get('authors_pinned') or {}).get('qiskit_machine_learning')}. "
         f"{imp.get('why_reexecuted', '')}",
         f"- Frozen model for the noise experiments: few-shot subset "
         f"{int(mod.get('subset_idx', 0)) + 1}/{mod.get('n_subsets')} "
         f"(`{mod.get('criterion')}`); its noiseless accuracy on the authors' "
         f"224-row test set: R^2={(mod.get('noiseless', {}).get('test', {}) or {}).get('r2', float('nan')):.4f}, "
         f"RMSE={(mod.get('noiseless', {}).get('test', {}) or {}).get('rmse', float('nan')):.4f}; "
         f"on the {len(arm.get('test_labels', []))} rows used by the fusion "
         f"protocol: RMSE={floor.get('rmse', float('nan')):.4f} "
         f"(the accuracy floor every mitigation method is scored against).",
         "",
         "### Few-shot reproduction (their Table 4 vs our re-execution)", "",
         md_table(rows), "",
         "### Equivalence evidence", ""]
    for k, lbl in (("max_abs_diff_dist_vs_observable",
                    "4-bin functional vs Aer `save_expectation_value` of the "
                    "paper's literal SparsePauliOp"),
                   ("max_abs_diff_unitary_vs_qiskit102",
                    "circuit unitary vs the qiskit-1.0.2 build (QPY dump)"),
                   ("max_abs_diff_vs_authors_EstimatorQNN",
                    "model output vs the authors' `EstimatorQNN.forward` "
                    "(QML 0.7.2)")):
        if k in sc and sc[k] is not None:
            L.append(f"- {lbl}: max |diff| = {sc[k]:.1e}.")
        elif k in sc:
            L.append(f"- {lbl}: check unavailable "
                     f"({sc.get('qpy_note', 'n/a')}).")
    if "gate_repr_diffs_vs_qiskit102" in sc:
        L.append(f"- Gate-list comparison vs qiskit 1.0.2: "
                 f"{sc.get('qubit_map_mismatch_vs_qiskit102')} qubit-map "
                 f"mismatches out of {sc.get('n_gates_qiskit102')} slots; "
                 f"{sc.get('gate_repr_diffs_vs_qiskit102')} slots differ only "
                 "in gate *representation* (`u2(0,pi)` -> `u(pi/2,0,pi)`, "
                 "`p` vs `u`, parameter-expression formatting), which the "
                 "unitary check above confirms is exact.")
    if xc:
        L += [f"- Training cross-check on {xc.get('n_subsets_compared')} "
              "few-shot subsets run in the authors' own environment (same "
              "circuit, data, init point and optimizer settings): max |diff| "
              f"R^2={xc['max_abs_diff']['r2']:.1e}, "
              f"RMSE={xc['max_abs_diff']['rmse']:.1e}, "
              f"MAE={xc['max_abs_diff']['mae']:.1e}.", ""]
        L += [md_table([{"subset": r["subset"],
                         "authors_R2": fmt(r["authors"]["r2"]),
                         "ours_R2": fmt(r["ours"]["r2"]),
                         "authors_RMSE": fmt(r["authors"]["rmse"]),
                         "ours_RMSE": fmt(r["ours"]["rmse"]),
                         "authors_MAE": fmt(r["authors"]["mae"]),
                         "ours_MAE": fmt(r["ours"]["mae"])}
                        for r in xc["per_subset"]]), ""]
    L += [f"- {imp.get('gradient_note', '')}", f"- {imp.get('init_note', '')}",
          ""]
    return "\n".join(L)


def caveats_md(rep):
    L = ["## Caveats (quantified)", ""]
    qr = rep.get("qrann", {})
    imp = qr.get("implementation", {})
    sc = imp.get("equivalence_checks", {})
    xc = imp.get("authors_stack_crosscheck") or {}
    mod = qr.get("model", {})
    if qr.get("surrogate"):
        L += ["### 1. QRANN surrogate circuit",
              qr.get("surrogate_note", "Fig.1-faithful surrogate."), ""]
    else:
        L += ["### 1. QRANN -- CLOSED (authors' model integrated)",
              "- The Fig.1 surrogate was **replaced by the authors' QRANN**: "
              "circuit builders copied verbatim from `QRANN.py` / `common.py`, "
              "their PCA-preprocessed alloy dataset (`data/pca/*.npy`), their "
              "observable `2*Z_2 Z_3`, and their L-BFGS-B few-shot recipe "
              "(26 subsets of 20, maxiter=200, ftol=1e-7, MSE objective).",
              f"- Evidence: model output vs the authors' `EstimatorQNN.forward` "
              f"(qiskit 1.0.2 + QML 0.7.2) agrees to "
              f"{_e(sc.get('max_abs_diff_vs_authors_EstimatorQNN'))}; "
              f"the 4-bin distribution functional equals "
              f"`save_expectation_value` of their literal SparsePauliOp to "
              f"{_e(sc.get('max_abs_diff_dist_vs_observable'))}; "
              f"unitary vs their qiskit-1.0.2 circuit dump agrees to "
              f"{_e(sc.get('max_abs_diff_unitary_vs_qiskit102'))}.",
              f"- Frozen model = few-shot subset "
              f"{int(mod.get('subset_idx', 0)) + 1}/{mod.get('n_subsets')} "
              f"chosen by `{mod.get('criterion')}` (no cherry-picking); the 20 "
              "weights are recorded in `results/fusion_poc.json`.",
              "- Residual (numerical only, not structural): gradients are exact "
              "central finite differences instead of "
              "`ParamShiftEstimatorGradient`, and "
              f"{xc.get('n_subsets_compared', 0)} of the subsets were "
              "cross-trained in the authors' own environment (max |dR^2| = "
              f"{xc.get('max_abs_diff', {}).get('r2', float('nan')):.1e}).",
              "- What remains *ours*: the noise model (per-gate depolarizing + "
              "analytic 2-bit readout flip, unitary folding for ZNE) and the "
              "probe subset sizes (17 calibration / 13 test rows) -- the paper "
              "simulates no noise, so absolute noisy RMSE values are our "
              "protocol's, while the noiseless floor is the authors' model "
              "accuracy.",
              ""]
    L += ["### 2. VQ-CNNI angular metrics (wrap handling)",
          "- Per-trial predictions are scored with the wrapped angular error "
          "`d = ((pred - phi + pi) mod 2pi) - pi` (vaqem_lib.wrapped_err).",
          "- `rmse` = mean over trials of `sqrt(mean_phi d^2)`; `rmse_std` = "
          "std over trials (same radian units); `mae` = mean |d|.",
          "- `swpe_db_median` (dB, per-trial median over phi) is reported "
          "alongside as the wrap-robust headline metric.",
          "- Earlier builds mixed `swpe_db_std` (dB units) into `rmse_std`, "
          "producing spurious ~pi-scale error bars; fixed in `_tag`.", ""]
    ae = rep.get("aeqip", {})
    gc = ae.get("gate_counts", {})
    dmc = ae.get("configs", {}).get("exact_dm_pgate", {})
    pred = dmc.get("eps_pred", {})
    ver = [r for r in ae.get("eps_validation", []) if r.get("role") == "fit"]
    fit_eps = ver[0]["eps_fit"] if ver else dmc.get("eps_fit_dm")
    L += ["### 3. AE-QIP effective-eps surrogate for per-gate noise",
          f"- Transpiled noisy gate counts: 1q g1={gc.get('g1')}, 2q "
          f"g2={gc.get('g2')}, 3q(ccx) g3={gc.get('g3')} "
          f"(G={ae.get('G_gates')}).",
          f"- Fitted eps (one exact-dm probe, TV-optimal): "
          f"**{fit_eps if fit_eps is None else round(fit_eps, 4)}**.",
          f"- First-principle estimates: bernoulli `1-(1-p)^G` = "
          f"{pred.get('eps_bernoulli', float('nan')):.4f}; coherence-product "
          f"bound = {pred.get('eps_coherence', float('nan')):.4f}.  Both "
          "OVER-estimate: errors on the unmeasured oracle register fold into "
          "the h-qubit readout marginal only partially -- hence eps is "
          "fitted, not derived from gate counts.",
          "- Held-out consistency (single eps for all s): TV residuals "
          + ", ".join(f"s={r['s']}: {r['tv']:.1e}"
                      for r in ae.get("eps_validation", []))
          + ".",
          "- Consequence for results: model-based mitigations (linv, "
          "eps-surrogate MLE) are evaluated against a *slightly "
          "misspecified* channel in the exact-dm config -- exactly the "
          "regime where learned distribution-level maps are expected to "
          "win; the analytic configs use the kernel as ground truth.", ""]
    return "\n".join(L)


def protocol_md(rep):
    a = rep.get("meta", {}).get("args", {})
    return "\n".join([
        "## Protocol",
        f"- Run: {rep.get('meta', {}).get('t_start')}  "
        f"(total {rep.get('meta', {}).get('t_total_s', float('nan')):.0f} s), "
        f"seed={a.get('seed')}, trials={a.get('trials')}, "
        f"calib/test probes={a.get('n_calib')}/{a.get('n_test')}, "
        f"map iters={a.get('map_iters')}.",
        "- Frozen noiseless decoders (per arm) + held-out probe grids; "
        "multinomial finite-shot sampling per trial "
        f"(S: AE-QIP {a.get('shots_aeqip')}, QRANN {a.get('shots_qrann')}, "
        f"VQ-CNNI {a.get('shots_vqcnni')}).  For QRANN the frozen decoder *is* "
        "the authors' observable (a linear functional of the measured pair's "
        "4-bin distribution), so nothing is fitted in that arm.",
        "- Methods: none / readout inversion (known & calibrated) / folded "
        "ZNE (richardson, poly1) / task-native MLE (AE-QIP) / D-VAQEM maps "
        "(linear & mlp; ce, l2, shot-aware mse) / decoder retraining.",
        "- Noise: AE-QIP analytic eps-shrinkage + readout flip, plus an "
        "exact Aer density-matrix config of the real GQAE circuit "
        "(per-gate depolarizing); QRANN = the authors' 5-qubit circuit on "
        "their alloy dataset, exact Aer density-matrix with per-gate "
        "depolarizing + analytic 2-bit readout flip and unitary folding "
        "(1/3/5); VQ-CNNI the original D-VAQEM exact simulator.", ""])


def report_md(rep, figs, main_md, summ_md):
    L = ["# D-VAQEM x QRANN x AE-QIP fusion PoC -- report",
         "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from "
         "`results/fusion_poc.json`.",
         "",
         protocol_md(rep),
         "## Headline (unmitigated vs best)",
         "",
         summ_md,
         "",
         "![RMSE panels](figures/fig_rmse_panels.png)",
         "",
         "![Gain heatmap](figures/fig_improvement_heat.png)",
         ""]
    for arm in ARM_ORDER:
        if arm not in rep:
            continue
        L += [f"## Arm: {ARM_TITLE[arm]}", ""]
        rows = [r for r in main_md if r["arm"] == arm]
        L += [md_table([{k: r[k] for k in ("config", "method", "rmse",
                                            "rmse_std", "mae",
                                            "gain_vs_none",
                                            "swpe_db_median")}
                        for r in rows]), ""]
        figmap = {"aeqip": ["fig_aeqip_ident.png", "fig_aeqip_eps.png"],
                  "qrann": ["fig_qrann_case.png"],
                  "vqcnni": ["fig_vqcnni_case.png"]}
        for f in figmap[arm]:
            if f in figs:
                L += [f"![{arm} illustration](figures/{f})", ""]
    L += [qrann_model_md(rep),
          caveats_md(rep),
          "## Reproduction",
          "",
          "```bash",
          "cd fusion_experiments",
          "python3 run_fusion_poc.py                 # full baseline (~8 min)",
          "python3 run_fusion_poc.py --quick         # fast smoke pass",
          "python3 make_report.py [--with-dm]        # this report + figures",
          "```",
          "",
          "No real-hardware backends were used; all quantum data come from "
          "exact simulators (Aer density-matrix / D-VAQEM analytic-exact).",
          ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="fusion PoC report generator")
    ap.add_argument("--results", default=os.path.join(HERE, "results",
                                                      "fusion_poc.json"))
    ap.add_argument("--with-dm", action="store_true",
                    help="also regenerate the exact-dm eps-quality figure "
                         "(~40 s of Aer density-matrix probes)")
    ap.add_argument("--no-taskfigs", action="store_true",
                    help="skip task-illustration figures (JSON-only outputs)")
    args = ap.parse_args()
    os.makedirs(FIGDIR, exist_ok=True)
    os.makedirs(TABDIR, exist_ok=True)
    with open(args.results) as f:
        rep = json.load(f)

    made_tabs, main_rows_, summ_rows_ = write_tables(rep)
    made_figs = []

    def fig(fn, name):
        path = os.path.join(FIGDIR, name)
        t0 = time.time()
        try:
            fn(rep, path)
            made_figs.append(name)
            print(f"  {name}  ({time.time() - t0:.1f}s)")
        except Exception as exc:                      # noqa: BLE001
            print(f"  WARNING: {name} failed: {exc!r}")

    fig(fig_rmse_panels, "fig_rmse_panels.png")
    fig(fig_gain_heat, "fig_improvement_heat.png")
    if not args.no_taskfigs:
        if "aeqip" in rep:
            fig(fig_aeqip_ident, "fig_aeqip_ident.png")
        if "vqcnni" in rep:
            fig(fig_vqcnni_case, "fig_vqcnni_case.png")
        if "qrann" in rep:
            fig(fig_qrann_case, "fig_qrann_case.png")
        if args.with_dm and "aeqip" in rep:
            fig(fig_aeqip_eps, "fig_aeqip_eps.png")

    with open(os.path.join(TABDIR, "validation_caveats.md"), "w") as f:
        f.write("# Validation & caveats (quantitative backing)\n\n")
        f.write(caveats_md(rep) + "\n")
    made_tabs.append("tables/validation_caveats.md")

    report = report_md(rep, set(made_figs), main_rows_,
                       md_table(summ_rows_))
    with open(os.path.join(HERE, "report.md"), "w") as f:
        f.write(report)
    print("tables:", ", ".join(made_tabs))
    print("figures:", ", ".join("figures/" + f for f in made_figs))
    print("report: report.md")


if __name__ == "__main__":
    main()
