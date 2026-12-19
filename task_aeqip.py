"""
task_aeqip.py -- AE-QIP adapter for the fusion harness.

Task: estimate the cosine similarity s = x1.x2 (unit-norm image vectors) from
the h-bit output histogram of the QFT-based quantum amplitude estimation
circuit ``ae_qip_fixed.GQAE_layer`` (K = 2^h bins).

Why the mitigation study is cheap and exact here
------------------------------------------------
``af.qae_dist(s, h)`` gives the *exact analytic* noiseless histogram P(y|s)
(Fejer kernel of the two QAE phase branches).  The two dominant NISQ error
mechanisms then act on the histogram through exact, closed-form kernels:

  * per-gate depolarising noise of strength p over the G-gate QAE circuit is
    modelled as an effective final-state depolarising channel
        eps = 1 - (1-p)^G ,      P -> (1-eps) P + eps / K
    (validated against Aer density-matrix simulation, ``dm_exact_hists``);
  * readout bit-flips of rate q on the h measured bits act through the
    2^h x 2^h confusion matrix ``fl.readout_confusion``.

Both are linear maps on the histogram -- exactly the object D-VAQEM's
distribution-level mitigation is built for -- so calibration/noisy/test data
are generated analytically, and a handful of density-matrix runs (h <= 3,
~4 s each) suffice to validate the eps model.  The frozen decoder is the
scalar-head MLP s_hat = D(P) (trained noiseless), the natural regression
analogue of the VQ-CNNI angle decoder; ``mle_s`` provides the task-native
(non-learned) ideal and oracle MLE baselines.
"""

import numpy as np

import fusion_lib as fl
import ae_qip_fixed as af

H_DEFAULT = 3
N_ORACLE = 4                    # af.GQAE_layer(orcal_qubit=4, aux_qubit=h)
# AE-QIP native domain: the paper's UCRM state-prep tree (get_degree/Us_gate)
# is EXACT only for non-negative feature vectors (sin(arccos(x)) >= 0 kills
# signs of half the components).  x1 > 0 is fixed; a non-negative unit x2 with
# x1.x2 = s exists for s >= ~0.102, and real image-feature cosines live in
# this band (the paper's own x2 rows span s ~ [0.48, 0.98]).  Probing outside
# it silently loads a different state (s' != s).
S_LO, S_HI = 0.15, 0.98


# ----------------------------------------------------------------------
# analytic data generation
# ----------------------------------------------------------------------
def s_probe_grid(n, offset=False):
    """Calibration / test probe values in [S_LO, S_HI].  offset=True gives the
    midpoints of an n-fold split (strictly inside, disjoint from calib)."""
    if offset:
        step = (S_HI - S_LO) / n
        return S_LO + step * (np.arange(n) + 0.5)
    return np.linspace(S_LO, S_HI, n)


def clean_hists(s_list, h=H_DEFAULT):
    """Exact noiseless QAE histograms, (B, 2^h).  Rows renormalised: guards a
    qae_dist fallback that undercounts when a comb lands exactly on a bin."""
    P = af.qae_dist(np.asarray(s_list, dtype=float), h)
    return P / P.sum(axis=1, keepdims=True)


def noisy_hists(P, eps=0.0, q=0.0):
    """Exact noisy histogram: final depolarisation eps then readout flip q."""
    P = np.asarray(P, dtype=float)
    if eps > 0:
        P = fl.depol_shrink(P, eps)
    if q > 0:
        P = fl.apply_readout(P, q)
    return P


def build_case(s_calib, s_test, h=H_DEFAULT, eps=0.0, q=0.0):
    """Calibration object in the shared fusion format (+ test split)."""
    P_cal = clean_hists(s_calib, h)
    P_test = clean_hists(s_test, h)
    return {"probes": np.asarray(s_calib, dtype=float),
            "pm_clean": P_cal,
            "pm_noisy": {1: noisy_hists(P_cal, eps, q)},
            "test_probes": np.asarray(s_test, dtype=float),
            "pm_test_clean": P_test,
            "pm_test_noisy": {1: noisy_hists(P_test, eps, q)},
            "K": 2 ** h, "h": h, "noise": {"eps": eps, "q": q}}


def build_decoder(h=H_DEFAULT, n_train=1600, seed=0, iters=6000, lr=1e-2,
                  hidden=(64, 32), verbose=False):
    """Frozen noiseless decoder s_hat = D(P), trained on dense i.i.d. s ~
    U(S_LO, S_HI) samples (a sparse grid lets the MLP oscillate between
    nodes)."""
    rng = np.random.RandomState(seed + 12345)
    s = np.sort(rng.uniform(S_LO, S_HI, n_train))
    H = clean_hists(s, h)
    dec = fl.train_task_decoder(H, s, hidden=hidden, iters=iters, lr=lr,
                                seed=seed, verbose=verbose)
    dec["train_probes"] = s
    return dec


# ----------------------------------------------------------------------
# MLE baselines (task-native, non-learned)
# ----------------------------------------------------------------------
_COARSE = np.linspace(-0.9999, 0.9999, 1001)


def mle_s(P_rows, h=H_DEFAULT, eps=0.0, q=0.0, n_fine=401, halfwidth=0.004):
    """Grid MLE of s per histogram row, model = noisy_hists(qae_dist(.)).

    eps=q=0 -> 'ideal' MLE (no noise knowledge, biased under noise);
    eps,q at the true values -> 'oracle' MLE (exact noise forward model).
    """
    P_rows = np.atleast_2d(np.asarray(P_rows, dtype=float))
    Lc = np.log(np.maximum(noisy_hists(clean_hists(_COARSE, h), eps, q),
                           1e-300))
    out = np.empty(len(P_rows))
    for i, c in enumerate(P_rows):
        c = np.clip(c, 0, None)
        c = c / max(c.sum(), 1e-30)
        s0 = _COARSE[int(np.argmax(Lc @ c))]
        fine = np.linspace(max(-1.0, s0 - halfwidth),
                           min(1.0, s0 + halfwidth), n_fine)
        Lf = np.log(np.maximum(noisy_hists(clean_hists(fine, h), eps, q),
                               1e-300))
        out[i] = fine[int(np.argmax(Lf @ c))]
    return out


# ----------------------------------------------------------------------
# exact density-matrix validation of the eps model (h <= 3, ~4 s / probe)
# ----------------------------------------------------------------------
def x2_for_s(s):
    """Non-negative unit vector with e.x2 = s exactly (e = x1/|x1| > 0).

    u = onehot(argmin e) - e_min*e is orthogonal to e and minimises the
    negative excursion, so x2 = s*e + sqrt(1-s^2)*u >= 0 for s >= ~0.102
    (and loading through the UCRM tree is then EXACT).  Deterministic."""
    e = af.x1 / np.linalg.norm(af.x1)
    m = int(np.argmin(e))
    u = np.zeros_like(e)
    u[m] = 1.0
    u -= e[m] * e
    u /= np.linalg.norm(u)
    s = float(np.clip(s, -1.0, 1.0))
    return s * e + np.sqrt(max(0.0, 1.0 - s * s)) * u


def dm_gate_count(h=H_DEFAULT):
    """(n_1q, n_2q, n_3q) noisy gates of the transpiled GQAE circuit."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    params = af.get_degree(af.x1, af.x2[0])
    qc = transpile(af.GQAE_layer(N_ORACLE, h, params),
                   AerSimulator(method="density_matrix"),
                   optimization_level=1)
    ops = qc.count_ops()
    two = {"cx", "cz", "swap", "cu", "cp", "crx", "cry", "crz", "rxx",
           "ryy", "rzz"}
    three = {"ccx", "mcx", "rccx", "c3x"}
    skip = {"measure", "barrier", "id", "reset"}
    g3 = sum(v for k, v in ops.items() if k in three)
    g2 = sum(v for k, v in ops.items() if k in two)
    g1 = sum(v for k, v in ops.items()
             if k not in two and k not in three and k not in skip)
    return g1, g2, g3


def eps_predictions(g1, g2, g3, p_gate):
    """First-principles effective-eps estimates to bracket the fitted eps.

    * ``eps_bernoulli`` ("any gate fails"):  1 - (1-p)^G.
    * ``eps_coherence``: an n-qubit depolarizing(p) error shrinks every
      off-diagonal density-matrix element by (1 - p*4^n/(4^n-1)); the product
      over all transpiled gates bounds how much of the clean signal can
      survive.  Both are *upper* bounds on the effective eps of the h-qubit
      readout marginal: errors acting on the unmeasured oracle register fold
      into the measured distribution only partially, so the eps fitted from
      one exact-dm probe (report caveat) typically comes out smaller.
    """
    G = int(g1) + int(g2) + int(g3)
    shrink = ((1.0 - p_gate * 4.0 / 3.0) ** g1 *
              (1.0 - p_gate * 16.0 / 15.0) ** g2 *
              (1.0 - p_gate * 64.0 / 63.0) ** g3)
    return {"eps_bernoulli": float(1.0 - (1.0 - p_gate) ** G),
            "eps_coherence": float(1.0 - shrink),
            "g1": int(g1), "g2": int(g2), "g3": int(g3), "G": G}


def dm_exact_hist(s, h=H_DEFAULT, p_gate=0.0):
    """Exact output histogram from Aer density-matrix simulation of the real
    GQAE circuit with per-gate depolarising noise p_gate.  Readout flips are
    applied analytically afterwards (classical post-processing, equivalent)."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    params = af.get_degree(af.x1, x2_for_s(s))
    qc = af.GQAE_layer(N_ORACLE, h, params)
    qc = qc.remove_final_measurements(inplace=False)
    qc = qc.decompose().decompose()   # flatten Us_layer / c_Ug_gate customs
    qc.save_probabilities(list(range(h)))
    # Transpile against the CLEAN dm target: it keeps ccx (mcphase[2q] -> cp,
    # cu -> cx+1q) at ~35k gates.  Transpiling against a noise-restricted
    # basis would explode ccx into ~20x more cx gates and bias eps_eff.
    clean_backend = AerSimulator(method="density_matrix")
    qct = transpile(qc, clean_backend, optimization_level=1)
    if p_gate > 0:
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(
            depolarizing_error(p_gate, 1),
            ["u", "u1", "u2", "u3", "rx", "ry", "rz", "p", "h", "s", "sdg",
             "t", "tdg", "sx", "x", "y", "z", "id"])
        nm.add_all_qubit_quantum_error(
            depolarizing_error(p_gate, 2),
            ["cx", "cz", "swap", "cu1", "cp", "crx", "cry", "crz"])
        nm.add_all_qubit_quantum_error(
            depolarizing_error(p_gate, 3), ["ccx"])
        backend = AerSimulator(method="density_matrix", noise_model=nm)
    else:
        backend = clean_backend
    res = backend.run(qct).result()
    return fl.probs_vec_from_data(res.data(0)["probabilities"], 2 ** h)



def fit_eps(s_ref, h=H_DEFAULT, p_gate=2e-6, n_grid=200):
    """Effective shrinkage eps whose analytic kernel best matches the exact
    per-gate dm histogram at ``s_ref``.  (A gate-count heuristic eps is too
    crude here: gates on the unmeasured oracle register do not fold into a
    single final depolarising channel.)"""
    exact = dm_exact_hist(s_ref, h, p_gate)
    Pc = clean_hists([s_ref], h)
    grid = np.linspace(0.0, 0.999, n_grid)
    tvs = np.array([fl.total_variation(exact[None, :],
                                       noisy_hists(Pc, e, 0.0))
                    for e in grid])
    i = int(np.argmin(tvs))
    return float(grid[i]), float(tvs[i])


def validate_eps_model(h=H_DEFAULT, p_gate=2e-6, s_ref=0.5,
                       s_vals=(0.2, 0.95), verbose=True):
    """Fit eps on ONE reference probe from exact dm data, then check that the
    same single-parameter analytic kernel describes the other probes too
    (consistency of the fast surrogate used by the analytic configs)."""
    eps, tv_ref = fit_eps(s_ref, h, p_gate)
    g1, g2, g3 = dm_gate_count(h)
    pred = eps_predictions(g1, g2, g3, p_gate)
    rows = [{"s": float(s_ref), "eps_fit": eps, "tv": tv_ref,
             "role": "fit", "eps_pred": pred}]
    if verbose:
        print(f"  s={s_ref:+.2f} [fit]   eps_fit={eps:.4f}  TV={tv_ref:.2e}"
              f"   (first-principle eps: bernoulli={pred['eps_bernoulli']:.4f}"
              f" coherence={pred['eps_coherence']:.4f}, "
              f"G={pred['G']} noisy gates)", flush=True)
    for s in s_vals:
        exact = dm_exact_hist(s, h, p_gate)
        model = noisy_hists(clean_hists([s], h), eps, 0.0)[0]
        tv = fl.total_variation(exact[None, :], model[None, :])
        rows.append({"s": float(s), "eps_fit": eps, "tv": tv, "role": "check",
                     "exact": exact, "model": model})
        if verbose:
            print(f"  s={s:+.2f} [check] eps_fit={eps:.4f}  TV={tv:.2e}",
                  flush=True)
    return rows


def dm_exact_hists(s_list, h=H_DEFAULT, p_gate=0.0, q=0.0):
    """Exact per-gate dm histograms for a list of probes (+ analytic readout
    flips, which are exactly equivalent classical post-processing)."""
    out = np.stack([dm_exact_hist(s, h, p_gate)
                    for s in np.atleast_1d(np.asarray(s_list, float))])
    if q > 0:
        out = fl.apply_readout(out, q)
    return out


def build_case_dm(s_calib, s_test, h=H_DEFAULT, p_gate=0.0, q=0.0):
    """Same schema as :func:`build_case`, but the noisy histograms come from
    exact density-matrix simulation of the *real* GQAE circuit with per-gate
    depolarising noise (the honest arm; ~4 s per probe at h=3)."""
    P_cal = clean_hists(s_calib, h)
    P_test = clean_hists(s_test, h)
    return {"probes": np.asarray(s_calib, dtype=float),
            "pm_clean": P_cal,
            "pm_noisy": {1: dm_exact_hists(s_calib, h, p_gate, q)},
            "test_probes": np.asarray(s_test, dtype=float),
            "pm_test_clean": P_test,
            "pm_test_noisy": {1: dm_exact_hists(s_test, h, p_gate, q)},
            "K": 2 ** h, "h": h,
            "noise": {"p_gate": p_gate, "q": q, "mode": "dm"}}

