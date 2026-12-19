"""
fusion_lib.py -- shared harness for the D-VAQEM x QRANN x AE-QIP fusion study.

One code path for three quantum tasks:

  * VQ-CNNI phase estimation     (D-VAQEM's original task, angle decoder,
                                  K = N+1 collective-imbalance sectors)
  * QRANN scalar regression      (Fig.1 QRAL/QPL surrogate, K = 4 pooled bits)
  * AE-QIP inner-product readout (QAE output histogram, K = 2^h)

Every task adapter produces the same calibration object::

    {"probes":   (B,)   known probe values x_i (phase / input / inner product)
     "pm_clean": (B,K)  noiseless output distributions
     "pm_noisy": {fold: (B,K)} noisy output distributions (fold=1 default)
     "K":        histogram width}

plus a frozen decoder.  The mitigation layer is task agnostic -- it only ever
sees (B,K) arrays -- and reuses D-VAQEM's machinery directly:
``vaqem_methods.LinearMap`` / ``MlpMap`` are dimension-generic (they are built
from the data width K inside ``train_map``), ``sample_dist`` does multinomial
shot noise, and ``zne_extrapolate`` / ``mitigator_linv`` accept arbitrary
distributions / confusion matrices.  What is *not* reusable as-is is the
decoder: D-VAQEM's is an angle decoder (2-d L2-normalised head + arctan2),
while regression-style tasks need a scalar head.  ``dec_*`` below is the
scalar-head analogue, including a manual value+grad pair so the shot-aware
delta-method MSE objective transfers unchanged.
"""

import json
import os
import sys
import time

import numpy as np
import autograd
import autograd.numpy as anp

DVAQEM_CODE = "/home/yqc/github/D-VAQEM/code"
AEQIP_DIR = ("/home/yqc/github/VAQEM/"
             "Image_similarity_quantum_algorithm_and_its_application_in_"
             "image_retrieval_system/Q_img_retrieval")
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

for _p in (DVAQEM_CODE, AEQIP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vaqem_lib as vl          # noqa: E402
import vaqem_methods as vm      # noqa: E402


# ======================================================================
# exact noise kernels on K-dim histograms
# ======================================================================
def readout_confusion(nbits, q):
    """Confusion matrix of independent bit-flip readout error on ``nbits``.

    Entry [y', y] = prod_b P(bit_b reads y'_b | y_b), so p_noisy = K @ p and
    for row-batches Y_noisy = Y @ K.T.  For h measured qubits this is the
    2^h-dimensional generalisation of D-VAQEM's sector flip kernel
    ``vl.m_flip_kernel`` (which aggregates to fixed Hamming weight).
    """
    m = np.array([[1.0 - q, q], [q, 1.0 - q]])
    K = np.array([[1.0]])
    for _ in range(int(nbits)):
        K = np.kron(K, m)
    return K


def apply_readout(P, q):
    """Row-batch readout flip: (B,K) @ K_conf.T."""
    nbits = int(round(np.log2(np.asarray(P).shape[-1])))
    return np.asarray(P) @ readout_confusion(nbits, q).T


def probs_vec_from_data(probs, K):
    """Aer save_probabilities payload (hex-keyed dict or list) -> (K,) vector
    with entry y = probability of computational-basis outcome y (little-endian
    in the qargs order passed to save_probabilities)."""
    if isinstance(probs, dict):
        return np.asarray([float(probs.get("0x%x" % y, 0.0))
                           for y in range(int(K))], dtype=float)
    return np.asarray(probs, dtype=float)



def depol_shrink(P, eps):
    """Exact effect of a global depolarising channel of strength eps on the
    measured distribution: p -> (1-eps) p + eps/K (K = histogram width)."""
    P = np.asarray(P, dtype=float)
    K = P.shape[-1]
    return (1.0 - eps) * P + eps / K


def eps_from_gate(p_gate, n_gates):
    """Effective final-state depolarising strength of ``n_gates`` independent
    depolarising channels of strength ``p_gate``: the non-identity Pauli
    weight survives each channel with factor (1-p), giving eps = 1-(1-p)^G."""
    return 1.0 - (1.0 - float(p_gate)) ** int(n_gates)


# ======================================================================
# scalar-head frozen decoder  (regression analogue of vl.net_batch)
# ======================================================================
DEC_HIDDEN = (16, 8)


def dec_shapes(K, hidden=DEC_HIDDEN):
    h1, h2 = hidden
    return [(h1, K), (h1,), (h2, h1), (h2,), (h2,), (1,)]


def dec_unpack(flat, K, hidden=DEC_HIDDEN):
    """flat -> [W1 (h1,K), b1, W2 (h2,h1), b2, w3 (h2,), b3 scalar]; Box-safe."""
    from autograd.tracer import Box
    flat = flat if isinstance(flat, Box) else np.asarray(flat, dtype=float)
    flat = anp.reshape(flat, -1)
    out, off = [], 0
    for shp in dec_shapes(K, hidden):
        sz = int(np.prod(shp))
        chunk = flat[off:off + sz]
        out.append(chunk[0] if sz == 1 else anp.reshape(chunk, shp))
        off += sz
    return out


def _ss(x):
    return x / (1.0 + anp.abs(x))


def dec_value(q, params):
    """Batched scalar-head forward pass: (B,K) -> (B,), autograd-safe."""
    W1, b1, W2, b2, w3, b3 = params
    h1 = _ss(anp.matmul(q, anp.transpose(W1)) + b1)
    h2 = _ss(anp.matmul(h1, anp.transpose(W2)) + b2)
    return anp.matmul(h2, w3) + b3


def dec_value_grad(q, params):
    """y_hat and the exact gradient g = d y_hat / d q, batched, pure numpy.

    Manual chain rule through  y = w3.ss(W2.ss(W1 q + b1) + b2) + b3:
        g = W1^T [ d1 * ( W2^T (w3 * d2) ) ],   d = ss'(z) = 1/(1+|z|)^2
    the same role ``vm.decoder_value_grad`` plays for the angle decoder: it
    feeds the delta-method variance of the shot-aware 'mse' objective.
    """
    W1, b1, W2, b2, w3, b3 = params
    q = np.asarray(q, dtype=float)
    q = q[None, :] if q.ndim == 1 else q
    w3 = np.asarray(w3).reshape(-1)
    b3 = float(np.asarray(b3).reshape(-1)[0])
    z1 = q @ W1.T + b1
    a1 = z1 / (1.0 + np.abs(z1))
    d1 = 1.0 / (1.0 + np.abs(z1)) ** 2
    z2 = a1 @ W2.T + b2
    a2 = z2 / (1.0 + np.abs(z2))
    d2 = 1.0 / (1.0 + np.abs(z2)) ** 2
    y = a2 @ w3 + b3
    u = (w3 * d2) @ W2                   # (B, h1)
    g = (d1 * u) @ W1                    # (B, K)
    return y, g


def train_task_decoder(H, t, K=None, hidden=DEC_HIDDEN, iters=800, lr=8e-3,
                       seed=0, l2=1e-5, verbose=False):
    """Fit y_hat = D(p) on noiseless (histogram, target) pairs by plain MSE.

    H : (B,K) clean distributions; t : (B,) targets.  Returns a decoder dict
    compatible with :func:`dec_value_grad` and :func:`dec_predict`.
    """
    H = np.asarray(H, dtype=float)
    t = np.asarray(t, dtype=float)
    K = H.shape[-1] if K is None else int(K)
    rng = np.random.RandomState(seed)
    scale = np.sqrt(2.0 / K)
    flat = np.concatenate([
        scale * rng.randn(hidden[0], K).reshape(-1), np.zeros(hidden[0]),
        scale * rng.randn(hidden[1], hidden[0]).reshape(-1),
        np.zeros(hidden[1]),
        scale * rng.randn(hidden[1]), np.zeros(1)])

    def cost(f):
        pred = dec_value(anp.asarray(H), dec_unpack(f, K, hidden))
        return anp.mean((pred - t) ** 2) + l2 * anp.sum(f ** 2)

    grad = autograd.grad(cost)
    opt = vl.Adam(lr=lr)
    for it in range(iters):
        g = np.clip(np.nan_to_num(grad(flat)), -1e6, 1e6)
        flat = opt.step(flat, g)
        if verbose and (it % max(1, iters // 4) == 0 or it == iters - 1):
            print(f"    [decoder] iter {it:5d} loss {float(cost(flat)):.3e}",
                  flush=True)
    params = dec_unpack(flat, K, hidden)
    pred = np.asarray(dec_value(anp.asarray(H), params))
    rmse = float(np.sqrt(np.mean((pred - t) ** 2)))
    return {"K": K, "hidden": hidden, "flat": np.asarray(flat).copy(),
            "params": [np.asarray(a).copy() for a in params],
            "train_rmse": rmse, "iters": iters}


def dec_linear(coef, name="observable", train_rmse=0.0):
    """Frozen decoder that *is* a linear functional of the K-bin distribution.

    Needed by the QRANN arm: the authors' model output is the observable
    ``SparsePauliOp.from_list([("IZZII", 2)])`` = 2*Z_2 Z_3, which is exactly
    ``p @ coef`` on the pooled pair's 4-bin distribution (coef = 2*(-1)^parity).
    So the frozen decoder *is* the paper's observable -- no classical head is
    introduced anywhere in that arm.
    """
    coef = np.asarray(coef, dtype=float).reshape(-1)
    return {"kind": "linear", "coef": coef, "K": int(coef.size),
            "hidden": (), "name": name, "params": None,
            "train_rmse": float(train_rmse)}


def dec_value_grad_dec(decoder, q):
    """:func:`dec_value_grad` dispatched on the decoder kind."""
    if decoder.get("kind") == "linear":
        q = np.asarray(q, dtype=float)
        q = q[None, :] if q.ndim == 1 else q
        c = np.asarray(decoder["coef"], dtype=float)
        return q @ c, np.tile(c, (q.shape[0], 1))
    return dec_value_grad(q, decoder["params"])


def dec_predict(decoder, q):
    q = np.asarray(q, dtype=float)
    y, _ = dec_value_grad_dec(decoder, q)
    return y



# ======================================================================
# mitigation-map training (ce | l2 | mse) -- task-agnostic
# ======================================================================
def train_task_map(data, map_kind, probes, loss="ce", iters=400, lr=5e-2,
                   lam=1.0, shots=None, decoder=None, hidden=(8, 8),
                   scale=0.02, seed=0, val_frac=0.25, verbose=False,
                   psi0=None):
    """Fit M_psi on calibration pairs (noisy y(x_i), clean t(x_i)).

    Mirrors ``vm.train_map`` but (i) takes the probe values as plain scalar
    targets for the shot-aware 'mse' loss with the *scalar-head* decoder, and
    (ii) works for any histogram width K (LinearMap(K-1)/MlpMap(K-1) are
    exactly K x K maps -- D-VAQEM builds them from the data width itself).
    """
    probes = np.asarray(probes, dtype=float)
    order = np.argsort(probes)
    probes = probes[order]
    fold = min(data["pm_noisy"])
    y = np.asarray(data["pm_noisy"][fold], dtype=float)[order]
    t = np.asarray(data["pm_clean"], dtype=float)[order]
    B, K = y.shape
    rng = np.random.RandomState(seed)
    mp = (vm.LinearMap(K - 1) if map_kind == "linear"
          else vm.MlpMap(K - 1, hidden=hidden, rng=rng, scale=scale))
    psi = mp.p0.copy() if psi0 is None else np.asarray(psi0, dtype=float).copy()

    if loss == "mse" and decoder is None:
        raise ValueError("loss='mse' needs the frozen decoder")

    n_val = int(round(val_frac * B)) if val_frac > 0 else 0
    if B - n_val < 5 or n_val < 2:
        n_val = 0
    if n_val == 0:
        idx_tr, idx_va = np.arange(B), None
    else:
        step = max(2, B // n_val)
        idx_va = np.arange(0, B, step)[:n_val]
        idx_tr = np.setdiff1d(np.arange(B), idx_va)

    def make_f(idx):
        y_, t_, pr_ = y[idx], t[idx], probes[idx]
        B_ = float(len(idx))

        def f_ce(p):
            q = mp.apply(y_, p)
            neg = anp.sum(anp.maximum(-q, 0.0) ** 2) / B_
            return (-anp.sum(t_ * anp.log(vm._smooth_pos(q))) / B_
                    + lam * neg)

        def f_l2(p):
            return anp.sum((mp.apply(y_, p) - t_) ** 2) / B_

        def f_mse(p):
            q = mp.apply(y_, p)
            pred = dec_value_dec(decoder, q)
            bias = anp.mean((pred - pr_) ** 2)
            if not shots:
                return bias
            gq = dec_grad_box_dec(decoder, q)            # (B_,K) dpred/dq
            if map_kind == "linear":
                c = anp.matmul(gq, anp.transpose(mp.matrix(p)))
            else:
                _, Jm = vm.mlp_map_value_jac(y_, mp._unpack(p))
                c = anp.sum(Jm * gq[:, None, :], axis=-1)
            cy = anp.sum(c * y_, axis=1)
            var = (anp.sum(c ** 2 * y_, axis=1) - cy ** 2) / shots
            return bias + lam * anp.mean(var)
        return {"ce": f_ce, "l2": f_l2, "mse": f_mse}[loss]

    f_tr = make_f(idx_tr)
    f_va = make_f(idx_va) if idx_va is not None else None
    grad = autograd.grad(f_tr)
    opt = vl.Adam(lr=lr)
    best = (np.inf, psi.copy())
    for it in range(iters):
        g = np.clip(np.nan_to_num(grad(psi)), -1e6, 1e6)
        psi = opt.step(psi, g)
        if f_va is not None and (it % 20 == 0 or it == iters - 1):
            v = float(f_va(psi))
            if np.isfinite(v) and v < best[0]:
                best = (v, psi.copy())
        if verbose and (it % max(1, iters // 4) == 0 or it == iters - 1):
            print(f"    [{map_kind}/{loss}] iter {it:5d} "
                  f"train {float(f_tr(psi)):.4e}", flush=True)
    if f_va is not None:
        psi = best[1]
    return mp, psi, {"iters": iters, "lr": lr, "loss": loss, "shots": shots,
                     "val_loss": best[0] if f_va is not None else None,
                     "n_params": int(np.asarray(psi).size)}


def _dec_grad_box(q, dparams):
    """autograd-traceable d dec_value / d q via the analytic chain rule."""
    W1, b1, W2, b2, w3, b3 = dparams
    z1 = anp.matmul(q, anp.transpose(W1)) + b1
    a1 = _ss(z1)
    d1 = 1.0 / (1.0 + anp.abs(z1)) ** 2
    z2 = anp.matmul(a1, anp.transpose(W2)) + b2
    d2 = 1.0 / (1.0 + anp.abs(z2)) ** 2
    u = anp.matmul(w3 * d2, W2)                # (B, h1)
    return anp.matmul(u * d1, W1)              # (B, K)


def dec_value_dec(decoder, q):
    """Batched forward pass, dispatched on the decoder kind (autograd-safe:
    no ``asarray`` on the traced argument)."""
    if decoder.get("kind") == "linear":
        return anp.matmul(q, np.asarray(decoder["coef"], dtype=float))
    return dec_value(q, decoder["params"])


def dec_grad_box_dec(decoder, q):
    """(B,K) d dec_value / d q, dispatched on the decoder kind."""
    if decoder.get("kind") == "linear":
        c = np.asarray(decoder["coef"], dtype=float)
        return anp.tile(c, (q.shape[0], 1))
    return _dec_grad_box(q, decoder["params"])


def mitigator_learned_task(mp, psi):
    return vm.mitigator_learned(mp, psi)



# ======================================================================
# baselines
# ======================================================================
def mitigator_linv_known(Kconf, alpha=1e-6):
    """Linear inversion with the *known* confusion matrix (readout-only)."""
    return vm.mitigator_linv(np.asarray(Kconf, dtype=float), alpha=alpha)


def mitigator_linv_calib(Y, T, alpha=1e-6):
    """Calibration-matrix inversion (Tann et al. style): least-squares A with
    Y @ A ~ T on the calibration grid, applied unconstrained."""
    Y = np.asarray(Y, dtype=float)
    T = np.asarray(T, dtype=float)
    A = np.linalg.pinv(Y.T @ Y + alpha * np.eye(Y.shape[1])) @ (Y.T @ T)

    def fn(y):
        return np.asarray(y, dtype=float) @ A
    return vm.Mitigator("linv_calib", fn, {"alpha": alpha})


def retrain_task_decoder(data, decoder, probes, shots=None, iters=600,
                         lr=8e-3, seed=0, fold=None):
    """PRR-style baseline: retrain the frozen decoder on *noisy* calibration
    data with clean labels (same resource as D-VAQEM, spent on the decoder)."""
    fold = min(data["pm_noisy"]) if fold is None else int(fold)
    y = np.asarray(data["pm_noisy"][fold], dtype=float)
    t = np.asarray(probes, dtype=float)
    order = np.argsort(t)
    if decoder.get("kind") == "linear":
        # same functional form (the observable), coefficients refit by
        # least squares on the noisy calibration data -- no architecture change
        A = y[order]
        b = t[order]
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        resid = A @ coef - b
        return dec_linear(coef, name="retrained_observable",
                          train_rmse=float(np.sqrt(np.mean(resid ** 2))))
    return train_task_decoder(y[order], t[order], K=decoder["K"],
                              hidden=decoder["hidden"], iters=iters, lr=lr,
                              seed=seed)


# ======================================================================
# generic finite-shot evaluation
# ======================================================================
def eval_task(pm_noisy, truth, decoder, mitigator=None, shots=None,
              n_trials=1, seed=0):
    """Sample -> mitigate -> decode -> RMSE/MAE, averaged over trials."""
    pm_noisy = np.asarray(pm_noisy, dtype=float)
    truth = np.asarray(truth, dtype=float)
    rng = np.random.RandomState(seed)
    out, preds_all = [], []
    for _ in range(max(1, n_trials)):
        y = pm_noisy if not shots else vm.sample_dist(pm_noisy, shots, rng)
        p = y if mitigator is None else mitigator(y)
        pred = dec_predict(decoder, vm._renorm(p))
        d = pred - truth
        out.append({"rmse": float(np.sqrt(np.mean(d ** 2))),
                    "mae": float(np.mean(np.abs(d))),
                    "max_ae": float(np.max(np.abs(d)))})
        preds_all.append(pred)
    agg = {k: float(np.mean([r[k] for r in out])) for k in out[0]}
    agg["rmse_std"] = float(np.std([r["rmse"] for r in out]))
    agg["rmse_trials"] = [r["rmse"] for r in out]
    agg["method"] = getattr(mitigator, "name", "none")
    agg["shots"] = shots
    agg["n_trials"] = int(max(1, n_trials))
    agg["pred"] = np.asarray(preds_all).mean(axis=0)
    return agg


def total_variation(P, Q):
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    return float(np.max(np.sum(np.abs(P - Q), axis=-1) / 2.0))


def save_json(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_jsonable)
    return path


def _jsonable(o):
    if isinstance(o, (np.ndarray, np.generic)):
        return o.tolist()
    if isinstance(o, dict):
        return {str(k): v for k, v in o.items()}
    raise TypeError(str(type(o)))


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

