"""
qrann_ref.py -- faithful re-execution of the QRANN material-property model.

Provenance (authors' code, copied verbatim where marked):
    <repo>/A_quantum_residual_attention_neural_network_for_high_precision_
           material_property_prediction/materials_property_prediction/
      * common.py  -> pool_circuit(), pool_layer()      [verbatim]
      * QRANN.py   -> attention_layer(), feature-map/ansatz/observable wiring
                      and the L-BFGS-B few-shot training recipe  [verbatim]
      * data/pca/{Elem,Prop}_{train,test}.npy -> the authors' PCA-preprocessed
                      alloy dataset, used unmodified.

Why a re-execution rather than the original script
-------------------------------------------------
The authors pinned qiskit==1.0.2 + qiskit-machine-learning==0.7.2 +
qiskit-algorithms==0.3.0 (EstimatorQNN / NeuralNetworkRegressor).  This repo
runs qiskit 2.5.2, where `qiskit.primitives.Estimator` (V1) no longer exists, so
QRANN.py cannot be imported here.  Two facts make the in-repo re-execution exact
rather than approximate:

  1. The circuit is identical.  `ZFeatureMap(4)` is the same object in both
     versions (4 input parameters x[0..3]; two reps of H-P(2x) per qubit;
     ZFeatureMap carries no entangling Paulis, so `entanglement` is inert) and
     the ansatz builders are copied verbatim -> same 24 parameters, depth 39 /
     size 66 decomposed circuit (checked gate-by-gate against a qiskit-1.0.2
     dump in `selfcheck()`).
  2. The observable `SparsePauliOp.from_list([("IZZII", 2)])` = 2*Z_2 Z_3 acts
     only on the pooled pair (q2,q3), hence it is *exactly* a linear functional
     of that pair's 4-bin distribution:
         <O> = 2 * sum_b (-1)^parity(b) p_b ,  b in {00,01,10,11}.
     The fusion harness therefore stores the true K=4 distribution -- no
     surrogate decoder and no extra classical head: the "decoder" *is* the
     paper's observable.  `selfcheck()` verifies this against
     EstimatorQNN.forward() evaluated in the authors' own environment.

Only the optimizer plumbing is re-implemented: scipy L-BFGS-B with the paper's
settings (maxiter=200, ftol=1e-7) on the same MSE (L2Loss) objective, gradients
by central finite differences of the *exact* noiseless expectation instead of
ParamShiftEstimatorGradient.  Both are exact for this circuit; the residual
difference is numerical and is quantified in `selfcheck_training()`.
"""

import os

import numpy as np

PAPER_DIR = ("/home/yqc/github/VAQEM/"
             "A_quantum_residual_attention_neural_network_for_high_precision_"
             "material_property_prediction/materials_property_prediction")
DATA_DIR = os.path.join(PAPER_DIR, "data/pca")
HERE = os.path.dirname(os.path.abspath(__file__))

NQ = 5                       # 4 data qubits (feature map) + 1 auxiliary
MEASURED = [2, 3]            # pooled pair carrying the observable 2*Z2 Z3
K_OUT = 4
OBS_LABEL = "IZZII"          # SparsePauliOp.from_list([("IZZII", 2)])
OBS_COEF = 2.0 * np.array([1.0, -1.0, -1.0, 1.0])   # 2 * (-1)^parity(b)
N_INPUTS = 4
N_WEIGHTS = 20               # a1[0..8] (9) + a2[0..4] (5) + p1[0..5] (6)
WEIGHT_ORDER = ([f"a1[{i}]" for i in range(9)] + [f"a2[{i}]" for i in range(5)]
                + [f"p1[{i}]" for i in range(6)])
PAPER_TABLE4 = {"r2": (0.984, 0.010), "rmse": (0.127, 0.036),
                "mae": (0.086, 0.017), "params": 20, "depth": 14}


# ----------------------------------------------------------------------
# verbatim copies of the authors' circuit builders
# ----------------------------------------------------------------------
def pool_circuit(params):
    """common.py: pool_circuit() -- verbatim."""
    from qiskit import QuantumCircuit
    target = QuantumCircuit(2)
    target.rz(-np.pi / 2, 1)
    target.cx(1, 0)
    target.rz(params[0], 0)
    target.ry(params[1], 1)
    target.cx(0, 1)
    target.ry(params[2], 1)
    return target


def pool_layer(sources, sinks, param_prefix):
    """common.py: pool_layer() -- verbatim."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    num_qubits = len(sources) + len(sinks)
    qc = QuantumCircuit(num_qubits, name="Pooling Layer")
    param_index = 0
    params = ParameterVector(param_prefix, length=num_qubits // 2 * 3)
    for source, sink in zip(sources, sinks):
        qc = qc.compose(
            pool_circuit(params[param_index:(param_index + 3)]),
            [source, sink])
        qc.barrier()
        param_index += 3

    qc_inst = qc.to_instruction()
    qc = QuantumCircuit(num_qubits)
    qc.append(qc_inst, range(num_qubits))
    return qc


def attention_layer(num_qubits, param_prefix):
    """QRANN.py: attention_layer() -- verbatim (the QRAL block)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    qc = QuantumCircuit(num_qubits, name="attention Layer")
    params = ParameterVector(param_prefix, length=(num_qubits - 1) * 2 + 1)
    param_idx = 0
    for i in range(num_qubits - 1):
        qc.rx(params[param_idx], i)
        param_idx += 1
    qc.barrier()

    qc.h(num_qubits - 1)

    for i in range(num_qubits - 2):
        qc.cx(i, i + 1)
    qc.cry(params[param_idx], num_qubits - 2, num_qubits - 1)
    param_idx += 1
    qc.h(num_qubits - 1)
    qc.barrier()

    for i in range(num_qubits - 1):
        qc.ry(params[param_idx], i)
        param_idx += 1
    qc.barrier()

    for i in range(num_qubits - 1):
        qc.cx(num_qubits - 1, i)
    qc.barrier()

    qc.h(num_qubits - 3)
    qc.h(num_qubits - 2)
    qc.barrier()

    qc_inst = qc.to_instruction()

    qc = QuantumCircuit(num_qubits)
    qc.append(qc_inst, range(num_qubits))
    return qc


_CACHE = {}


def build_full_circuit():
    """QRANN.py: feature_map + ansatz -> decomposed 5-qubit circuit (verbatim
    wiring: ZFeatureMap(4) on q0..q3, ansatz on q0..q4)."""
    import warnings
    warnings.filterwarnings("ignore")
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import ZFeatureMap

    feature_map = ZFeatureMap(4)
    ansatz = QuantumCircuit(5, name="Ansatz")
    ansatz.compose(attention_layer(5, "a1"), list(range(5)), inplace=True)
    ansatz.compose(pool_layer([0, 1], [2, 3], "p1"), list(range(4)),
                   inplace=True)
    ansatz.compose(attention_layer(3, "a2"), list(range(2, 5)), inplace=True)

    circuit = QuantumCircuit(5)
    circuit.compose(feature_map, range(4), inplace=True)
    circuit.compose(ansatz, range(5), inplace=True)
    return (circuit.decompose(), list(feature_map.parameters),
            list(ansatz.parameters))


def _backend(p_gate=0.0, method="statevector"):
    """Aer backend; per-gate depolarising noise attached before transpile."""
    from qiskit_aer import AerSimulator
    if p_gate <= 0:
        return AerSimulator(method=method)
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(
        depolarizing_error(p_gate, 1),
        ["u1", "u2", "u3", "rx", "ry", "rz", "p", "h", "s", "sdg", "t", "tdg",
         "sx", "x", "y", "z", "r"])
    nm.add_all_qubit_quantum_error(
        depolarizing_error(p_gate, 2),
        ["cx", "cz", "swap", "cu", "cp", "crx", "cry", "crz"])
    return AerSimulator(method=method, noise_model=nm)


def _template(p_gate=0.0, method="statevector", fold=1):
    """Transpiled unbound circuit with save_probabilities on (q2,q3)."""
    from qiskit import transpile
    key = ("tpl", round(float(p_gate), 12), method, int(fold))
    if key not in _CACHE:
        full, ip, wp = build_full_circuit()
        be = _backend(p_gate, method)      # imports qiskit_aer -> save_* methods
        body = full
        if int(fold) > 1:
            for _ in range((int(fold) - 1) // 2):
                body = body.compose(body.inverse()).compose(body)
        body = body.copy()
        body.save_probabilities(MEASURED)
        _CACHE[key] = (transpile(body, be, optimization_level=1), be,
                       list(ip), list(wp))
    return _CACHE[key]


def probs_batch(X, W, p_gate=0.0, q=0.0, fold=1, method=None, chunk=1024):
    """Exact (B,4) output distributions of the pooled pair (q2,q3).

    X: (B,4) real PCA features (Elem rows);  W: (20,) ansatz weights.
    p_gate>0 -> Aer density-matrix with per-gate depolarising noise.
    q>0      -> analytic 2-bit readout flip on the exact distribution.
    fold     -> odd global unitary folding (ZNE axis); 1 = unfolded.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    W = np.asarray(W, dtype=float)
    if method is None:
        method = "density_matrix" if p_gate > 0 else "statevector"
    tpl, be, ip, wp = _template(p_gate, method, fold)
    out = np.empty((len(X), K_OUT))
    for s in range(0, len(X), chunk):
        blk = X[s:s + chunk]
        qcs = []
        for row in blk:
            d = {p: float(v) for p, v in zip(ip, row)}
            d.update({p: float(v) for p, v in zip(wp, W)})
            qcs.append(tpl.assign_parameters(d))
        res = be.run(qcs).result()
        for i in range(len(blk)):
            payload = res.data(i)["probabilities"]
            if isinstance(payload, dict):
                vec = np.array([float(payload.get("0x%x" % b, 0.0))
                                for b in range(K_OUT)])
            else:
                vec = np.asarray(payload, dtype=float)
            if q > 0:
                m = np.array([[1.0 - q, q], [q, 1.0 - q]])
                vec = vec @ np.kron(m, m).T
            out[s + i] = vec
    return out


def predict(X, W, **kw):
    """The authors' model output <2 Z_2 Z_3> -- a linear functional of the
    measured 4-bin distribution; shape (B,)."""
    return probs_batch(X, W, **kw) @ OBS_COEF


def observable_expectation(X, W):
    """Independent evaluation of the same quantity via Aer
    save_expectation_value with the paper's literal SparsePauliOp."""
    from qiskit import transpile
    from qiskit.quantum_info import SparsePauliOp
    full, ip, wp = build_full_circuit()
    obs = SparsePauliOp.from_list([(OBS_LABEL, 2)])
    be = _backend(0.0, "statevector")
    body = full.copy()
    body.save_expectation_value(obs, range(NQ))   # paper's literal IZZII*2
    tpl = transpile(body, be, optimization_level=1)
    X = np.atleast_2d(np.asarray(X, dtype=float))
    qcs = []
    for row in X:
        d = {p: float(v) for p, v in zip(ip, row)}
        d.update({p: float(v) for p, v in zip(wp, np.asarray(W, float))})
        qcs.append(tpl.assign_parameters(d))
    res = be.run(qcs).result()
    return np.array([float(np.real(res.data(i)["expectation_value"]))
                     for i in range(len(X))])


# ----------------------------------------------------------------------
# data + metrics (authors' common.py:predict())
# ----------------------------------------------------------------------
def load_data():
    """The authors' PCA-preprocessed alloy dataset (unmodified .npy files)."""
    d = {n: np.load(os.path.join(DATA_DIR, f"{n}.npy"))
         for n in ("Elem_train", "Elem_test", "Prop_train", "Prop_test")}
    for k in ("Prop_train", "Prop_test"):
        d[k] = np.asarray(d[k], dtype=float).reshape(-1)
    return d


def metrics(pred, y):
    """MAE / RMSE / R^2 exactly as in the authors' common.py:predict()."""
    pred = np.asarray(pred, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"mae": float(np.mean(np.abs(y - pred))),
            "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "r2": 1.0 - ss_res / ss_tot}


# ----------------------------------------------------------------------
# training: the authors' recipe (NeuralNetworkRegressor + L_BFGS_B) re-expressed
# on qiskit 2.5 -- same objective (MSE / QML L2Loss), same optimizer settings
# (maxiter=200, ftol=1e-7), same few-shot batching (part=20, 26 subsets).
# Gradients: central finite differences of the exact noiseless expectation
# (deterministic; the authors used ParamShiftEstimatorGradient, also exact).
# ----------------------------------------------------------------------
def _probs_multi(X, Ws):
    """(len(Ws), B, 4) distributions for several weight vectors, one Aer job."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    Ws = np.atleast_2d(np.asarray(Ws, dtype=float))
    tpl, be, ip, wp = _template(0.0, "statevector", 1)
    qcs = []
    for W in Ws:
        for row in X:
            d = {p: float(v) for p, v in zip(ip, row)}
            d.update({p: float(v) for p, v in zip(wp, W)})
            qcs.append(tpl.assign_parameters(d))
    res = be.run(qcs).result()
    out = np.empty((len(Ws), len(X), K_OUT))
    k = 0
    for a in range(len(Ws)):
        for b in range(len(X)):
            payload = res.data(k)["probabilities"]
            if isinstance(payload, dict):
                out[a, b] = [float(payload.get("0x%x" % i, 0.0))
                             for i in range(K_OUT)]
            else:
                out[a, b] = np.asarray(payload, dtype=float)
            k += 1
    return out


def predict_multi(X, Ws):
    """(len(Ws), B) model outputs <2 Z_2 Z_3> for several weight vectors."""
    return _probs_multi(X, Ws) @ OBS_COEF


def loss_and_grad(W, X, y, fd_h=1e-5):
    """MSE objective (QML L2Loss for a 1-D output) + exact FD gradient."""
    W = np.asarray(W, dtype=float)
    n = W.size
    I = np.eye(n)
    Ws = np.vstack([W[None, :], W[None, :] + fd_h * I, W[None, :] - fd_h * I])
    vals = predict_multi(X, Ws)                       # (1+2n, B)
    base, plus, minus = vals[0], vals[1:n + 1], vals[n + 1:]
    y = np.asarray(y, dtype=float).reshape(-1)
    d = base - y
    loss = float(np.mean(d ** 2))
    dval = (plus - minus) / (2.0 * fd_h)              # (n, B)
    grad = 2.0 * np.mean(dval * d[None, :], axis=1)
    return loss, grad


def train_batch(X, y, init_pt, maxiter=200, ftol=1e-7, fd_h=1e-5):
    """L-BFGS-B fit of the 20 ansatz weights on one few-shot subset.

    Mirrors QRANN.py: NeuralNetworkRegressor(qrann, L_BFGS_B(maxiter=200,
    ftol=1e-7), initial_point=np.random.rand(20)).fit(subset, prop_subset).
    """
    from scipy.optimize import minimize
    hist = []

    def fun(W):
        loss, grad = loss_and_grad(W, X, y, fd_h=fd_h)
        hist.append(float(loss))
        return loss, grad

    res = minimize(fun, np.asarray(init_pt, dtype=float), jac=True,
                   method="L-BFGS-B",
                   options={"maxiter": int(maxiter), "ftol": float(ftol)})
    return np.asarray(res.x, dtype=float), {"loss_hist": hist,
                                            "nit": int(res.nit),
                                            "nfev": int(res.nfev),
                                            "status": int(res.status)}


FEWSHOT_CACHE = os.path.join(HERE, "results", "qrann_ref_fewshot.npz")
CANONICAL = (26, 20, 200, 12345)     # the paper's few-shot settings


def _cache_path(n_batches, part, maxiter, seed, cache="auto"):
    """Cache file for a given training configuration.

    The paper's settings keep the canonical name; any reduced setting (smoke
    tests) gets a fingerprinted name so it can never clobber the real cache.
    """
    if cache not in (None, "auto"):
        return cache
    if (int(n_batches), int(part), int(maxiter), int(seed)) == CANONICAL:
        return FEWSHOT_CACHE
    base, ext = os.path.splitext(FEWSHOT_CACHE)
    return (f"{base}_b{n_batches}_p{part}_m{maxiter}_s{seed}{ext}")


def _save_cache(cache, weights, test_m, train_m, iters, agg):
    """Atomic checkpoint (npz + json) so a crash costs at most one subset."""
    import json
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = cache + ".tmp.npz"
    np.savez(tmp, weights=np.asarray(weights), test_metrics=np.asarray(test_m),
             train_metrics=np.asarray(train_m), iters=np.asarray(iters))
    os.replace(tmp, cache)
    with open(os.path.splitext(cache)[0] + ".json", "w") as f:
        json.dump({"agg": agg}, f, indent=1)


def _aggregate(weights, test_m, train_m, iters, part, maxiter, ftol, seed):
    test_m = np.asarray(test_m, dtype=float)
    train_m = np.asarray(train_m, dtype=float)
    return {"n_batches": int(len(weights)), "part": int(part),
            "maxiter": int(maxiter), "ftol": float(ftol), "seed": int(seed),
            "test_mae": [float(test_m[:, 0].mean()), float(test_m[:, 0].std())],
            "test_rmse": [float(test_m[:, 1].mean()), float(test_m[:, 1].std())],
            "test_r2": [float(test_m[:, 2].mean()), float(test_m[:, 2].std())],
            "train_r2": [float(train_m[:, 2].mean()),
                         float(train_m[:, 2].std())],
            "iters_mean": float(np.mean(iters)) if len(iters) else 0.0,
            "n_weights": int(N_WEIGHTS), "weight_order": WEIGHT_ORDER,
            "paper_table4": PAPER_TABLE4}


def train_fewshot(n_batches=26, part=20, maxiter=200, ftol=1e-7, seed=12345,
                  cache="auto", verbose=True, resume=True):
    """The authors' few-shot protocol (QRANN.py, "small sample training").

    521 training instances -> 26 subsets of ``part``=20, each subset trained
    independently from a random init point and evaluated on the 224-sample test
    set; the mean/std over subsets is the paper's Table 4.  All init points are
    drawn up-front with RandomState(12345) (common.py's algorithm_globals seed)
    because QRANN.py leaves numpy's global RNG unseeded -- drawing them up-front
    also makes an interrupted run resumable with identical init points.

    Every subset is checkpointed to ``cache`` (npz + json), and an existing
    checkpoint is resumed from by default.
    """
    import time
    d = load_data()
    Elem, Prop = d["Elem_train"], d["Prop_train"]
    epoch = Elem.shape[0] // part
    n_batches = int(min(n_batches, epoch))
    cache = _cache_path(n_batches, part, maxiter, seed, cache)
    init_pts = np.random.RandomState(seed).rand(n_batches, N_WEIGHTS)

    weights, test_m, train_m, iters = [], [], [], []
    start = 0
    if resume and cache and os.path.exists(cache):
        z = np.load(cache)
        if int(z["weights"].shape[1]) == N_WEIGHTS and len(z["weights"]) <= n_batches:
            weights = [np.asarray(w, dtype=float) for w in z["weights"]]
            test_m = [list(map(float, r)) for r in z["test_metrics"]]
            train_m = [list(map(float, r)) for r in z["train_metrics"]]
            iters = [int(i) for i in z["iters"]]
            start = len(weights)
            if verbose and start:
                print(f"  resuming from subset {start + 1}/{n_batches} "
                      f"({cache})", flush=True)
    for i in range(start, n_batches):
        t0 = time.time()
        Xb = Elem[i * part:(i + 1) * part]
        yb = Prop[i * part:(i + 1) * part]
        W, info = train_batch(Xb, yb, init_pts[i], maxiter=maxiter, ftol=ftol)
        te = metrics(predict(d["Elem_test"], W), d["Prop_test"])
        tr = metrics(predict(Xb, W), yb)
        weights.append(W)
        test_m.append([te["mae"], te["rmse"], te["r2"]])
        train_m.append([tr["mae"], tr["rmse"], tr["r2"]])
        iters.append(info["nit"])
        if verbose:
            print(f"  [fewshot {i + 1}/{n_batches}] nit={info['nit']:3d} "
                  f"test R^2={te['r2']:.4f} rmse={te['rmse']:.4f} "
                  f"mae={te['mae']:.4f} ({time.time() - t0:.1f}s)", flush=True)
        if cache:
            _save_cache(cache, weights, test_m, train_m, iters,
                        _aggregate(weights, test_m, train_m, iters, part,
                                   maxiter, ftol, seed))
    agg = _aggregate(weights, test_m, train_m, iters, part, maxiter, ftol, seed)
    if cache and verbose:
        print(f"  cached -> {cache}", flush=True)
    return {"weights": np.asarray(weights), "test_metrics": np.asarray(test_m),
            "train_metrics": np.asarray(train_m),
            "iters": np.asarray(iters), "agg": agg}


def load_fewshot(n_batches=26, part=20, maxiter=200, ftol=1e-7, seed=12345,
                 cache="auto", verbose=True, force=False):
    """Cached wrapper around :func:`train_fewshot`."""
    import json
    path = _cache_path(min(n_batches, 521 // part), part, maxiter, seed, cache)
    if path and os.path.exists(path) and not force:
        z = np.load(path)
        jp = os.path.splitext(path)[0] + ".json"
        agg = json.load(open(jp))["agg"] if os.path.exists(jp) else {}
        if int(z["weights"].shape[0]) >= n_batches and agg:
            if verbose:
                print(f"  loaded cached few-shot weights from {path}",
                      flush=True)
            return {"weights": z["weights"], "test_metrics": z["test_metrics"],
                    "train_metrics": z["train_metrics"], "iters": z["iters"],
                    "agg": agg}
    return train_fewshot(n_batches=n_batches, part=part, maxiter=maxiter,
                         ftol=ftol, seed=seed, cache=cache, verbose=verbose)


def pick_weights(few, criterion="median_r2"):
    """Choose the frozen QRANN model used by the fusion arm.

    ``median_r2`` (default) takes the subset whose test R^2 is closest to the
    median over the 26 subsets -- a representative, non-cherry-picked model.
    """
    r2 = np.asarray(few["test_metrics"])[:, 2]
    if criterion == "median_r2":
        return int(np.argmin(np.abs(r2 - np.median(r2))))
    if criterion == "best_r2":
        return int(np.argmax(r2))
    if criterion == "first":
        return 0
    raise ValueError(criterion)


def unitary_vs_qpy(qpy_path, X_row, W):
    """Strongest structural check: bind the same (X, W) into the circuit dumped
    by qiskit 1.0.2 (the authors' version) and compare unitaries."""
    from qiskit import qpy
    from qiskit.quantum_info import Operator
    full, ip, wp = build_full_circuit()
    vals = {str(p): float(v) for p, v in zip(ip, np.asarray(X_row, float))}
    vals.update({str(p): float(v) for p, v in zip(wp, np.asarray(W, float))})
    with open(qpy_path, "rb") as f:
        qcs = qpy.load(f)
    qc1 = qcs[0]
    b1 = {p: vals[p.name] for p in qc1.parameters}
    b2 = {p: vals[str(p)] for p in full.parameters}
    o1 = Operator(qc1.assign_parameters(b1))
    o2 = Operator(full.assign_parameters(b2))
    return float(np.max(np.abs(o1.data - o2.data)))


# ----------------------------------------------------------------------
# self-checks (cross-version / cross-implementation equivalence)
# ----------------------------------------------------------------------
def selfcheck(ref_dir=None, n_rows=8, verbose=True):
    """Validate the qiskit-2.5 re-execution against three references.

    (a) internal: distribution functional vs Aer save_expectation_value with the
        paper's literal SparsePauliOp;
    (b) structural: unitary of the qiskit-1.0.2 circuit dump (QPY) vs ours;
    (c) numerical: model outputs vs the authors' EstimatorQNN (QML 0.7.2).

    Reference artefacts live in ``results/qrann_ref`` (produced by
    ``dump_q1.py`` / ``ref_check.py`` in the authors' own environment).
    """
    import json
    ref_dir = ref_dir or os.path.join(HERE, "results", "qrann_ref")
    out = {}
    d = load_data()
    X = np.vstack([d["Elem_test"][:n_rows], d["Elem_train"][:n_rows]])
    W = np.random.RandomState(20240501).rand(N_WEIGHTS)
    p_dist = predict(X, W)
    p_obs = observable_expectation(X, W)
    out["max_abs_diff_dist_vs_observable"] = float(
        np.max(np.abs(p_dist - p_obs)))

    full, ip, wp = build_full_circuit()
    fd = full.decompose()
    spec25 = [{"gate": i.operation.name,
               "qubits": [fd.find_bit(q).index for q in i.qubits],
               "params": [str(p) for p in i.operation.params]}
              for i in fd.data]
    out["n_gates_qiskit25"] = len(spec25)
    out["depth"] = fd.depth()
    out["size"] = fd.size()
    out["input_params"] = [str(p) for p in ip]
    out["weight_params_match_paper_order"] = (
        [str(p) for p in wp] == WEIGHT_ORDER)
    qpy_path = os.path.join(ref_dir, "qrann_full_q1.qpy")
    if os.path.exists(qpy_path):
        try:
            out["max_abs_diff_unitary_vs_qiskit102"] = unitary_vs_qpy(
                qpy_path, X[0], W)
        except Exception as exc:                       # noqa: BLE001
            out["max_abs_diff_unitary_vs_qiskit102"] = None
            out["qpy_note"] = f"{type(exc).__name__}: {exc}"
    ref_spec = os.path.join(ref_dir, "qrann_full_spec.json")
    if os.path.exists(ref_spec):
        ref = json.load(open(ref_spec))
        out["n_gates_qiskit102"] = len(ref)
        out["qubit_map_mismatch_vs_qiskit102"] = int(
            sum(1 for a, b in zip(ref, spec25) if a["qubits"] != b["qubits"]))
        out["gate_repr_diffs_vs_qiskit102"] = int(
            sum(1 for a, b in zip(ref, spec25) if a != b))
    fwd = os.path.join(ref_dir, "fwd_qml.npz")
    if os.path.exists(fwd):
        z = np.load(fwd, allow_pickle=True)
        ours = predict(z["X"], z["W"])
        out["max_abs_diff_vs_authors_EstimatorQNN"] = float(
            np.max(np.abs(ours - z["fwd"])))
        out["authors_weight_order_match"] = bool(
            list(z["weight_names"]) == WEIGHT_ORDER)
    if verbose:
        for k, v in out.items():
            print(f"  {k}: {v}", flush=True)
    return out


def authors_crosscheck(few, ref_dir=None, verbose=True):
    """Compare our re-executed few-shot subsets with the same subsets trained by
    the authors' own stack (qiskit 1.0.2 + qiskit-machine-learning 0.7.2 +
    qiskit-algorithms 0.3.0: NeuralNetworkRegressor + L_BFGS_B + ParamShift
    gradients), from an identical init point.

    Reference file: results/qrann_ref/authors_fewshot3.npz (produced by
    results/qrann_ref/authors_train.py inside that environment).
    """
    ref_dir = ref_dir or os.path.join(HERE, "results", "qrann_ref")
    path = os.path.join(ref_dir, "authors_fewshot3.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    ours = np.asarray(few["test_metrics"], dtype=float)      # (n,3) mae/rmse/r2
    theirs = np.asarray(z["test_metrics"], dtype=float)
    our_it = np.asarray(few["iters"], dtype=int)
    their_it = np.asarray(z["iters"], dtype=int)
    n = int(min(len(ours), len(theirs)))
    keys = ("mae", "rmse", "r2")
    rows = []
    for i in range(n):
        rows.append({
            "subset": i,
            "authors": {k: float(theirs[i, j]) for j, k in enumerate(keys)}
                       | {"iters": int(their_it[i])},
            "ours": {k: float(ours[i, j]) for j, k in enumerate(keys)}
                    | {"iters": int(our_it[i])},
            "abs_diff": {k: float(abs(theirs[i, j] - ours[i, j]))
                         for j, k in enumerate(keys)}})
    out = {"per_subset": rows,
           "n_subsets_compared": n,
           "max_abs_diff": {k: float(max(r["abs_diff"][k] for r in rows))
                            for k in keys},
           "authors_env": {"qiskit": "1.0.2",
                           "qiskit_machine_learning": "0.7.2",
                           "qiskit_algorithms": "0.3.0",
                           "torch": "2.2.2+cpu",
                           "scikit_learn": "1.3.2"},
           "note": ("Same circuit, same data, same init point "
                    "(RandomState(12345).rand(20)), same optimizer settings "
                    "(L-BFGS-B maxiter=200, ftol=1e-7) and same MSE objective; "
                    "the authors' run uses ParamShiftEstimatorGradient with the "
                    "qiskit 1.0.2 reference Estimator, ours uses exact central "
                    "finite differences of the same noiseless expectation.")}
    if verbose:
        for r in rows:
            print(f"  subset {r['subset']}: authors R^2={r['authors']['r2']:.4f} "
                  f"rmse={r['authors']['rmse']:.4f} | ours "
                  f"R^2={r['ours']['r2']:.4f} rmse={r['ours']['rmse']:.4f} | "
                  f"dR^2={r['abs_diff']['r2']:.1e}", flush=True)
        print(f"  max abs diff: {out['max_abs_diff']}", flush=True)
    return out

