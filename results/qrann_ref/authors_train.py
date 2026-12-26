"""Run the AUTHORS' original training stack (qiskit 1.0.2 + QML 0.7.2) on the
few-shot subsets, exactly as QRANN.py does, and dump weights + metrics so the
in-repo qiskit-2.5 re-execution can be compared weight-for-weight.

usage: authors_train.py <n_batches> <maxiter> <out.npz>
"""
import warnings
warnings.filterwarnings("ignore")
import os
import sys
import time

import numpy as np

PAPER = ("/home/yqc/github/VAQEM/"
         "A_quantum_residual_attention_neural_network_for_high_precision_"
         "material_property_prediction/materials_property_prediction")
sys.path.insert(0, PAPER)
from common import *                                    # noqa: E402,F403


def attention_layer(num_qubits, param_prefix):
    """Verbatim from QRANN.py."""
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


n_batches = int(sys.argv[1]) if len(sys.argv) > 1 else 3
maxiter = int(sys.argv[2]) if len(sys.argv) > 2 else 200
out = sys.argv[3] if len(sys.argv) > 3 else "/tmp/qrann_ref/authors_fewshot.npz"

Elem_train = np.load(os.path.join(PAPER, "data/pca/Elem_train.npy"))
Elem_test = np.load(os.path.join(PAPER, "data/pca/Elem_test.npy"))
Prop_train = np.load(os.path.join(PAPER, "data/pca/Prop_train.npy"))
Prop_test = np.load(os.path.join(PAPER, "data/pca/Prop_test.npy"))

feature_map = ZFeatureMap(4)
ansatz = QuantumCircuit(5, name="Ansatz")
ansatz.compose(attention_layer(5, "a1"), list(range(5)), inplace=True)
ansatz.compose(pool_layer([0, 1], [2, 3], "p1"), list(range(4)), inplace=True)
ansatz.compose(attention_layer(3, "a2"), list(range(2, 5)), inplace=True)
circuit = QuantumCircuit(5)
circuit.compose(feature_map, range(4), inplace=True)
circuit.compose(ansatz, range(5), inplace=True)
observable = SparsePauliOp.from_list([("IZZII", 2)])
qrann = EstimatorQNN(circuit=circuit.decompose(), observables=observable,
                     input_params=feature_map.parameters,
                     weight_params=ansatz.parameters)
print("weight_params len:", len(qrann.weight_params), flush=True)

part = 20
rng = np.random.RandomState(12345)
weights, test_m, train_m, iters = [], [], [], []
for i in range(n_batches):
    t0 = time.time()
    init_pt = rng.rand(len(qrann.weight_params))
    Elem_part = Elem_train[i * part:(i + 1) * part]
    Prop_part = Prop_train[i * part:(i + 1) * part]
    objective_func_vals = []

    def callback_graph(weights_, obj_func_eval):
        objective_func_vals.append(obj_func_eval)

    model = NeuralNetworkRegressor(
        neural_network=qrann,
        optimizer=L_BFGS_B(maxiter=maxiter, ftol=1e-7),
        callback=callback_graph,
        initial_point=init_pt,
    )
    model.fit(Elem_part, Prop_part)
    mae, rmse, r2, _ = predict(model, Elem_test, Prop_test)
    mae_t, rmse_t, r2_t, _ = predict(model, Elem_part, Prop_part)
    W = np.asarray(model.weights, dtype=float).reshape(-1)
    weights.append(W)
    test_m.append([mae, rmse, r2])
    train_m.append([mae_t, rmse_t, r2_t])
    iters.append(len(objective_func_vals))
    print(f"[authors {i+1}/{n_batches}] iters={len(objective_func_vals)} "
          f"test R2={r2:.4f} rmse={rmse:.4f} mae={mae:.4f} "
          f"({time.time()-t0:.1f}s)", flush=True)

np.savez(out, weights=np.asarray(weights), test_metrics=np.asarray(test_m),
         train_metrics=np.asarray(train_m), iters=np.asarray(iters),
         init_seed=12345, part=part, maxiter=maxiter,
         weight_names=np.array([str(p) for p in qrann.weight_params]))
print("saved", out, flush=True)
