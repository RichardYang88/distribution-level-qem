"""Reference check with the authors' exact stack (qiskit 1.0.2 + QML 0.7.2).

Builds the QRANN exactly as QRANN.py does, dumps
  * weight/input parameter names (ordering matters for binding),
  * EstimatorQNN forward outputs for fixed (X, W),
  * the default estimator / gradient classes actually used,
so the qiskit-2.5 re-execution can be validated bit-for-bit.
"""
import warnings
warnings.filterwarnings("ignore")
import os
import sys

import numpy as np

PAPER = ("/home/yqc/github/VAQEM/"
         "A_quantum_residual_attention_neural_network_for_high_precision_"
         "material_property_prediction/materials_property_prediction")
sys.path.insert(0, PAPER)
OUT = "/tmp/qrann_ref"
os.makedirs(OUT, exist_ok=True)

from common import *                                    # noqa: E402,F403
import qiskit
import qiskit_machine_learning as qml
from qiskit_machine_learning.neural_networks import EstimatorQNN

print("qiskit", qiskit.__version__, "qml", qml.__version__)


def attention_layer(num_qubits, param_prefix):
    """Verbatim copy of attention_layer() from the authors' QRANN.py."""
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

# ---- verbatim model construction from QRANN.py -------------------------
feature_map = ZFeatureMap(4)
ansatz = QuantumCircuit(5, name="Ansatz")
ansatz.compose(attention_layer(5, "a1"), list(range(5)), inplace=True)
ansatz.compose(pool_layer([0, 1], [2, 3], "p1"), list(range(4)), inplace=True)
ansatz.compose(attention_layer(3, "a2"), list(range(2, 5)), inplace=True)

circuit = QuantumCircuit(5)
circuit.compose(feature_map, range(4), inplace=True)
circuit.compose(ansatz, range(5), inplace=True)
observable = SparsePauliOp.from_list([("IZZII", 2)])

qrann = EstimatorQNN(
    circuit=circuit.decompose(),
    observables=observable,
    input_params=feature_map.parameters,
    weight_params=ansatz.parameters,
)
print("weight_params len:", len(qrann.weight_params))
print("input_params:", [str(p) for p in qrann._input_params])
print("weight_params order:", [str(p) for p in qrann._weight_params])
print("estimator:", type(qrann.estimator).__name__,
      "| gradient:", type(qrann.gradient_estimator)
      if hasattr(qrann, "gradient_estimator") else "n/a")
for attr in ("_estimator", "_gradient", "_observable"):
    if hasattr(qrann, attr):
        print("  ", attr, "=", type(getattr(qrann, attr)).__name__)

# ---- data --------------------------------------------------------------
Elem_train = np.load(os.path.join(PAPER, "data/pca/Elem_train.npy"))
Elem_test = np.load(os.path.join(PAPER, "data/pca/Elem_test.npy"))
Prop_train = np.load(os.path.join(PAPER, "data/pca/Prop_train.npy"))
Prop_test = np.load(os.path.join(PAPER, "data/pca/Prop_test.npy"))
print("shapes", Elem_train.shape, Elem_test.shape, Prop_train.shape,
      Prop_test.shape)

# ---- fixed random (X, W) forward reference -----------------------------
X = np.vstack([Elem_test[:5], Elem_train[:5]])          # (10, 4) real rows
W = np.random.RandomState(20240501).rand(20)            # fixed weight vector
fwd = qrann.forward(X, W).squeeze(-1)
print("forward(X, W) =", np.array2string(fwd, precision=12))
np.savez(os.path.join(OUT, "fwd_qml.npz"), X=X, W=W, fwd=fwd,
         weight_names=np.array([str(p) for p in qrann._weight_params]),
         input_names=np.array([str(p) for p in qrann._input_params]))

# ---- also dump the full circuit as QPY for structural cross-check ------
from qiskit import qpy
with open(os.path.join(OUT, "qrann_full_q1.qpy"), "wb") as f:
    qpy.dump(circuit.decompose(), f)
print("saved", OUT)
