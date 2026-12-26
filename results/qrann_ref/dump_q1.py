"""Dump the exact qiskit-1.0.2 structures used by the paper's QRANN.py."""
import warnings
warnings.filterwarnings("ignore")
import json
import numpy as np
import qiskit
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import ZFeatureMap
from qiskit.quantum_info import SparsePauliOp
from qiskit import qpy

print("qiskit", qiskit.__version__)

# ---- feature map -------------------------------------------------------
fm = ZFeatureMap(4)
print("ZFeatureMap(4): n_params", len(fm.parameters),
      "names", [str(p) for p in fm.parameters])
d = fm.decompose()
print("decomposed depth", d.depth(), "size", d.size())
spec = []
for inst in d.data:
    op = inst.operation
    qs = [d.find_bit(q).index for q in inst.qubits]
    ps = [str(p) for p in op.params]
    spec.append({"gate": op.name, "qubits": qs, "params": ps})
for s in spec:
    print(s)
json.dump(spec, open("/tmp/zfeaturemap4_spec.json", "w"), indent=1)

# ---- observable --------------------------------------------------------
obs = SparsePauliOp.from_list([("IZZII", 2)])
print("observable:", obs)
print("obs paulis/coeffs:", list(obs.to_list()))
print("obs as sparse labels:", [(str(p), c) for p, c in zip(obs.paulis, obs.coeffs)])

# ---- full circuit (verbatim builders from the paper) -------------------
def pool_circuit(params):
    target = QuantumCircuit(2)
    target.rz(-np.pi / 2, 1)
    target.cx(1, 0)
    target.rz(params[0], 0)
    target.ry(params[1], 1)
    target.cx(0, 1)
    target.ry(params[2], 1)
    return target

def pool_layer(sources, sinks, param_prefix):
    num_qubits = len(sources) + len(sinks)
    qc = QuantumCircuit(num_qubits, name="Pooling Layer")
    param_index = 0
    params = ParameterVector(param_prefix, length=num_qubits // 2 * 3)
    for source, sink in zip(sources, sinks):
        qc = qc.compose(pool_circuit(params[param_index:(param_index + 3)]),
                        [source, sink])
        qc.barrier()
        param_index += 3
    qc_inst = qc.to_instruction()
    qc = QuantumCircuit(num_qubits)
    qc.append(qc_inst, range(num_qubits))
    return qc

def attention_layer(num_qubits, param_prefix):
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

feature_map = ZFeatureMap(4)
ansatz = QuantumCircuit(5, name="Ansatz")
ansatz.compose(attention_layer(5, "a1"), list(range(5)), inplace=True)
ansatz.compose(pool_layer([0, 1], [2, 3], "p1"), list(range(4)), inplace=True)
ansatz.compose(attention_layer(3, "a2"), list(range(2, 5)), inplace=True)
circuit = QuantumCircuit(5)
circuit.compose(feature_map, range(4), inplace=True)
circuit.compose(ansatz, range(5), inplace=True)
full = circuit.decompose()
print("full: n_params", len(full.parameters), "depth", full.decompose().depth(),
      "size", full.decompose().size())
print("input params:", [str(p) for p in feature_map.parameters])
print("weight params:", [str(p) for p in ansatz.parameters])
json.dump({"input_params": [str(p) for p in feature_map.parameters],
           "weight_params": [str(p) for p in ansatz.parameters]},
          open("/tmp/qrann_param_names.json", "w"), indent=1)

gate_spec = []
fd = full.decompose()
for inst in fd.data:
    op = inst.operation
    qs = [fd.find_bit(q).index for q in inst.qubits]
    ps = [str(p) for p in op.params]
    gate_spec.append({"gate": op.name, "qubits": qs, "params": ps})
json.dump(gate_spec, open("/tmp/qrann_full_spec.json", "w"), indent=1)
print("gate spec entries:", len(gate_spec), "gate names:",
      sorted({g['gate'] for g in gate_spec}))

with open("/tmp/qrann_paper_circuit.qpy", "wb") as f:
    qpy.dump(full, f)
print("QPY written")
