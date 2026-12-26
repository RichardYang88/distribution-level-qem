"""Re-dump the paper's parameterized QRANN circuit as QPY from qiskit 1.0.2,
with symengine<0.14 so that qiskit 2.5 can read it back (unitary cross-check)."""
import warnings
warnings.filterwarnings("ignore")
import os
import sys

import numpy as np
import symengine
from qiskit import QuantumCircuit, qpy
from qiskit.circuit.library import ZFeatureMap

print("qiskit 1.0.2 | symengine", symengine.__version__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import qrann_ref as qr        # verbatim builders (identical in both versions)

feature_map = ZFeatureMap(4)
ansatz = QuantumCircuit(5, name="Ansatz")
ansatz.compose(qr.attention_layer(5, "a1"), list(range(5)), inplace=True)
ansatz.compose(qr.pool_layer([0, 1], [2, 3], "p1"), list(range(4)),
               inplace=True)
ansatz.compose(qr.attention_layer(3, "a2"), list(range(2, 5)), inplace=True)
circuit = QuantumCircuit(5)
circuit.compose(feature_map, range(4), inplace=True)
circuit.compose(ansatz, range(5), inplace=True)
full = circuit.decompose()
out = os.path.join(ROOT, "results", "qrann_ref", "qrann_full_q1.qpy")
with open(out, "wb") as f:
    qpy.dump(full, f)
print("wrote", out, "| n_params", len(full.parameters),
      [str(p) for p in full.parameters][:6])
