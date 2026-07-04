"""qsim: a from-scratch quantum circuit statevector simulator built with pure NumPy.

The package is intentionally implemented without any quantum SDK (Qiskit, Cirq,
PennyLane). Its goal is to make the underlying linear algebra explicit: states as
complex vectors, gates as matrices, and gate application as tensor-product
embeddings in the full 2**n-dimensional space.
"""

from qsim.circuit import Circuit
from qsim.measurement import probabilities, sample
from qsim.state import StateVector

__all__ = ["StateVector", "Circuit", "probabilities", "sample"]

__version__ = "0.1.0"
