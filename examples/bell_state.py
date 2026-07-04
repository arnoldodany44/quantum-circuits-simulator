"""Bell state example: (|00> + |11>) / sqrt(2).

The Bell state is the simplest maximally entangled two-qubit state. We build it
with a Hadamard on qubit 0 followed by a CNOT (control 0, target 1):

    |00>  --H(0)-->  (|00> + |10>)/sqrt(2)  --CNOT(0,1)-->  (|00> + |11>)/sqrt(2)

Measuring gives 00 and 11 with probability 1/2 each, and never 01 or 10 -- the
two qubits are perfectly correlated.

Run with:  python examples/bell_state.py
"""

import os
import sys

# Make the package importable when running this file directly, without install.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from qsim import Circuit, probabilities, sample


def main() -> None:
    circuit = Circuit(2).h(0).cnot(0, 1)
    state = circuit.run()

    print("Bell circuit:", circuit)
    print("Statevector amplitudes:")
    print(np.round(state.amplitudes, 6))

    print("\nBorn probabilities  p_i = |c_i|^2:")
    for i, p in enumerate(probabilities(state)):
        print(f"  |{i:02b}>: {p:.4f}")

    print("\nSampling 1000 shots (seed=0):")
    counts = sample(state, shots=1000, seed=0)
    for bitstring, count in sorted(counts.items()):
        print(f"  {bitstring}: {count}")


if __name__ == "__main__":
    main()
