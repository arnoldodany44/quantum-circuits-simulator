"""GHZ state example: (|000> + |111>) / sqrt(2).

The GHZ state generalizes the Bell state to three (or more) qubits. We build it
with a Hadamard on qubit 0 and a chain of CNOTs that copy the superposition:

    |000>  --H(0)-->  (|000> + |100>)/sqrt(2)
           --CNOT(0,1)-->  (|000> + |110>)/sqrt(2)
           --CNOT(1,2)-->  (|000> + |111>)/sqrt(2)

Measuring gives 000 and 111 with probability 1/2 each: all three qubits are
perfectly correlated.

Run with:  python examples/ghz_state.py
"""

import os
import sys

# Make the package importable when running this file directly, without install.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from qsim import Circuit, probabilities, sample


def main() -> None:
    circuit = Circuit(3).h(0).cnot(0, 1).cnot(1, 2)
    state = circuit.run()

    print("GHZ circuit:", circuit)
    print("Statevector amplitudes:")
    print(np.round(state.amplitudes, 6))

    print("\nBorn probabilities  p_i = |c_i|^2 (nonzero only):")
    for i, p in enumerate(probabilities(state)):
        if p > 1e-12:
            print(f"  |{i:03b}>: {p:.4f}")

    print("\nSampling 1000 shots (seed=0):")
    counts = sample(state, shots=1000, seed=0)
    for bitstring, count in sorted(counts.items()):
        print(f"  {bitstring}: {count}")


if __name__ == "__main__":
    main()
