"""Visualization example: Bloch sphere, probabilities, and measurement histogram.

Builds a few states and renders them with qsim.viz. Figures are saved as PNGs
next to this script (in examples/output/) and also shown on screen.

Requires matplotlib:  pip install matplotlib

Run with:  python examples/visualize.py
"""

import os
import sys

# Make the package importable when running this file directly, without install.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib.pyplot as plt

from qsim import Circuit, sample
from qsim.state import StateVector
from qsim import gates
from qsim.viz import plot_bloch, plot_histogram, plot_probabilities

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) Bloch sphere of a rotated single-qubit state.
    qubit_state = StateVector(1).apply_1q(gates.ry(1.1), 0).apply_1q(gates.rz(0.8), 0)
    ax = plot_bloch(qubit_state)
    bloch_path = os.path.join(OUT_DIR, "bloch.png")
    ax.figure.savefig(bloch_path, dpi=120, bbox_inches="tight")

    # 2) Born probabilities of a 3-qubit GHZ state.
    ghz = Circuit(3).h(0).cnot(0, 1).cnot(1, 2).run()
    ax = plot_probabilities(ghz)
    probs_path = os.path.join(OUT_DIR, "probabilities.png")
    ax.figure.savefig(probs_path, dpi=120, bbox_inches="tight")

    # 3) Measurement histogram from sampling a Bell state.
    bell = Circuit(2).h(0).cnot(0, 1).run()
    counts = sample(bell, shots=1000, seed=0)
    ax = plot_histogram(counts)
    hist_path = os.path.join(OUT_DIR, "histogram.png")
    ax.figure.savefig(hist_path, dpi=120, bbox_inches="tight")

    print("Saved figures:")
    for path in (bloch_path, probs_path, hist_path):
        print(f"  {os.path.abspath(path)}")

    plt.show()


if __name__ == "__main__":
    main()
