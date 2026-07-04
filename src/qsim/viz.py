"""Optional visualization helpers for ``qsim`` (require matplotlib).

Only :func:`bloch_vector` is dependency-free (pure math). The plotting functions
import matplotlib lazily, so ``import qsim`` never requires matplotlib; install it
with ``pip install matplotlib`` (or ``pip install -e ".[viz]"``) to use the plots.

Bloch sphere
------------
A pure single-qubit state ``|psi> = alpha|0> + beta|1>`` maps to a point on the
unit sphere with Bloch vector ``r = (x, y, z)`` given by the Pauli expectation
values:

.. math::

    x = <X> = 2 Re(alpha^* beta), \\quad
    y = <Y> = 2 Im(alpha^* beta), \\quad
    z = <Z> = |alpha|^2 - |beta|^2.

Poles are ``|0> -> (0,0,1)`` and ``|1> -> (0,0,-1)``; the equator holds
``|+> -> (1,0,0)``, ``|-> -> (-1,0,0)``, ``|+i> -> (0,1,0)``. For a pure state
``|r| = 1``. The Bloch vector is invariant under global phase, as it must be.
"""

from __future__ import annotations

import numpy as np

from qsim.measurement import probabilities
from qsim.state import StateVector


def _get_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised only without matplotlib
        raise ImportError(
            "matplotlib is required for plotting; install it with "
            "'pip install matplotlib' or 'pip install -e \".[viz]\"'"
        ) from exc
    return plt


def bloch_vector(state: StateVector) -> tuple[float, float, float]:
    """Return the Bloch-sphere coordinates ``(x, y, z)`` of a 1-qubit state.

    Args:
        state: A single-qubit ``StateVector``.

    Returns:
        The Bloch vector ``(<X>, <Y>, <Z>)``.

    Raises:
        ValueError: If ``state`` does not have exactly one qubit.
    """
    if state.num_qubits != 1:
        raise ValueError(
            f"bloch_vector requires a 1-qubit state, got {state.num_qubits} qubits"
        )
    alpha, beta = state.amplitudes
    overlap = np.conj(alpha) * beta
    x = 2.0 * overlap.real
    y = 2.0 * overlap.imag
    z = abs(alpha) ** 2 - abs(beta) ** 2
    return (float(x), float(y), float(z))


def plot_bloch(state: StateVector, ax=None):
    """Plot a single-qubit state as an arrow on the Bloch sphere.

    Args:
        state: A single-qubit ``StateVector``.
        ax: Optional existing 3D matplotlib axes to draw on.

    Returns:
        The matplotlib 3D axes containing the plot.
    """
    plt = _get_pyplot()
    x, y, z = bloch_vector(state)

    if ax is None:
        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(111, projection="3d")

    # Wireframe unit sphere.
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    sphere_x = np.outer(np.cos(u), np.sin(v))
    sphere_y = np.outer(np.sin(u), np.sin(v))
    sphere_z = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(sphere_x, sphere_y, sphere_z, color="lightgray", linewidth=0.3)

    # Reference axes through the sphere.
    ax.plot([-1, 1], [0, 0], [0, 0], color="gray", linewidth=0.5)
    ax.plot([0, 0], [-1, 1], [0, 0], color="gray", linewidth=0.5)
    ax.plot([0, 0], [0, 0], [-1, 1], color="gray", linewidth=0.5)

    # The state vector.
    ax.quiver(0, 0, 0, x, y, z, color="crimson", linewidth=2, arrow_length_ratio=0.12)
    ax.scatter([x], [y], [z], color="crimson", s=40)

    # Pole / equator labels.
    ax.text(0, 0, 1.25, "|0>", ha="center")
    ax.text(0, 0, -1.35, "|1>", ha="center")
    ax.text(1.3, 0, 0, "|+>")
    ax.text(-1.5, 0, 0, "|->")
    ax.text(0, 1.3, 0, "|+i>")
    ax.text(0, -1.6, 0, "|-i>")

    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    ax.set_title(f"Bloch vector = ({x:.2f}, {y:.2f}, {z:.2f})")
    return ax


def plot_probabilities(state: StateVector, ax=None):
    """Plot the Born-rule probability of each computational basis state.

    Args:
        state: The state to inspect.
        ax: Optional existing matplotlib axes to draw on.

    Returns:
        The matplotlib axes containing the bar chart.
    """
    plt = _get_pyplot()
    probs = probabilities(state)
    n = state.num_qubits
    labels = [format(i, f"0{n}b") for i in range(len(probs))]

    if ax is None:
        _, ax = plt.subplots(figsize=(max(4, len(labels) * 0.6), 3.5))
    ax.bar(labels, probs, color="seagreen")
    ax.set_xlabel("basis state")
    ax.set_ylabel("probability")
    ax.set_ylim(0, 1)
    ax.set_title("Born probabilities")
    if len(labels) > 8:
        ax.tick_params(axis="x", rotation=90)
    return ax


def plot_histogram(counts: dict[str, int], ax=None):
    """Plot measurement shot counts as a bar chart.

    Args:
        counts: A dict mapping bitstrings to counts, as returned by
            :func:`qsim.measurement.sample`.
        ax: Optional existing matplotlib axes to draw on.

    Returns:
        The matplotlib axes containing the bar chart.
    """
    plt = _get_pyplot()
    labels = sorted(counts)
    values = [counts[k] for k in labels]

    if ax is None:
        _, ax = plt.subplots(figsize=(max(4, len(labels) * 0.6), 3.5))
    ax.bar(labels, values, color="steelblue")
    ax.set_xlabel("outcome")
    ax.set_ylabel("counts")
    ax.set_title(f"Measurement counts ({sum(values)} shots)")
    if len(labels) > 8:
        ax.tick_params(axis="x", rotation=90)
    return ax
