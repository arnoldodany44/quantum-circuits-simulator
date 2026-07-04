"""Quantum gate matrices for the ``qsim`` simulator.

A single-qubit gate is a 2x2 **unitary** matrix ``U`` (``U^dagger U = I``) acting
on the amplitude vector of one qubit. Unitarity guarantees that the norm of the
state is preserved, so probabilities keep summing to 1.

This module contains only the raw matrices (as ``complex128`` NumPy arrays) and
the parametrized-gate constructors. Embedding a gate into an ``n``-qubit system
(deciding *which* qubit it acts on) lives elsewhere; here a gate is just its
matrix.

Fixed single-qubit gates
------------------------
::

    I = [1  0]      X = [0  1]      Y = [0  -i]      Z = [1   0]
        [0  1]          [1  0]          [i   0]          [0  -1]

    H = 1/sqrt(2) [1   1]    S = [1  0]    T = [1        0     ]
                  [1  -1]        [0  i]        [0  exp(i*pi/4)]

- ``X, Y, Z`` are the Pauli matrices (180-degree rotations about the Bloch axes).
- ``H`` (Hadamard) creates an equal superposition: ``H|0> = (|0> + |1>)/sqrt(2)``.
- ``S = sqrt(Z)`` and ``T = sqrt(S)`` are phase gates: ``S @ S == Z`` and
  ``T @ T == S``.

Parametrized rotation gates
---------------------------
A rotation by angle ``theta`` about Pauli axis ``P`` on the Bloch sphere is

.. math::

    R_P(theta) = exp(-i (theta/2) P) = cos(theta/2) I - i sin(theta/2) P.

The closed form follows because ``P^2 = I`` for the Paulis, so the matrix
exponential's power series splits into the cosine and sine series. Explicitly::

    Rx(t) = [ cos(t/2)     -i sin(t/2)]     Rz(t) = [exp(-i t/2)      0     ]
            [-i sin(t/2)    cos(t/2)  ]             [    0        exp(i t/2)]

    Ry(t) = [cos(t/2)  -sin(t/2)]
            [sin(t/2)   cos(t/2)]

Note the half-angle ``theta/2``: a full ``2*pi`` Bloch rotation maps a state to
``-I`` times itself, not back to itself.
"""

from __future__ import annotations

import numpy as np

# --- Fixed single-qubit gates -------------------------------------------------

I = np.array([[1, 0], [0, 1]], dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex128)


# --- Fixed two-qubit gates ----------------------------------------------------
#
# These act on a pair of qubits (qubit_a, qubit_b), with qubit_a taken as the
# most significant bit of the pair. In that convention the basis order is
# |00>, |01>, |10>, |11>.
#
#   CNOT (control = qubit_a): if the control is 1, apply X to the target.
#   CZ:   apply a -1 phase only to |11> (symmetric in the two qubits).
#   SWAP: exchange the two qubits (|01> <-> |10>).

CNOT = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128
)
CZ = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], dtype=np.complex128
)
SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
)


# --- Parametrized rotation gates ----------------------------------------------


def rx(theta: float) -> np.ndarray:
    """Rotation about the X axis: ``Rx(theta) = exp(-i (theta/2) X)``.

    Returns the 2x2 unitary::

        [ cos(theta/2)    -i sin(theta/2)]
        [-i sin(theta/2)   cos(theta/2)  ]
    """
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def ry(theta: float) -> np.ndarray:
    """Rotation about the Y axis: ``Ry(theta) = exp(-i (theta/2) Y)``.

    Returns the 2x2 unitary::

        [cos(theta/2)  -sin(theta/2)]
        [sin(theta/2)   cos(theta/2)]
    """
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rz(theta: float) -> np.ndarray:
    """Rotation about the Z axis: ``Rz(theta) = exp(-i (theta/2) Z)``.

    Returns the 2x2 unitary::

        [exp(-i theta/2)        0      ]
        [      0          exp(i theta/2)]
    """
    return np.array(
        [[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]],
        dtype=np.complex128,
    )
