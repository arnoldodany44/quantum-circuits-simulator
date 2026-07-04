"""Tests for the gate matrices.

Gates are checked for unitarity and against known algebraic identities and
rotation values, all derived analytically.
"""

import numpy as np
import pytest

from qsim import gates

I2 = np.eye(2, dtype=np.complex128)

FIXED_GATES = {
    "I": gates.I,
    "X": gates.X,
    "Y": gates.Y,
    "Z": gates.Z,
    "H": gates.H,
    "S": gates.S,
    "T": gates.T,
}


@pytest.mark.parametrize("name", list(FIXED_GATES))
def test_fixed_gates_are_2x2_complex128(name):
    g = FIXED_GATES[name]
    assert g.shape == (2, 2)
    assert g.dtype == np.complex128


@pytest.mark.parametrize("name", list(FIXED_GATES))
def test_fixed_gates_are_unitary(name):
    g = FIXED_GATES[name]
    np.testing.assert_allclose(g.conj().T @ g, I2, atol=1e-12)


@pytest.mark.parametrize("theta", [0.0, 0.3, np.pi / 2, np.pi, 2 * np.pi, -1.1])
@pytest.mark.parametrize("gate_fn", [gates.rx, gates.ry, gates.rz])
def test_rotation_gates_are_unitary(gate_fn, theta):
    g = gate_fn(theta)
    np.testing.assert_allclose(g.conj().T @ g, I2, atol=1e-12)


def test_pauli_self_inverse():
    # Pauli matrices square to the identity.
    for g in (gates.X, gates.Y, gates.Z):
        np.testing.assert_allclose(g @ g, I2, atol=1e-12)


def test_hadamard_self_inverse():
    np.testing.assert_allclose(gates.H @ gates.H, I2, atol=1e-12)


def test_phase_gate_relations():
    # S = sqrt(Z), T = sqrt(S).
    np.testing.assert_allclose(gates.S @ gates.S, gates.Z, atol=1e-12)
    np.testing.assert_allclose(gates.T @ gates.T, gates.S, atol=1e-12)


def test_hadamard_creates_superposition():
    # H|0> = (|0> + |1>)/sqrt(2) = |+>.
    zero = np.array([1, 0], dtype=np.complex128)
    plus = gates.H @ zero
    np.testing.assert_allclose(plus, np.array([1, 1]) / np.sqrt(2), atol=1e-12)


def test_rotations_reduce_to_identity_at_zero():
    for gate_fn in (gates.rx, gates.ry, gates.rz):
        np.testing.assert_allclose(gate_fn(0.0), I2, atol=1e-12)


def test_rx_pi_is_minus_i_times_x():
    # Rx(pi) = cos(pi/2) I - i sin(pi/2) X = -i X.
    np.testing.assert_allclose(gates.rx(np.pi), -1j * gates.X, atol=1e-12)


def test_rz_pi_is_minus_i_times_z():
    # Rz(pi) = diag(e^{-i pi/2}, e^{i pi/2}) = diag(-i, i) = -i Z.
    np.testing.assert_allclose(gates.rz(np.pi), -1j * gates.Z, atol=1e-12)


def test_ry_half_pi_maps_zero_to_plus():
    # Ry(pi/2)|0> = |+>.
    zero = np.array([1, 0], dtype=np.complex128)
    out = gates.ry(np.pi / 2) @ zero
    np.testing.assert_allclose(out, np.array([1, 1]) / np.sqrt(2), atol=1e-12)


def test_rx_pi_maps_zero_to_minus_i_one():
    # Rx(pi)|0> = -i|1>.
    zero = np.array([1, 0], dtype=np.complex128)
    out = gates.rx(np.pi) @ zero
    np.testing.assert_allclose(out, np.array([0, -1j]), atol=1e-12)
