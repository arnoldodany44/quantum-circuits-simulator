"""Tests for single-qubit gate embedding (StateVector.apply_1q).

Results are checked against the worked examples from the design discussion:
the position of the gate in the Kronecker product decides which qubit it acts
on, in big-endian ordering (qubit 0 = most significant bit).
"""

import numpy as np
import pytest

from qsim import gates
from qsim.state import StateVector


def basis(num_qubits, index):
    """Return the computational basis state |index> on num_qubits qubits."""
    vec = np.zeros(2**num_qubits, dtype=np.complex128)
    vec[index] = 1.0
    return vec


def test_hadamard_on_single_qubit_creates_plus():
    sv = StateVector(1).apply_1q(gates.H, 0)
    np.testing.assert_allclose(sv.amplitudes, np.array([1, 1]) / np.sqrt(2), atol=1e-12)


def test_x_on_qubit1_flips_least_significant_bit():
    # |00> -> |01>: index 0 -> index 1.
    sv = StateVector(2).apply_1q(gates.X, 1)
    np.testing.assert_allclose(sv.amplitudes, basis(2, 1), atol=1e-12)


def test_x_on_qubit0_flips_most_significant_bit():
    # |00> -> |10>: index 0 -> index 2 (big-endian).
    sv = StateVector(2).apply_1q(gates.X, 0)
    np.testing.assert_allclose(sv.amplitudes, basis(2, 2), atol=1e-12)


def test_x_on_middle_qubit_of_three():
    # |000> -> |010>: index 0 -> index 2.
    sv = StateVector(3).apply_1q(gates.X, 1)
    np.testing.assert_allclose(sv.amplitudes, basis(3, 2), atol=1e-12)


def test_identity_leaves_state_unchanged():
    sv = StateVector(3).apply_1q(gates.X, 2)
    before = sv.amplitudes.copy()
    sv.apply_1q(gates.I, 1)
    np.testing.assert_allclose(sv.amplitudes, before, atol=1e-12)


def test_double_hadamard_returns_to_zero():
    # H is its own inverse, so H H |0> = |0>.
    sv = StateVector(2).apply_1q(gates.H, 0).apply_1q(gates.H, 0)
    np.testing.assert_allclose(sv.amplitudes, basis(2, 0), atol=1e-12)


def test_apply_preserves_norm():
    sv = StateVector(3).apply_1q(gates.H, 0).apply_1q(gates.ry(0.7), 2)
    assert sv.is_normalized()


def test_apply_matches_explicit_kron():
    # Cross-check the embedding against an explicitly built I (x) H operator.
    sv = StateVector(2).apply_1q(gates.H, 1)
    operator = np.kron(np.eye(2, dtype=np.complex128), gates.H)
    expected = operator @ basis(2, 0)
    np.testing.assert_allclose(sv.amplitudes, expected, atol=1e-12)


def test_returns_self_for_chaining():
    sv = StateVector(1)
    assert sv.apply_1q(gates.X, 0) is sv


@pytest.mark.parametrize("bad_target", [-1, 2, 5])
def test_target_out_of_range_raises(bad_target):
    with pytest.raises(ValueError):
        StateVector(2).apply_1q(gates.X, bad_target)


def test_non_int_target_raises():
    with pytest.raises(TypeError):
        StateVector(2).apply_1q(gates.X, 1.0)


def test_wrong_gate_shape_raises():
    with pytest.raises(ValueError):
        StateVector(2).apply_1q(np.eye(4, dtype=np.complex128), 0)
