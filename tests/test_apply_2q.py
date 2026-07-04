"""Tests for two-qubit gate embedding (StateVector.apply_2q).

Includes the canonical Bell-state construction as an end-to-end check.
"""

import numpy as np
import pytest

from qsim import gates
from qsim.state import StateVector


def basis(num_qubits, index):
    vec = np.zeros(2**num_qubits, dtype=np.complex128)
    vec[index] = 1.0
    return vec


def test_cnot_flips_target_when_control_is_one():
    # |10> -> |11>: control (qubit 0) is 1, so target (qubit 1) flips.
    sv = StateVector.from_amplitudes(basis(2, 2))  # |10>
    sv.apply_2q(gates.CNOT, 0, 1)
    np.testing.assert_allclose(sv.amplitudes, basis(2, 3), atol=1e-12)


def test_cnot_leaves_target_when_control_is_zero():
    # |00> -> |00> and |01> -> |01>.
    sv = StateVector(2).apply_2q(gates.CNOT, 0, 1)
    np.testing.assert_allclose(sv.amplitudes, basis(2, 0), atol=1e-12)

    sv = StateVector.from_amplitudes(basis(2, 1)).apply_2q(gates.CNOT, 0, 1)
    np.testing.assert_allclose(sv.amplitudes, basis(2, 1), atol=1e-12)


def test_swap_exchanges_qubits():
    # |01> -> |10>.
    sv = StateVector.from_amplitudes(basis(2, 1)).apply_2q(gates.SWAP, 0, 1)
    np.testing.assert_allclose(sv.amplitudes, basis(2, 2), atol=1e-12)


def test_cz_phases_only_the_11_state():
    # CZ multiplies |11> by -1 and leaves the others unchanged.
    plus_plus = np.full(4, 0.5, dtype=np.complex128)  # (|00>+|01>+|10>+|11>)/2
    sv = StateVector.from_amplitudes(plus_plus).apply_2q(gates.CZ, 0, 1)
    np.testing.assert_allclose(
        sv.amplitudes, np.array([0.5, 0.5, 0.5, -0.5]), atol=1e-12
    )


def test_cz_is_symmetric_in_its_qubits():
    plus_plus = np.full(4, 0.5, dtype=np.complex128)
    a = StateVector.from_amplitudes(plus_plus).apply_2q(gates.CZ, 0, 1)
    b = StateVector.from_amplitudes(plus_plus).apply_2q(gates.CZ, 1, 0)
    np.testing.assert_allclose(a.amplitudes, b.amplitudes, atol=1e-12)


def test_cnot_with_reversed_order_control_greater_than_target():
    # control = qubit 1, target = qubit 0. |01> has control=1 -> flip qubit 0 -> |11>.
    sv = StateVector.from_amplitudes(basis(2, 1)).apply_2q(gates.CNOT, 1, 0)
    np.testing.assert_allclose(sv.amplitudes, basis(2, 3), atol=1e-12)


def test_cnot_on_non_adjacent_qubits():
    # 3 qubits, control = qubit 0, target = qubit 2 (skipping qubit 1).
    # |100> has control 1 -> flip qubit 2 -> |101> = index 5.
    sv = StateVector.from_amplitudes(basis(3, 4)).apply_2q(gates.CNOT, 0, 2)
    np.testing.assert_allclose(sv.amplitudes, basis(3, 5), atol=1e-12)


def test_bell_state():
    # H on qubit 0, then CNOT(0, 1) on |00> gives (|00> + |11>)/sqrt(2).
    sv = StateVector(2).apply_1q(gates.H, 0).apply_2q(gates.CNOT, 0, 1)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(
        sv.amplitudes, np.array([inv_sqrt2, 0, 0, inv_sqrt2]), atol=1e-12
    )


def test_two_qubit_gate_preserves_norm():
    sv = StateVector(3).apply_1q(gates.H, 0).apply_2q(gates.CNOT, 0, 2)
    assert sv.is_normalized()


def test_swap_matches_explicit_adjacent_kron():
    # For adjacent in-order qubits, apply_2q must match I (x) SWAP.
    start = np.arange(8, dtype=np.complex128)
    start /= np.linalg.norm(start)
    sv = StateVector.from_amplitudes(start).apply_2q(gates.SWAP, 1, 2)
    operator = np.kron(np.eye(2, dtype=np.complex128), gates.SWAP)
    np.testing.assert_allclose(sv.amplitudes, operator @ start, atol=1e-12)


def test_returns_self_for_chaining():
    sv = StateVector(2)
    assert sv.apply_2q(gates.CNOT, 0, 1) is sv


def test_equal_qubits_raises():
    with pytest.raises(ValueError):
        StateVector(2).apply_2q(gates.CNOT, 1, 1)


@pytest.mark.parametrize("a,b", [(-1, 0), (0, 2), (0, 5)])
def test_out_of_range_raises(a, b):
    with pytest.raises(ValueError):
        StateVector(2).apply_2q(gates.CNOT, a, b)


def test_wrong_gate_shape_raises():
    with pytest.raises(ValueError):
        StateVector(2).apply_2q(np.eye(2, dtype=np.complex128), 0, 1)
