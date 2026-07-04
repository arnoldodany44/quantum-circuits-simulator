"""Tests for controlled two-qubit gates (StateVector.apply_controlled_2q), incl. CSWAP."""

import numpy as np
import pytest

from qsim import gates
from qsim.circuit import Circuit
from qsim.state import StateVector


def basis(num_qubits, index):
    vec = np.zeros(2**num_qubits, dtype=np.complex128)
    vec[index] = 1.0
    return vec


@pytest.mark.parametrize(
    "in_index,out_index",
    [
        (0b000, 0b000),  # control 0 -> no swap
        (0b001, 0b001),  # control 0 -> no swap
        (0b010, 0b010),  # control 0 -> no swap
        (0b100, 0b100),  # control 1, targets 00 -> unchanged
        (0b101, 0b110),  # control 1, swap targets 01 -> 10
        (0b110, 0b101),  # control 1, swap targets 10 -> 01
        (0b111, 0b111),  # control 1, targets 11 -> unchanged
    ],
)
def test_cswap_truth_table(in_index, out_index):
    # control = qubit 0, targets = qubits 1 and 2.
    sv = StateVector.from_amplitudes(basis(3, in_index))
    sv.apply_controlled_2q(gates.SWAP, [0], 1, 2)
    np.testing.assert_allclose(sv.amplitudes, basis(3, out_index), atol=1e-12)


def test_control_zero_is_identity():
    start = np.arange(8, dtype=np.complex128)
    start /= np.linalg.norm(start)
    # Force control (qubit 0) to |0> subspace by zeroing the |1..> half.
    start[4:] = 0
    start /= np.linalg.norm(start)
    sv = StateVector.from_amplitudes(start).apply_controlled_2q(gates.SWAP, [0], 1, 2)
    np.testing.assert_allclose(sv.amplitudes, start, atol=1e-12)


def test_cswap_matches_swap_when_control_forced_one():
    # In the control=1 subspace, CSWAP acts as SWAP on the targets.
    # Build a state with control qubit 0 = |1>, targets arbitrary.
    targets = np.arange(4, dtype=np.complex128) + 1
    targets /= np.linalg.norm(targets)
    full = np.zeros(8, dtype=np.complex128)
    full[4:] = targets  # |1> (x) targets
    cs = StateVector.from_amplitudes(full).apply_controlled_2q(gates.SWAP, [0], 1, 2)
    # Compare against plain SWAP applied to the two target qubits.
    sw = StateVector.from_amplitudes(full).apply_2q(gates.SWAP, 1, 2)
    np.testing.assert_allclose(cs.amplitudes, sw.amplitudes, atol=1e-12)


def test_ccswap_two_controls():
    # 4 qubits, controls = 0,1, targets = 2,3. Swap only when both controls 1.
    # |1101> -> |1110| (controls 11, swap targets 01 -> 10).
    sv = StateVector.from_amplitudes(basis(4, 0b1101)).apply_controlled_2q(
        gates.SWAP, [0, 1], 2, 3
    )
    np.testing.assert_allclose(sv.amplitudes, basis(4, 0b1110), atol=1e-12)

    # |1001| has a control = 0 -> unchanged.
    sv2 = StateVector.from_amplitudes(basis(4, 0b1001)).apply_controlled_2q(
        gates.SWAP, [0, 1], 2, 3
    )
    np.testing.assert_allclose(sv2.amplitudes, basis(4, 0b1001), atol=1e-12)


def test_non_adjacent_control_and_targets():
    # control = qubit 3, targets = qubits 0 and 2. |1010> -> swap q0,q2.
    # bits (q0 q1 q2 q3) = (1 0 1 0); control q3 = 0 -> unchanged.
    unchanged = StateVector.from_amplitudes(basis(4, 0b1010)).apply_controlled_2q(
        gates.SWAP, [3], 0, 2
    )
    np.testing.assert_allclose(unchanged.amplitudes, basis(4, 0b1010), atol=1e-12)
    # (q0 q1 q2 q3) = (1 0 0 1): control q3 = 1, swap q0<->q2: 1,0 -> 0,1 => (0 0 1 1).
    swapped = StateVector.from_amplitudes(basis(4, 0b1001)).apply_controlled_2q(
        gates.SWAP, [3], 0, 2
    )
    np.testing.assert_allclose(swapped.amplitudes, basis(4, 0b0011), atol=1e-12)


def test_preserves_norm():
    sv = StateVector(4).apply_1q(gates.H, 0).apply_1q(gates.H, 1)
    sv.apply_controlled_2q(gates.SWAP, [0], 2, 3)
    assert sv.is_normalized()


def test_returns_self_for_chaining():
    sv = StateVector(3)
    assert sv.apply_controlled_2q(gates.SWAP, [0], 1, 2) is sv


def test_no_controls_raises():
    with pytest.raises(ValueError):
        StateVector(3).apply_controlled_2q(gates.SWAP, [], 1, 2)


def test_overlapping_control_and_target_raises():
    with pytest.raises(ValueError):
        StateVector(3).apply_controlled_2q(gates.SWAP, [1], 1, 2)


def test_equal_targets_raises():
    with pytest.raises(ValueError):
        StateVector(3).apply_controlled_2q(gates.SWAP, [0], 1, 1)


def test_wrong_gate_shape_raises():
    with pytest.raises(ValueError):
        StateVector(3).apply_controlled_2q(gates.X, [0], 1, 2)


# --- Circuit integration ------------------------------------------------------


def test_circuit_cswap_truth_table():
    sv = Circuit(3).cswap(0, 1, 2).run(
        initial_state=StateVector.from_amplitudes(basis(3, 0b101))
    )
    np.testing.assert_allclose(sv.amplitudes, basis(3, 0b110), atol=1e-12)


def test_circuit_fredkin_alias():
    a = Circuit(3).fredkin(0, 1, 2)
    b = Circuit(3).cswap(0, 1, 2)
    assert a.ops[0][0] == b.ops[0][0] == "ctrl2"


def test_circuit_controlled_2q_generic():
    # Controlled-CZ-like: control 0, CZ on targets 1,2 applied to |111>.
    sv = Circuit(3).controlled_2q(gates.CZ, [0], 1, 2).run(
        initial_state=StateVector.from_amplitudes(basis(3, 0b111))
    )
    # control=1, CZ phases |..11> -> -1.
    np.testing.assert_allclose(sv.amplitudes, -basis(3, 0b111), atol=1e-12)


def test_circuit_controlled_2q_no_controls_raises():
    with pytest.raises(ValueError):
        Circuit(3).controlled_2q(gates.SWAP, [], 1, 2)
