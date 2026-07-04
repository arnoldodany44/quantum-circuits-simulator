"""Tests for multi-controlled single-qubit gates (StateVector.apply_controlled)."""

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
        (0b000, 0b000),  # controls 00 -> unchanged
        (0b100, 0b100),  # only one control set -> unchanged
        (0b010, 0b010),  # only one control set -> unchanged
        (0b110, 0b111),  # both controls set -> flip target
        (0b111, 0b110),  # both controls set -> flip target back
    ],
)
def test_toffoli_truth_table(in_index, out_index):
    # Controls = qubits 0 and 1, target = qubit 2.
    sv = StateVector.from_amplitudes(basis(3, in_index))
    sv.apply_controlled(gates.X, [0, 1], 2)
    np.testing.assert_allclose(sv.amplitudes, basis(3, out_index), atol=1e-12)


def test_single_control_matches_cnot():
    # apply_controlled(X, [0], 1) must equal the existing CNOT embedding.
    start = np.arange(4, dtype=np.complex128)
    start /= np.linalg.norm(start)
    a = StateVector.from_amplitudes(start).apply_controlled(gates.X, [0], 1)
    b = StateVector.from_amplitudes(start).apply_2q(gates.CNOT, 0, 1)
    np.testing.assert_allclose(a.amplitudes, b.amplitudes, atol=1e-12)


def test_control_z_matches_cz():
    start = np.arange(4, dtype=np.complex128)
    start /= np.linalg.norm(start)
    a = StateVector.from_amplitudes(start).apply_controlled(gates.Z, [0], 1)
    b = StateVector.from_amplitudes(start).apply_2q(gates.CZ, 0, 1)
    np.testing.assert_allclose(a.amplitudes, b.amplitudes, atol=1e-12)


def test_triple_control_x_only_flips_when_all_controls_set():
    # 4 qubits, controls = 0,1,2, target = 3.
    # |1110> -> |1111> (all controls 1); |1010> stays (a control is 0).
    flipped = StateVector.from_amplitudes(basis(4, 0b1110)).apply_controlled(
        gates.X, [0, 1, 2], 3
    )
    np.testing.assert_allclose(flipped.amplitudes, basis(4, 0b1111), atol=1e-12)

    unchanged = StateVector.from_amplitudes(basis(4, 0b1010)).apply_controlled(
        gates.X, [0, 1, 2], 3
    )
    np.testing.assert_allclose(unchanged.amplitudes, basis(4, 0b1010), atol=1e-12)


def test_controls_in_arbitrary_positions_and_order():
    # 3 qubits, controls = qubits 2 and 0 (out of order, non-adjacent), target 1.
    # |101> has both controls (0 and 2) set -> flip qubit 1 -> |111>.
    sv = StateVector.from_amplitudes(basis(3, 0b101)).apply_controlled(
        gates.X, [2, 0], 1
    )
    np.testing.assert_allclose(sv.amplitudes, basis(3, 0b111), atol=1e-12)


def test_controlled_hadamard_on_superposed_control():
    # Control qubit 0 in |+>, target qubit 1 in |0>: (|0>+|1>)/sqrt2 (x) |0>.
    # C-H applies H to target only in the |1> control branch:
    #   (|00> + |1>H|0>)/sqrt2 = (|00> + |10>/sqrt2 + |11>/sqrt2)/sqrt2.
    sv = StateVector(2).apply_1q(gates.H, 0).apply_controlled(gates.H, [0], 1)
    # Amplitude layout [00, 01, 10, 11]:
    expected = np.array([1 / np.sqrt(2), 0.0, 0.5, 0.5], dtype=np.complex128)
    np.testing.assert_allclose(sv.amplitudes, expected, atol=1e-12)


def test_apply_controlled_preserves_norm():
    sv = StateVector(4).apply_1q(gates.H, 0).apply_1q(gates.H, 1)
    sv.apply_controlled(gates.ry(0.9), [0, 1], 3)
    assert sv.is_normalized()


def test_returns_self_for_chaining():
    sv = StateVector(3)
    assert sv.apply_controlled(gates.X, [0, 1], 2) is sv


def test_no_controls_raises():
    with pytest.raises(ValueError):
        StateVector(2).apply_controlled(gates.X, [], 1)


def test_target_in_controls_raises():
    with pytest.raises(ValueError):
        StateVector(2).apply_controlled(gates.X, [1], 1)


def test_duplicate_controls_raises():
    with pytest.raises(ValueError):
        StateVector(3).apply_controlled(gates.X, [0, 0], 2)


def test_out_of_range_raises():
    with pytest.raises(ValueError):
        StateVector(2).apply_controlled(gates.X, [0], 5)


def test_wrong_gate_shape_raises():
    with pytest.raises(ValueError):
        StateVector(3).apply_controlled(np.eye(4, dtype=np.complex128), [0], 2)


# --- Circuit integration ------------------------------------------------------


def test_circuit_toffoli_truth_table():
    sv = Circuit(3).ccx(0, 1, 2).run(
        initial_state=StateVector.from_amplitudes(basis(3, 0b110))
    )
    np.testing.assert_allclose(sv.amplitudes, basis(3, 0b111), atol=1e-12)


def test_circuit_toffoli_alias():
    a = Circuit(3).toffoli(0, 1, 2)
    b = Circuit(3).ccx(0, 1, 2)
    assert a.ops[0][0] == b.ops[0][0] == "ctrl"


def test_circuit_mcx_builds_ghz_like_flip():
    # Prepare |111> on 3 qubits via X gates, then C^2 X flips target: |111>->|110>.
    sv = Circuit(3).x(0).x(1).x(2).mcx([0, 1], 2).run()
    np.testing.assert_allclose(sv.amplitudes, basis(3, 0b110), atol=1e-12)


def test_circuit_controlled_generic():
    sv = Circuit(2).h(0).controlled(gates.Z, [0], 1).run()
    # C-Z on (H|0>)(x)|0> = (|00>+|10>)/sqrt2 leaves it unchanged (target is |0>).
    np.testing.assert_allclose(
        sv.amplitudes, np.array([1, 0, 1, 0]) / np.sqrt(2), atol=1e-12
    )


def test_circuit_controlled_no_controls_raises():
    with pytest.raises(ValueError):
        Circuit(2).controlled(gates.X, [], 1)
