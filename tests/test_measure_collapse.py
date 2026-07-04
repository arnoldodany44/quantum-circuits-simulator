"""Tests for projective measurement with collapse (StateVector.measure/measure_all)."""

import numpy as np
import pytest

from qsim import gates
from qsim.circuit import Circuit
from qsim.state import StateVector


def basis(num_qubits, index):
    vec = np.zeros(2**num_qubits, dtype=np.complex128)
    vec[index] = 1.0
    return vec


def test_measure_zero_state_is_deterministic():
    sv = StateVector(1)
    assert sv.measure(0, seed=123) == 0
    # State is unchanged (still |0>).
    np.testing.assert_allclose(sv.amplitudes, basis(1, 0), atol=1e-12)


def test_measure_one_state_is_deterministic():
    sv = StateVector.from_amplitudes(basis(1, 1))  # |1>
    assert sv.measure(0, seed=7) == 1
    np.testing.assert_allclose(sv.amplitudes, basis(1, 1), atol=1e-12)


def test_measure_collapses_plus_state_to_basis():
    sv = StateVector(1).apply_1q(gates.H, 0)
    outcome = sv.measure(0, seed=1)
    # After measuring, the state is exactly |outcome> (norm 1, single amplitude).
    np.testing.assert_allclose(sv.amplitudes, basis(1, outcome), atol=1e-12)
    assert sv.is_normalized()


def test_measure_is_reproducible_with_seed():
    a = StateVector(1).apply_1q(gates.H, 0)
    b = StateVector(1).apply_1q(gates.H, 0)
    assert a.measure(0, seed=99) == b.measure(0, seed=99)


def test_bell_measurement_forces_correlated_outcome():
    # Measuring qubit 0 of the Bell state collapses the whole state to |bb>.
    for seed in range(8):
        bell = Circuit(2).h(0).cnot(0, 1).run()
        b = bell.measure(0, seed=seed)
        np.testing.assert_allclose(
            bell.amplitudes, basis(2, 0b00 if b == 0 else 0b11), atol=1e-12
        )
        # The second qubit is now determined: measuring it yields the same bit.
        assert bell.measure(1, seed=seed + 100) == b


def test_measure_marginal_probability_frequencies():
    # Prepare P(1) = 0.75 on a single qubit and check measured frequencies.
    theta = 2 * np.arccos(np.sqrt(0.25))  # P(0)=0.25, P(1)=0.75
    ones = 0
    trials = 4000
    for k in range(trials):
        sv = StateVector(1).apply_1q(gates.ry(theta), 0)
        ones += sv.measure(0, seed=k)
    assert ones / trials == pytest.approx(0.75, abs=0.03)


def test_measure_partial_leaves_other_qubit_superposed():
    # 2 qubits: qubit 0 in |1> (via X), qubit 1 in |+> (via H).
    # Measuring qubit 0 gives 1 and leaves qubit 1 still in superposition.
    sv = StateVector(2).apply_1q(gates.X, 0).apply_1q(gates.H, 1)
    assert sv.measure(0, seed=3) == 1
    # Remaining state: |1> (x) |+> = (|10> + |11>)/sqrt(2).
    np.testing.assert_allclose(
        sv.amplitudes, np.array([0, 0, 1, 1]) / np.sqrt(2), atol=1e-12
    )


def test_measure_out_of_range_raises():
    with pytest.raises(ValueError):
        StateVector(2).measure(5)


def test_measure_non_int_raises():
    with pytest.raises(TypeError):
        StateVector(2).measure(1.0)


# --- measure_all --------------------------------------------------------------


def test_measure_all_bell_yields_correlated_bitstring():
    for seed in range(8):
        bell = Circuit(2).h(0).cnot(0, 1).run()
        outcome = bell.measure_all(seed=seed)
        assert outcome in {"00", "11"}
        index = int(outcome, 2)
        np.testing.assert_allclose(bell.amplitudes, basis(2, index), atol=1e-12)


def test_measure_all_ghz_yields_000_or_111():
    ghz = Circuit(3).h(0).cnot(0, 1).cnot(1, 2).run()
    assert ghz.measure_all(seed=5) in {"000", "111"}


def test_measure_all_deterministic_state():
    sv = StateVector.from_amplitudes(basis(3, 0b101))
    assert sv.measure_all(seed=0) == "101"


def test_measure_all_is_reproducible_with_seed():
    a = Circuit(2).h(0).h(1).run()
    b = Circuit(2).h(0).h(1).run()
    assert a.measure_all(seed=42) == b.measure_all(seed=42)


def test_measure_all_collapses_to_single_basis_state():
    sv = Circuit(3).h(0).h(1).h(2).run()
    outcome = sv.measure_all(seed=11)
    np.testing.assert_allclose(sv.amplitudes, basis(3, int(outcome, 2)), atol=1e-12)
    assert sv.is_normalized()
