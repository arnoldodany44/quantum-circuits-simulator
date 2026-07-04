"""Tests for Born-rule probabilities and shot sampling."""

import numpy as np
import pytest

from qsim import gates
from qsim.circuit import Circuit
from qsim.measurement import probabilities, sample
from qsim.state import StateVector


def test_probabilities_of_ground_state():
    p = probabilities(StateVector(2))
    np.testing.assert_allclose(p, [1, 0, 0, 0], atol=1e-12)


def test_probabilities_of_bell_state():
    bell = Circuit(2).h(0).cnot(0, 1).run()
    np.testing.assert_allclose(probabilities(bell), [0.5, 0, 0, 0.5], atol=1e-12)


def test_probabilities_of_plus_state():
    plus = StateVector(1).apply_1q(gates.H, 0)
    np.testing.assert_allclose(probabilities(plus), [0.5, 0.5], atol=1e-12)


def test_probabilities_are_real_and_sum_to_one():
    sv = Circuit(3).h(0).cnot(0, 1).ry(0.9, 2).run()
    p = probabilities(sv)
    assert np.isrealobj(p)
    assert np.all(p >= 0)
    assert p.sum() == pytest.approx(1.0)


def test_sample_counts_sum_to_shots():
    bell = Circuit(2).h(0).cnot(0, 1).run()
    counts = sample(bell, shots=1000, seed=0)
    assert sum(counts.values()) == 1000


def test_sample_bell_only_yields_00_and_11():
    bell = Circuit(2).h(0).cnot(0, 1).run()
    counts = sample(bell, shots=2000, seed=42)
    assert set(counts) <= {"00", "11"}
    # Roughly balanced with a generous tolerance for statistical fluctuation.
    assert abs(counts["00"] - counts["11"]) < 300


def test_sample_is_reproducible_with_seed():
    bell = Circuit(2).h(0).cnot(0, 1).run()
    a = sample(bell, shots=500, seed=7)
    b = sample(bell, shots=500, seed=7)
    assert a == b


def test_sample_bitstring_is_big_endian():
    # |01>: qubit 0 = 0, qubit 1 = 1. Deterministic state -> single outcome "01".
    state = StateVector.from_amplitudes([0, 1, 0, 0])
    counts = sample(state, shots=10, seed=1)
    assert counts == {"01": 10}


def test_sample_bitstring_length_matches_qubits():
    ghz = Circuit(3).h(0).cnot(0, 1).cnot(1, 2).run()
    counts = sample(ghz, shots=100, seed=3)
    assert set(counts) <= {"000", "111"}
    assert all(len(k) == 3 for k in counts)


def test_deterministic_state_samples_single_outcome():
    counts = sample(StateVector(2), shots=50, seed=5)
    assert counts == {"00": 50}


@pytest.mark.parametrize("bad", [0, -1])
def test_non_positive_shots_raises(bad):
    with pytest.raises(ValueError):
        sample(StateVector(1), shots=bad)


@pytest.mark.parametrize("bad", [1.5, "10", None])
def test_non_int_shots_raises(bad):
    with pytest.raises(TypeError):
        sample(StateVector(1), shots=bad)


def test_sample_frequencies_approach_probabilities():
    # With many shots, observed frequencies should track the Born probabilities.
    sv = StateVector(1).apply_1q(gates.ry(2 * np.arccos(np.sqrt(0.25))), 0)
    # ry(2*arccos(sqrt(0.25)))|0> gives P(0)=0.25, P(1)=0.75.
    np.testing.assert_allclose(probabilities(sv), [0.25, 0.75], atol=1e-12)
    counts = sample(sv, shots=20000, seed=11)
    assert counts["0"] / 20000 == pytest.approx(0.25, abs=0.02)
    assert counts["1"] / 20000 == pytest.approx(0.75, abs=0.02)
