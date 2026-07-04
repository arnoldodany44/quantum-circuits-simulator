"""Tests for the StateVector representation.

Every assertion is checked against an analytically known result: the all-zeros
state has a single amplitude of 1, norms are computed by hand, etc.
"""

import numpy as np
import pytest

from qsim.state import StateVector


def test_zero_state_is_ground_state():
    # |000> lives in an 8-dimensional space with amplitude 1 at index 0.
    sv = StateVector(3)
    assert sv.num_qubits == 3
    assert sv.dim == 8
    expected = np.zeros(8, dtype=np.complex128)
    expected[0] = 1.0
    np.testing.assert_array_equal(sv.amplitudes, expected)


def test_single_qubit_zero_state():
    sv = StateVector(1)
    np.testing.assert_array_equal(sv.amplitudes, np.array([1, 0], dtype=np.complex128))


def test_amplitudes_are_complex128():
    sv = StateVector(2)
    assert sv.amplitudes.dtype == np.complex128


def test_ground_state_is_normalized():
    sv = StateVector(4)
    assert sv.norm() == pytest.approx(1.0)
    assert sv.is_normalized()


@pytest.mark.parametrize("bad", [0, -1, -5])
def test_non_positive_num_qubits_raises(bad):
    with pytest.raises(ValueError):
        StateVector(bad)


@pytest.mark.parametrize("bad", [1.5, "2", None, True])
def test_non_int_num_qubits_raises(bad):
    with pytest.raises(TypeError):
        StateVector(bad)


def test_from_amplitudes_bell_state():
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    bell = StateVector.from_amplitudes([inv_sqrt2, 0, 0, inv_sqrt2])
    assert bell.num_qubits == 2
    assert bell.dim == 4
    assert bell.is_normalized()
    np.testing.assert_allclose(
        bell.amplitudes, np.array([inv_sqrt2, 0, 0, inv_sqrt2], dtype=np.complex128)
    )


@pytest.mark.parametrize("bad_length", [1, 3, 5, 6, 7])
def test_from_amplitudes_rejects_non_power_of_two(bad_length):
    with pytest.raises(ValueError):
        StateVector.from_amplitudes([1] * bad_length)


def test_norm_of_unnormalized_amplitudes():
    # [1, 1, 1, 1] has norm sqrt(4) = 2.
    sv = StateVector.from_amplitudes([1, 1, 1, 1])
    assert sv.norm() == pytest.approx(2.0)
    assert not sv.is_normalized()


def test_normalize_gives_unit_norm_and_preserves_direction():
    sv = StateVector.from_amplitudes([3, 4, 0, 0])  # norm = 5
    sv.normalize()
    assert sv.is_normalized()
    # Direction preserved: [3, 4, 0, 0] / 5.
    np.testing.assert_allclose(
        sv.amplitudes, np.array([0.6, 0.8, 0, 0], dtype=np.complex128)
    )


def test_from_amplitudes_with_normalize_flag():
    sv = StateVector.from_amplitudes([1, 1, 1, 1], normalize=True)
    assert sv.is_normalized()
    np.testing.assert_allclose(sv.amplitudes, np.full(4, 0.5, dtype=np.complex128))


def test_normalize_zero_vector_raises():
    sv = StateVector.from_amplitudes([0, 0, 0, 0])
    with pytest.raises(ValueError):
        sv.normalize()
