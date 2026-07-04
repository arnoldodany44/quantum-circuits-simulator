"""Tests for visualization helpers.

bloch_vector is pure and always tested; the plotting functions are tested with a
headless Agg backend and skipped if matplotlib is unavailable.
"""

import numpy as np
import pytest

from qsim import gates
from qsim.circuit import Circuit
from qsim.state import StateVector
from qsim.viz import bloch_vector


def test_bloch_vector_of_zero():
    assert bloch_vector(StateVector(1)) == pytest.approx((0.0, 0.0, 1.0))


def test_bloch_vector_of_one():
    sv = StateVector.from_amplitudes([0, 1])
    assert bloch_vector(sv) == pytest.approx((0.0, 0.0, -1.0))


def test_bloch_vector_of_plus():
    sv = StateVector(1).apply_1q(gates.H, 0)  # |+>
    assert bloch_vector(sv) == pytest.approx((1.0, 0.0, 0.0))


def test_bloch_vector_of_minus():
    sv = StateVector.from_amplitudes([1, -1], normalize=True)  # |->
    assert bloch_vector(sv) == pytest.approx((-1.0, 0.0, 0.0))


def test_bloch_vector_of_plus_i():
    sv = StateVector.from_amplitudes([1, 1j], normalize=True)  # |+i>
    assert bloch_vector(sv) == pytest.approx((0.0, 1.0, 0.0))


def test_bloch_vector_is_unit_for_pure_state():
    sv = StateVector(1).apply_1q(gates.ry(0.7), 0).apply_1q(gates.rz(1.3), 0)
    x, y, z = bloch_vector(sv)
    assert np.sqrt(x**2 + y**2 + z**2) == pytest.approx(1.0)


def test_bloch_vector_invariant_under_global_phase():
    base = StateVector(1).apply_1q(gates.ry(0.9), 0)
    phased = StateVector.from_amplitudes(np.exp(1j * 1.1) * base.amplitudes)
    assert bloch_vector(phased) == pytest.approx(bloch_vector(base))


def test_bloch_vector_requires_single_qubit():
    with pytest.raises(ValueError):
        bloch_vector(StateVector(2))


# --- plotting (require matplotlib) --------------------------------------------


def _mpl_axes():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    return matplotlib


def test_plot_bloch_returns_axes():
    _mpl_axes()
    from qsim.viz import plot_bloch

    ax = plot_bloch(StateVector(1).apply_1q(gates.H, 0))
    assert ax is not None


def test_plot_probabilities_returns_axes():
    _mpl_axes()
    from qsim.viz import plot_probabilities

    state = Circuit(2).h(0).cnot(0, 1).run()
    ax = plot_probabilities(state)
    assert ax is not None


def test_plot_histogram_returns_axes():
    _mpl_axes()
    from qsim.viz import plot_histogram

    ax = plot_histogram({"00": 500, "11": 500})
    assert ax is not None
