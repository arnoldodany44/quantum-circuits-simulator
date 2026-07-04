"""Tests for the Circuit class: construction, ordering, and execution."""

import numpy as np
import pytest

from qsim import gates
from qsim.circuit import Circuit
from qsim.state import StateVector


def test_empty_circuit_returns_ground_state():
    sv = Circuit(3).run()
    expected = np.zeros(8, dtype=np.complex128)
    expected[0] = 1.0
    np.testing.assert_allclose(sv.amplitudes, expected, atol=1e-12)


def test_bell_state_via_named_methods():
    sv = Circuit(2).h(0).cnot(0, 1).run()
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(
        sv.amplitudes, np.array([inv_sqrt2, 0, 0, inv_sqrt2]), atol=1e-12
    )


def test_ghz_state():
    # H(0), CNOT(0,1), CNOT(1,2) -> (|000> + |111>)/sqrt(2).
    sv = Circuit(3).h(0).cnot(0, 1).cnot(1, 2).run()
    expected = np.zeros(8, dtype=np.complex128)
    expected[0] = expected[7] = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(sv.amplitudes, expected, atol=1e-12)


def test_gate_order_matters():
    # X then H differs from H then X on qubit 0.
    a = Circuit(1).x(0).h(0).run()
    b = Circuit(1).h(0).x(0).run()
    assert not np.allclose(a.amplitudes, b.amplitudes)


def test_named_methods_match_generic_add():
    named = Circuit(2).h(0).cnot(0, 1).run()
    generic = (
        Circuit(2)
        .add_1q(gates.H, 0)
        .add_2q(gates.CNOT, 0, 1)
        .run()
    )
    np.testing.assert_allclose(named.amplitudes, generic.amplitudes, atol=1e-12)


def test_len_and_repr():
    c = Circuit(2).h(0).cnot(0, 1)
    assert len(c) == 2
    assert "num_qubits=2" in repr(c)


def test_run_from_initial_state_does_not_mutate_it():
    start = StateVector.from_amplitudes([0, 1, 0, 0])  # |01>
    circuit = Circuit(2).x(0)  # flip qubit 0: |01> -> |11>
    out = circuit.run(initial_state=start)
    np.testing.assert_allclose(out.amplitudes, np.array([0, 0, 0, 1]), atol=1e-12)
    # The provided state is untouched.
    np.testing.assert_allclose(start.amplitudes, np.array([0, 1, 0, 0]), atol=1e-12)


def test_rotation_convenience_method_captures_angle():
    theta = 0.73
    from_circuit = Circuit(1).ry(theta, 0).run()
    expected = StateVector(1).apply_1q(gates.ry(theta), 0)
    np.testing.assert_allclose(from_circuit.amplitudes, expected.amplitudes, atol=1e-12)


def test_initial_state_qubit_mismatch_raises():
    start = StateVector(3)
    with pytest.raises(ValueError):
        Circuit(2).run(initial_state=start)


@pytest.mark.parametrize("bad", [0, -1])
def test_bad_num_qubits_raises(bad):
    with pytest.raises(ValueError):
        Circuit(bad)


def test_out_of_range_qubit_raises_at_build_time():
    with pytest.raises(ValueError):
        Circuit(2).h(5)


def test_duplicate_qubit_in_two_qubit_gate_raises():
    with pytest.raises(ValueError):
        Circuit(2).cnot(1, 1)
