"""Tests for the fast (tensor-contraction) gate application routines.

The core guarantee is exact equivalence with the Kronecker-based methods, checked
on random states and gates across several qubit counts and layouts.
"""

import numpy as np
import pytest

from qsim import gates
from qsim.circuit import Circuit
from qsim.state import StateVector


def random_state(num_qubits, rng):
    amps = rng.standard_normal(2**num_qubits) + 1j * rng.standard_normal(2**num_qubits)
    return amps / np.linalg.norm(amps)


def random_unitary(dim, rng):
    # QR decomposition of a random complex matrix yields a unitary Q.
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(m)
    # Fix the phases so Q is deterministic-ish and unitary.
    q = q @ np.diag(np.exp(-1j * np.angle(np.diag(r))))
    return q


@pytest.mark.parametrize("num_qubits", [1, 2, 3, 4])
def test_apply_1q_fast_matches_kron(num_qubits):
    rng = np.random.default_rng(num_qubits)
    for target in range(num_qubits):
        start = random_state(num_qubits, rng)
        u = random_unitary(2, rng)
        slow = StateVector.from_amplitudes(start).apply_1q(u, target)
        fast = StateVector.from_amplitudes(start).apply_1q_fast(u, target)
        np.testing.assert_allclose(fast.amplitudes, slow.amplitudes, atol=1e-12)


@pytest.mark.parametrize("num_qubits", [2, 3, 4])
def test_apply_2q_fast_matches_kron(num_qubits):
    rng = np.random.default_rng(100 + num_qubits)
    for a in range(num_qubits):
        for b in range(num_qubits):
            if a == b:
                continue
            start = random_state(num_qubits, rng)
            g = random_unitary(4, rng)
            slow = StateVector.from_amplitudes(start).apply_2q(g, a, b)
            fast = StateVector.from_amplitudes(start).apply_2q_fast(g, a, b)
            np.testing.assert_allclose(fast.amplitudes, slow.amplitudes, atol=1e-12)


def test_fast_bit_flip_positions():
    # Sanity: same known behavior as the slow path.
    np.testing.assert_allclose(
        StateVector(2).apply_1q_fast(gates.X, 1).amplitudes, [0, 1, 0, 0], atol=1e-12
    )
    np.testing.assert_allclose(
        StateVector(2).apply_1q_fast(gates.X, 0).amplitudes, [0, 0, 1, 0], atol=1e-12
    )


def test_fast_preserves_norm():
    rng = np.random.default_rng(7)
    sv = StateVector.from_amplitudes(random_state(4, rng))
    sv.apply_1q_fast(gates.H, 1).apply_2q_fast(gates.SWAP, 0, 3)
    assert sv.is_normalized()


def test_circuit_run_fast_matches_slow_bell():
    slow = Circuit(2).h(0).cnot(0, 1).run()
    fast = Circuit(2).h(0).cnot(0, 1).run(fast=True)
    np.testing.assert_allclose(fast.amplitudes, slow.amplitudes, atol=1e-12)


def test_circuit_run_fast_matches_slow_ghz():
    build = lambda: Circuit(3).h(0).cnot(0, 1).cnot(1, 2)
    np.testing.assert_allclose(
        build().run(fast=True).amplitudes, build().run().amplitudes, atol=1e-12
    )


def test_circuit_run_fast_matches_slow_random_circuit():
    circuit = (
        Circuit(4)
        .h(0).rx(0.4, 1).cnot(0, 2).ry(1.1, 3).swap(1, 3).cz(0, 1).t(2)
    )
    np.testing.assert_allclose(
        circuit.run(fast=True).amplitudes, circuit.run().amplitudes, atol=1e-12
    )


def test_apply_1q_fast_returns_self():
    sv = StateVector(1)
    assert sv.apply_1q_fast(gates.X, 0) is sv


def test_apply_2q_fast_returns_self():
    sv = StateVector(2)
    assert sv.apply_2q_fast(gates.CNOT, 0, 1) is sv


@pytest.mark.parametrize("bad_target", [-1, 3])
def test_apply_1q_fast_out_of_range_raises(bad_target):
    with pytest.raises(ValueError):
        StateVector(3).apply_1q_fast(gates.X, bad_target)


def test_apply_2q_fast_equal_qubits_raises():
    with pytest.raises(ValueError):
        StateVector(2).apply_2q_fast(gates.CNOT, 0, 0)


def test_apply_1q_fast_wrong_shape_raises():
    with pytest.raises(ValueError):
        StateVector(2).apply_1q_fast(np.eye(4, dtype=np.complex128), 0)


def test_apply_2q_fast_wrong_shape_raises():
    with pytest.raises(ValueError):
        StateVector(2).apply_2q_fast(gates.X, 0, 1)
