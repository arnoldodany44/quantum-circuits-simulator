"""Measurement for ``qsim``: Born-rule probabilities and shot sampling.

Born's rule
-----------
Measuring the state ``|psi> = sum_i c_i |i>`` in the computational basis yields
outcome ``|i>`` with probability equal to the squared magnitude of its amplitude:

.. math::

    p_i = |<i|psi>|^2 = |c_i|^2.

For a normalized state ``sum_i |c_i|^2 = 1``, so the ``p_i`` form a valid
probability distribution. :func:`probabilities` returns this exact distribution.

Sampling
--------
A real measurement collapses the state to a single outcome. Running ``N`` shots
means drawing ``N`` independent samples from the categorical distribution
``{p_i}`` and counting how often each basis state occurs. The expected count of
outcome ``|i>`` is ``N * p_i``; as ``N`` grows, the observed frequencies converge
to ``p_i``. :func:`sample` performs this and returns the counts keyed by
big-endian bitstrings (leftmost character = qubit 0).
"""

from __future__ import annotations

import numpy as np

from qsim.state import StateVector


def probabilities(state: StateVector) -> np.ndarray:
    """Return the Born-rule probability distribution over basis states.

    Args:
        state: The quantum state to measure.

    Returns:
        A real ``float64`` array ``p`` of length ``2**n`` with ``p_i = |c_i|^2``.
        For a normalized state the entries sum to 1.
    """
    amps = state.amplitudes
    # |c_i|^2 = c_i * conj(c_i); the result is real and non-negative.
    return np.abs(amps) ** 2


def sample(state: StateVector, shots: int, seed: int | None = None) -> dict[str, int]:
    """Sample ``shots`` measurements and return outcome counts.

    Args:
        state: The quantum state to measure.
        shots: Number of measurements to perform. Must be a positive integer.
        seed: Optional seed for the random number generator, for reproducibility.

    Returns:
        A dict mapping each observed outcome (a big-endian bitstring of length
        ``n``, e.g. ``"01"``) to the number of times it occurred. Only outcomes
        that actually occurred appear as keys; the counts sum to ``shots``.

    Raises:
        TypeError: If ``shots`` is not an integer.
        ValueError: If ``shots`` is not positive.
    """
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)):
        raise TypeError(f"shots must be an int, got {type(shots).__name__}")
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")

    probs = probabilities(state)
    # Renormalize to guard against tiny floating-point drift so the vector is a
    # valid probability distribution for the sampler.
    total = probs.sum()
    if total == 0.0:
        raise ValueError("cannot sample from a zero-norm state")
    probs = probs / total

    rng = np.random.default_rng(seed)
    num_qubits = state.num_qubits
    outcomes = rng.choice(probs.shape[0], size=shots, p=probs)

    counts: dict[str, int] = {}
    for index, count in zip(*np.unique(outcomes, return_counts=True)):
        bitstring = format(int(index), f"0{num_qubits}b")
        counts[bitstring] = int(count)
    return counts
