"""Quantum state representation for the ``qsim`` simulator.

The state of an ``n``-qubit system is a *statevector*: a complex vector of
``2**n`` amplitudes,

.. math::

    |psi> = sum_{i=0}^{2**n - 1} c_i |i>,
    \\qquad c_i in C,
    \\qquad sum_i |c_i|^2 = 1.

Each amplitude ``c_i`` is the (complex) coefficient of the computational basis
state ``|i>``. The requirement ``sum_i |c_i|^2 = 1`` is the normalization
condition: the total probability of all measurement outcomes must be 1.

Qubit ordering (big-endian)
---------------------------
A basis index ``i`` written in binary as ``b_0 b_1 ... b_{n-1}`` denotes the
computational basis state ``|b_0 b_1 ... b_{n-1}>``, where ``b_0`` is the *most
significant* bit and corresponds to qubit 0. For example, with ``n = 3`` the
index ``6 = 110b`` is the state ``|110>``: qubit 0 = 1, qubit 1 = 1, qubit 2 = 0.

This convention is fixed across the whole package. It makes the ket read left to
right in the same order the qubits are indexed.
"""

from __future__ import annotations

import numpy as np


class StateVector:
    """A pure quantum state stored as a dense complex statevector.

    The amplitudes are held in a NumPy array of dtype ``complex128`` and shape
    ``(2**num_qubits,)``. A freshly constructed state is initialized to the
    all-zeros computational basis state ``|0...0>``, i.e. amplitude 1 at index 0
    and 0 everywhere else.
    """

    def __init__(self, num_qubits: int) -> None:
        """Create the all-zeros state ``|0...0>`` on ``num_qubits`` qubits.

        Args:
            num_qubits: Number of qubits ``n``; the state lives in a space of
                dimension ``2**n``. Must be a positive integer.

        Raises:
            TypeError: If ``num_qubits`` is not an integer.
            ValueError: If ``num_qubits`` is less than 1.
        """
        if isinstance(num_qubits, bool) or not isinstance(num_qubits, (int, np.integer)):
            raise TypeError(f"num_qubits must be an int, got {type(num_qubits).__name__}")
        if num_qubits < 1:
            raise ValueError(f"num_qubits must be >= 1, got {num_qubits}")

        self._num_qubits = int(num_qubits)
        self._vector = np.zeros(2**self._num_qubits, dtype=np.complex128)
        # |0...0> has amplitude 1 at basis index 0 and 0 elsewhere.
        self._vector[0] = 1.0

    @classmethod
    def from_amplitudes(cls, amplitudes, *, normalize: bool = False) -> "StateVector":
        """Build a state directly from an explicit list/array of amplitudes.

        This is primarily a convenience for tests and examples, where we want to
        construct a known state (e.g. the Bell state ``[1/sqrt(2), 0, 0,
        1/sqrt(2)]``) and compare against it.

        Args:
            amplitudes: A 1-D sequence of complex amplitudes. Its length must be
                a power of two and at least 2 (i.e. at least one qubit).
            normalize: If True, rescale the amplitudes to unit L2 norm after
                loading them. If False (default), the amplitudes are stored as
                given and no normalization is enforced.

        Returns:
            A new ``StateVector`` whose amplitudes are a copy of ``amplitudes``.

        Raises:
            ValueError: If the length is not a power of two >= 2.
        """
        arr = np.asarray(amplitudes, dtype=np.complex128).ravel()
        size = arr.shape[0]
        if size < 2 or (size & (size - 1)) != 0:
            raise ValueError(
                f"number of amplitudes must be a power of two >= 2, got {size}"
            )

        num_qubits = size.bit_length() - 1  # log2(size) for exact powers of two
        state = cls(num_qubits)
        state._vector = arr.copy()
        if normalize:
            state.normalize()
        return state

    @property
    def num_qubits(self) -> int:
        """Number of qubits ``n`` in the system."""
        return self._num_qubits

    @property
    def dim(self) -> int:
        """Dimension of the state space, ``2**num_qubits``."""
        return self._vector.shape[0]

    @property
    def amplitudes(self) -> np.ndarray:
        """The underlying complex amplitude array of shape ``(2**n,)``."""
        return self._vector

    def norm(self) -> float:
        """Return the L2 norm ``sqrt(sum_i |c_i|^2)`` of the statevector.

        For a physical (normalized) state this equals 1.
        """
        return float(np.linalg.norm(self._vector))

    def is_normalized(self, tol: float = 1e-10) -> bool:
        """Return True if the statevector has unit norm within ``tol``."""
        return abs(self.norm() - 1.0) <= tol

    def normalize(self) -> "StateVector":
        """Rescale the state in place to unit L2 norm and return ``self``.

        Dividing by the norm enforces ``sum_i |c_i|^2 = 1`` without changing the
        state's direction (its physical content).

        Raises:
            ValueError: If the current norm is zero (the zero vector cannot be
                normalized into a valid quantum state).
        """
        n = self.norm()
        if n == 0.0:
            raise ValueError("cannot normalize a zero-norm statevector")
        self._vector /= n
        return self

    def apply_1q(self, gate, target: int) -> "StateVector":
        """Apply a single-qubit gate ``U`` to ``target`` in place; return ``self``.

        The 2x2 gate is embedded into the full ``2**n``-dimensional space by
        taking the Kronecker product of ``U`` at the target position with the
        identity on every other qubit:

        .. math::

            M = I_{2^t} (x) U (x) I_{2^{n - t - 1}},
            \\qquad |psi'> = M |psi>,

        where ``t = target``. In big-endian ordering qubit 0 is the *leftmost*
        (most significant) factor of the product, so we build ``M`` by folding a
        Kronecker product over qubits ``0, 1, ..., n-1``, using ``U`` at the
        target index and the 2x2 identity elsewhere.

        Args:
            gate: A 2x2 array-like (typically unitary) acting on one qubit.
            target: Index of the qubit the gate acts on, in ``[0, num_qubits)``.

        Returns:
            ``self``, to allow chaining.

        Raises:
            TypeError: If ``target`` is not an integer.
            ValueError: If ``gate`` is not 2x2 or ``target`` is out of range.
        """
        u = np.asarray(gate, dtype=np.complex128)
        if u.shape != (2, 2):
            raise ValueError(f"gate must be a 2x2 matrix, got shape {u.shape}")
        if isinstance(target, bool) or not isinstance(target, (int, np.integer)):
            raise TypeError(f"target must be an int, got {type(target).__name__}")
        if not 0 <= target < self._num_qubits:
            raise ValueError(
                f"target {target} out of range for {self._num_qubits} qubits"
            )

        identity = np.eye(2, dtype=np.complex128)
        # Fold the Kronecker product from qubit 0 (leftmost) to n-1 (rightmost),
        # starting from the 1x1 identity so the first factor is the full operator.
        operator = np.ones((1, 1), dtype=np.complex128)
        for qubit in range(self._num_qubits):
            factor = u if qubit == target else identity
            operator = np.kron(operator, factor)

        self._vector = operator @ self._vector
        return self

    def __repr__(self) -> str:
        return f"StateVector(num_qubits={self._num_qubits}, amplitudes={self._vector!r})"
