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

    def apply_2q(self, gate, qubit_a: int, qubit_b: int) -> "StateVector":
        """Apply a two-qubit gate ``G`` to ``(qubit_a, qubit_b)``; return ``self``.

        ``qubit_a`` is treated as the most significant bit of the pair, so a 4x4
        gate ``G`` is indexed in the basis order ``|00>, |01>, |10>, |11>`` where
        the high bit is ``qubit_a`` and the low bit is ``qubit_b``. For a
        controlled gate, pass the control as ``qubit_a`` and the target as
        ``qubit_b`` (e.g. ``apply_2q(gates.CNOT, control, target)``).

        The gate is embedded into the full ``2**n`` space using the general
        elementary-matrix expansion. Writing ``G = sum_{r,c} G[r,c] |r><c|`` and
        splitting each 2-bit index into its bits for the two qubits,

        .. math::

            M = sum_{r,c} G[r,c] \\; E[r_a, c_a]_{qubit\\ a}
                                  (x) E[r_b, c_b]_{qubit\\ b}
                                  (x) I_{rest},

        where ``E[i,j] = |i><j|`` is the 2x2 elementary matrix (1 at position
        ``(i, j)``, 0 elsewhere). Each term is a Kronecker product placing the
        two elementary matrices at positions ``qubit_a`` and ``qubit_b`` and the
        identity everywhere else, so the construction works for any two distinct
        qubits, adjacent or not, in either order.

        Args:
            gate: A 4x4 array-like (typically unitary) acting on two qubits.
            qubit_a: Index of the high-bit qubit of the pair (e.g. the control).
            qubit_b: Index of the low-bit qubit of the pair (e.g. the target).

        Returns:
            ``self``, to allow chaining.

        Raises:
            TypeError: If a qubit index is not an integer.
            ValueError: If ``gate`` is not 4x4, indices are out of range, or the
                two indices are equal.
        """
        g = np.asarray(gate, dtype=np.complex128)
        if g.shape != (4, 4):
            raise ValueError(f"gate must be a 4x4 matrix, got shape {g.shape}")
        for name, q in (("qubit_a", qubit_a), ("qubit_b", qubit_b)):
            if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
                raise TypeError(f"{name} must be an int, got {type(q).__name__}")
            if not 0 <= q < self._num_qubits:
                raise ValueError(
                    f"{name}={q} out of range for {self._num_qubits} qubits"
                )
        if qubit_a == qubit_b:
            raise ValueError("qubit_a and qubit_b must be distinct")

        identity = np.eye(2, dtype=np.complex128)
        dim = self._vector.shape[0]
        operator = np.zeros((dim, dim), dtype=np.complex128)

        # Sum over the 16 entries of the 4x4 gate. Row r is the output pair of
        # bits (r_a, r_b); column c is the input pair (c_a, c_b).
        for r in range(4):
            r_a, r_b = r >> 1, r & 1
            for c in range(4):
                coeff = g[r, c]
                if coeff == 0:
                    continue
                c_a, c_b = c >> 1, c & 1
                term = np.ones((1, 1), dtype=np.complex128)
                for qubit in range(self._num_qubits):
                    if qubit == qubit_a:
                        factor = np.zeros((2, 2), dtype=np.complex128)
                        factor[r_a, c_a] = 1.0
                    elif qubit == qubit_b:
                        factor = np.zeros((2, 2), dtype=np.complex128)
                        factor[r_b, c_b] = 1.0
                    else:
                        factor = identity
                    term = np.kron(term, factor)
                operator += coeff * term

        self._vector = operator @ self._vector
        return self

    def apply_controlled(self, gate, controls, target: int) -> "StateVector":
        """Apply a single-qubit gate ``U`` to ``target``, controlled on ``controls``.

        ``U`` is applied to the target qubit only when *every* control qubit is
        in state ``|1>``; otherwise the state is left unchanged. This generalizes
        CNOT (``U = X``, one control), CZ (``U = Z``), and Toffoli (``U = X``, two
        controls) to any single-qubit ``U`` and any number of controls.

        The operator is

        .. math::

            M = I_{2^n} + \\Bigl(\\bigotimes_{c in controls} |1><1|_c\\Bigr)
                          (x) (U - I)_{target} (x) I_{rest}.

        Starting from the identity and adding the correction ``(U - I)`` on the
        target, restricted by the ``|1><1|`` projectors to the subspace where all
        controls are ``|1>``, yields ``U`` on the target exactly there and the
        identity everywhere else. In code we never form ``M`` explicitly: with
        ``D`` the second term, the update is ``|psi'> = |psi> + D |psi>``.

        Args:
            gate: A 2x2 array-like (typically unitary) applied to the target.
            controls: Iterable of distinct control qubit indices (at least one).
            target: Index of the target qubit; must not be a control.

        Returns:
            ``self``, to allow chaining.

        Raises:
            TypeError: If ``target`` or a control index is not an integer.
            ValueError: If ``gate`` is not 2x2, there are no controls, indices are
                out of range or not distinct, or ``target`` is among ``controls``.
        """
        u = np.asarray(gate, dtype=np.complex128)
        if u.shape != (2, 2):
            raise ValueError(f"gate must be a 2x2 matrix, got shape {u.shape}")

        control_list = list(controls)
        if len(control_list) == 0:
            raise ValueError("at least one control qubit is required")

        indices = control_list + [target]
        for q in indices:
            if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
                raise TypeError(f"qubit index must be an int, got {type(q).__name__}")
            if not 0 <= q < self._num_qubits:
                raise ValueError(f"qubit {q} out of range for {self._num_qubits} qubits")
        if len(set(indices)) != len(indices):
            raise ValueError("controls and target must all be distinct")

        identity = np.eye(2, dtype=np.complex128)
        proj_one = np.array([[0, 0], [0, 1]], dtype=np.complex128)  # |1><1|
        correction = u - identity  # (U - I) on the target
        control_set = set(control_list)

        # Build D = (x) |1><1| (controls) (x) (U - I) (target) (x) I (rest).
        d_operator = np.ones((1, 1), dtype=np.complex128)
        for qubit in range(self._num_qubits):
            if qubit in control_set:
                factor = proj_one
            elif qubit == target:
                factor = correction
            else:
                factor = identity
            d_operator = np.kron(d_operator, factor)

        self._vector = self._vector + d_operator @ self._vector
        return self

    def apply_controlled_2q(
        self, gate, controls, qubit_a: int, qubit_b: int
    ) -> "StateVector":
        """Apply a two-qubit gate ``G`` to ``(qubit_a, qubit_b)`` controlled on ``controls``.

        This generalizes :meth:`apply_controlled` to a two-qubit target gate. ``G``
        (a 4x4 matrix) is applied to the target pair only when every control qubit
        is in state ``|1>``. The controlled Fredkin gate (CSWAP) is the case
        ``G = SWAP`` with a single control.

        The operator is the same ``M = I + P (x) (G - I)`` structure as the
        single-target case,

        .. math::

            M = I_{2^n} + \\Bigl(\\bigotimes_{c in controls} |1><1|_c\\Bigr)
                          (x) (G - I_4)_{targets} (x) I_{rest},

        where the correction ``(G - I_4)`` on the two targets is embedded with the
        elementary-matrix expansion used by :meth:`apply_2q`: writing
        ``G - I_4 = sum_{r,c} (G - I_4)[r,c] |r><c|`` and splitting each 2-bit index
        into the bits for ``qubit_a`` (high) and ``qubit_b`` (low). As before the
        update is ``|psi'> = |psi> + D |psi>`` with ``D`` the second term.

        Args:
            gate: A 4x4 array-like (typically unitary) applied to the target pair.
            controls: Iterable of distinct control qubit indices (at least one).
            qubit_a: High-bit target qubit index.
            qubit_b: Low-bit target qubit index.

        Returns:
            ``self``, to allow chaining.

        Raises:
            TypeError: If any qubit index is not an integer.
            ValueError: If ``gate`` is not 4x4, there are no controls, indices are
                out of range, or the controls and targets are not all distinct.
        """
        g = np.asarray(gate, dtype=np.complex128)
        if g.shape != (4, 4):
            raise ValueError(f"gate must be a 4x4 matrix, got shape {g.shape}")

        control_list = list(controls)
        if len(control_list) == 0:
            raise ValueError("at least one control qubit is required")

        indices = control_list + [qubit_a, qubit_b]
        for q in indices:
            if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
                raise TypeError(f"qubit index must be an int, got {type(q).__name__}")
            if not 0 <= q < self._num_qubits:
                raise ValueError(f"qubit {q} out of range for {self._num_qubits} qubits")
        if len(set(indices)) != len(indices):
            raise ValueError("controls and targets must all be distinct")

        identity = np.eye(2, dtype=np.complex128)
        proj_one = np.array([[0, 0], [0, 1]], dtype=np.complex128)  # |1><1|
        correction = g - np.eye(4, dtype=np.complex128)  # (G - I_4) on the targets
        control_set = set(control_list)
        dim = self._vector.shape[0]

        d_operator = np.zeros((dim, dim), dtype=np.complex128)
        for r in range(4):
            r_a, r_b = r >> 1, r & 1
            for c in range(4):
                coeff = correction[r, c]
                if coeff == 0:
                    continue
                c_a, c_b = c >> 1, c & 1
                term = np.ones((1, 1), dtype=np.complex128)
                for qubit in range(self._num_qubits):
                    if qubit in control_set:
                        factor = proj_one
                    elif qubit == qubit_a:
                        factor = np.zeros((2, 2), dtype=np.complex128)
                        factor[r_a, c_a] = 1.0
                    elif qubit == qubit_b:
                        factor = np.zeros((2, 2), dtype=np.complex128)
                        factor[r_b, c_b] = 1.0
                    else:
                        factor = identity
                    term = np.kron(term, factor)
                d_operator += coeff * term

        self._vector = self._vector + d_operator @ self._vector
        return self

    def apply_1q_fast(self, gate, target: int) -> "StateVector":
        """Apply a single-qubit gate to ``target`` via tensor contraction (O(2**n)).

        Mathematically identical to :meth:`apply_1q`, but instead of building the
        ``2**n x 2**n`` Kronecker operator it reshapes the statevector into an
        ``n``-axis tensor (axis ``k`` = qubit ``k``, big-endian) and contracts the
        2x2 gate against the target axis:

        .. math::

            T'[\\ldots, b_t', \\ldots] = sum_{b_t} U[b_t', b_t]\\; T[\\ldots, b_t, \\ldots].

        This costs ``O(2**n)`` per gate rather than ``O(4**n)``.

        Args:
            gate: A 2x2 array-like acting on one qubit.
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

        tensor = self._vector.reshape([2] * self._num_qubits)
        # Contract U's input index with the target axis; the new axis lands at 0.
        tensor = np.tensordot(u, tensor, axes=([1], [target]))
        tensor = np.moveaxis(tensor, 0, target)
        self._vector = tensor.reshape(self._vector.shape[0])
        return self

    def apply_2q_fast(self, gate, qubit_a: int, qubit_b: int) -> "StateVector":
        """Apply a two-qubit gate to ``(qubit_a, qubit_b)`` via contraction (O(2**n)).

        Mathematically identical to :meth:`apply_2q`. The 4x4 gate is reshaped to
        a ``(2, 2, 2, 2)`` tensor with axes ``[out_a, out_b, in_a, in_b]`` and its
        input axes are contracted against the two target qubit axes; the two
        output axes are then moved back to positions ``qubit_a`` and ``qubit_b``.
        ``qubit_a`` is the most significant bit of the pair.

        Args:
            gate: A 4x4 array-like acting on two qubits.
            qubit_a: High-bit target qubit index.
            qubit_b: Low-bit target qubit index.

        Returns:
            ``self``, to allow chaining.

        Raises:
            TypeError: If a qubit index is not an integer.
            ValueError: If ``gate`` is not 4x4, indices are out of range, or equal.
        """
        g = np.asarray(gate, dtype=np.complex128)
        if g.shape != (4, 4):
            raise ValueError(f"gate must be a 4x4 matrix, got shape {g.shape}")
        for name, q in (("qubit_a", qubit_a), ("qubit_b", qubit_b)):
            if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
                raise TypeError(f"{name} must be an int, got {type(q).__name__}")
            if not 0 <= q < self._num_qubits:
                raise ValueError(
                    f"{name}={q} out of range for {self._num_qubits} qubits"
                )
        if qubit_a == qubit_b:
            raise ValueError("qubit_a and qubit_b must be distinct")

        g4 = g.reshape(2, 2, 2, 2)  # [out_a, out_b, in_a, in_b]
        tensor = self._vector.reshape([2] * self._num_qubits)
        # Contract the gate's input axes with the two target qubit axes.
        tensor = np.tensordot(g4, tensor, axes=([2, 3], [qubit_a, qubit_b]))
        # The two output axes are now at positions 0, 1; put them back.
        tensor = np.moveaxis(tensor, [0, 1], [qubit_a, qubit_b])
        self._vector = tensor.reshape(self._vector.shape[0])
        return self

    def measure(self, qubit: int, seed: int | None = None) -> int:
        """Measure ``qubit`` in the computational basis, collapsing the state.

        This is a projective (von Neumann) measurement. The outcome ``b`` in
        ``{0, 1}`` is sampled with the marginal Born probability

        .. math::

            p_b = sum_{i : bit q of i = b} |c_i|^2 = \\| P_b^{(q)} |psi> \\|^2,

        where ``P_b^{(q)}`` projects qubit ``q`` onto ``|b>``. The state then
        **collapses**: amplitudes inconsistent with the outcome are zeroed and the
        rest is renormalized,

        .. math::

            |psi> \\to P_b^{(q)} |psi> / sqrt(p_b).

        This mutates the state in place (measurement is destructive). For a
        non-destructive read of the distribution use
        :func:`qsim.measurement.probabilities` / :func:`qsim.measurement.sample`.

        Args:
            qubit: Index of the qubit to measure, in ``[0, num_qubits)``.
            seed: Optional RNG seed for reproducibility.

        Returns:
            The measured bit ``b`` (0 or 1).

        Raises:
            TypeError: If ``qubit`` is not an integer.
            ValueError: If ``qubit`` is out of range.
        """
        if isinstance(qubit, bool) or not isinstance(qubit, (int, np.integer)):
            raise TypeError(f"qubit must be an int, got {type(qubit).__name__}")
        if not 0 <= qubit < self._num_qubits:
            raise ValueError(f"qubit {qubit} out of range for {self._num_qubits} qubits")

        # In big-endian ordering, qubit q is bit (n - 1 - q) of the basis index.
        bit_position = self._num_qubits - 1 - qubit
        indices = np.arange(self._vector.shape[0])
        qubit_bits = (indices >> bit_position) & 1

        probs = np.abs(self._vector) ** 2
        p1 = float(probs[qubit_bits == 1].sum())
        p0 = float(probs[qubit_bits == 0].sum())

        rng = np.random.default_rng(seed)
        # Draw b=0 with probability p0, else b=1 (normalizing guards tiny drift).
        outcome = 0 if rng.random() * (p0 + p1) < p0 else 1

        p_outcome = p0 if outcome == 0 else p1
        # Zero the amplitudes inconsistent with the outcome, then renormalize.
        self._vector = np.where(qubit_bits == outcome, self._vector, 0.0)
        self._vector /= np.sqrt(p_outcome)
        return outcome

    def measure_all(self, seed: int | None = None) -> str:
        """Measure every qubit, collapsing to a single basis state.

        Samples a basis index ``i`` with probability ``|c_i|^2`` (Born rule),
        collapses the state to ``|i>`` (amplitude 1 at index ``i``), and returns
        the outcome as a big-endian bitstring of length ``num_qubits`` (leftmost
        character = qubit 0). This mutates the state in place.

        Args:
            seed: Optional RNG seed for reproducibility.

        Returns:
            The measured bitstring, e.g. ``"101"``.
        """
        probs = np.abs(self._vector) ** 2
        total = probs.sum()
        if total == 0.0:
            raise ValueError("cannot measure a zero-norm state")
        probs = probs / total

        rng = np.random.default_rng(seed)
        index = int(rng.choice(self._vector.shape[0], p=probs))

        collapsed = np.zeros_like(self._vector)
        collapsed[index] = 1.0
        self._vector = collapsed
        return format(index, f"0{self._num_qubits}b")

    def __repr__(self) -> str:
        return f"StateVector(num_qubits={self._num_qubits}, amplitudes={self._vector!r})"
