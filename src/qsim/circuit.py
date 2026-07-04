"""Quantum circuit construction and execution for ``qsim``.

A :class:`Circuit` is an ordered list of gate operations on a fixed number of
qubits. It carries no quantum math itself: running the circuit simply creates a
:class:`~qsim.state.StateVector` (by default the all-zeros state ``|0...0>``) and
applies each stored gate in order using the embeddings defined on the state
(``apply_1q`` / ``apply_2q``).

Gates are stored as ``(kind, matrix, qubits)`` records, so both the named
convenience methods (``h``, ``cnot``, ...) and arbitrary user-supplied matrices
go through the same execution path.
"""

from __future__ import annotations

import numpy as np

from qsim import gates
from qsim.state import StateVector


class Circuit:
    """An ordered sequence of gate operations on ``num_qubits`` qubits."""

    def __init__(self, num_qubits: int) -> None:
        """Create an empty circuit.

        Args:
            num_qubits: Number of qubits. Must be a positive integer.

        Raises:
            TypeError: If ``num_qubits`` is not an integer.
            ValueError: If ``num_qubits`` is less than 1.
        """
        if isinstance(num_qubits, bool) or not isinstance(num_qubits, (int, np.integer)):
            raise TypeError(f"num_qubits must be an int, got {type(num_qubits).__name__}")
        if num_qubits < 1:
            raise ValueError(f"num_qubits must be >= 1, got {num_qubits}")

        self._num_qubits = int(num_qubits)
        # Each op is a tuple: ("1q", matrix, (target,)) or ("2q", matrix, (a, b)).
        self._ops: list[tuple] = []

    # --- generic gate insertion ----------------------------------------------

    def add_1q(self, gate, target: int) -> "Circuit":
        """Append a single-qubit gate acting on ``target``."""
        self._check_qubit(target)
        self._ops.append(("1q", np.asarray(gate, dtype=np.complex128), (target,)))
        return self

    def add_2q(self, gate, qubit_a: int, qubit_b: int) -> "Circuit":
        """Append a two-qubit gate acting on ``(qubit_a, qubit_b)``."""
        self._check_qubit(qubit_a)
        self._check_qubit(qubit_b)
        if qubit_a == qubit_b:
            raise ValueError("qubit_a and qubit_b must be distinct")
        self._ops.append(("2q", np.asarray(gate, dtype=np.complex128), (qubit_a, qubit_b)))
        return self

    # --- named convenience methods -------------------------------------------

    def i(self, target: int) -> "Circuit":
        return self.add_1q(gates.I, target)

    def x(self, target: int) -> "Circuit":
        return self.add_1q(gates.X, target)

    def y(self, target: int) -> "Circuit":
        return self.add_1q(gates.Y, target)

    def z(self, target: int) -> "Circuit":
        return self.add_1q(gates.Z, target)

    def h(self, target: int) -> "Circuit":
        return self.add_1q(gates.H, target)

    def s(self, target: int) -> "Circuit":
        return self.add_1q(gates.S, target)

    def t(self, target: int) -> "Circuit":
        return self.add_1q(gates.T, target)

    def rx(self, theta: float, target: int) -> "Circuit":
        return self.add_1q(gates.rx(theta), target)

    def ry(self, theta: float, target: int) -> "Circuit":
        return self.add_1q(gates.ry(theta), target)

    def rz(self, theta: float, target: int) -> "Circuit":
        return self.add_1q(gates.rz(theta), target)

    def cnot(self, control: int, target: int) -> "Circuit":
        return self.add_2q(gates.CNOT, control, target)

    def cz(self, qubit_a: int, qubit_b: int) -> "Circuit":
        return self.add_2q(gates.CZ, qubit_a, qubit_b)

    def swap(self, qubit_a: int, qubit_b: int) -> "Circuit":
        return self.add_2q(gates.SWAP, qubit_a, qubit_b)

    def controlled(self, gate, controls, target: int) -> "Circuit":
        """Append a single-qubit ``gate`` controlled on ``controls``."""
        control_list = list(controls)
        if len(control_list) == 0:
            raise ValueError("at least one control qubit is required")
        for q in (*control_list, target):
            self._check_qubit(q)
        if len(set((*control_list, target))) != len(control_list) + 1:
            raise ValueError("controls and target must all be distinct")
        self._ops.append(
            ("ctrl", np.asarray(gate, dtype=np.complex128), (tuple(control_list), target))
        )
        return self

    def mcx(self, controls, target: int) -> "Circuit":
        """Multi-controlled X: apply X to target when all controls are 1."""
        return self.controlled(gates.X, controls, target)

    def ccx(self, control_1: int, control_2: int, target: int) -> "Circuit":
        """Toffoli gate (doubly-controlled X)."""
        return self.controlled(gates.X, [control_1, control_2], target)

    # Alias for the Toffoli gate.
    toffoli = ccx

    def controlled_2q(self, gate, controls, qubit_a: int, qubit_b: int) -> "Circuit":
        """Append a two-qubit ``gate`` on ``(qubit_a, qubit_b)`` controlled on ``controls``."""
        control_list = list(controls)
        if len(control_list) == 0:
            raise ValueError("at least one control qubit is required")
        for q in (*control_list, qubit_a, qubit_b):
            self._check_qubit(q)
        indices = (*control_list, qubit_a, qubit_b)
        if len(set(indices)) != len(indices):
            raise ValueError("controls and targets must all be distinct")
        self._ops.append(
            ("ctrl2", np.asarray(gate, dtype=np.complex128),
             (tuple(control_list), qubit_a, qubit_b))
        )
        return self

    def cswap(self, control: int, qubit_a: int, qubit_b: int) -> "Circuit":
        """Controlled-SWAP (Fredkin): swap the two targets when the control is 1."""
        return self.controlled_2q(gates.SWAP, [control], qubit_a, qubit_b)

    # Alias for the Fredkin gate.
    fredkin = cswap

    # --- execution -----------------------------------------------------------

    def run(
        self, initial_state: StateVector | None = None, fast: bool = False
    ) -> StateVector:
        """Execute the circuit and return the final :class:`StateVector`.

        Args:
            initial_state: State to start from. If ``None`` (default), start from
                the all-zeros state ``|0...0>``. If given, it must have the same
                number of qubits as the circuit and is not mutated (a copy is
                evolved).
            fast: If True, apply single- and two-qubit gates with the O(2**n)
                tensor-contraction routines (``apply_1q_fast`` / ``apply_2q_fast``)
                instead of the Kronecker embeddings. Controlled gates still use
                the Kronecker path. The result is identical either way.

        Returns:
            The final state after applying every gate in insertion order.

        Raises:
            ValueError: If ``initial_state`` has a mismatched qubit count.
        """
        if initial_state is None:
            state = StateVector(self._num_qubits)
        else:
            if initial_state.num_qubits != self._num_qubits:
                raise ValueError(
                    f"initial_state has {initial_state.num_qubits} qubits, "
                    f"circuit has {self._num_qubits}"
                )
            state = StateVector.from_amplitudes(initial_state.amplitudes)

        apply_1q = state.apply_1q_fast if fast else state.apply_1q
        apply_2q = state.apply_2q_fast if fast else state.apply_2q
        for kind, matrix, qubits in self._ops:
            if kind == "1q":
                apply_1q(matrix, qubits[0])
            elif kind == "2q":
                apply_2q(matrix, qubits[0], qubits[1])
            elif kind == "ctrl":  # qubits = (controls_tuple, target)
                state.apply_controlled(matrix, qubits[0], qubits[1])
            else:  # "ctrl2": qubits = (controls_tuple, target_a, target_b)
                state.apply_controlled_2q(matrix, qubits[0], qubits[1], qubits[2])
        return state

    # --- introspection -------------------------------------------------------

    @property
    def num_qubits(self) -> int:
        return self._num_qubits

    @property
    def ops(self) -> list[tuple]:
        """The list of stored operations (read-only view of the schedule)."""
        return list(self._ops)

    def __len__(self) -> int:
        return len(self._ops)

    def __repr__(self) -> str:
        return f"Circuit(num_qubits={self._num_qubits}, gates={len(self._ops)})"

    # --- internals -----------------------------------------------------------

    def _check_qubit(self, q: int) -> None:
        if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
            raise TypeError(f"qubit index must be an int, got {type(q).__name__}")
        if not 0 <= q < self._num_qubits:
            raise ValueError(f"qubit {q} out of range for {self._num_qubits} qubits")
