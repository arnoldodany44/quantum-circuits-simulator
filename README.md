# quantum-circuits-simulator

A **from-scratch quantum circuit simulator** written in pure Python + NumPy — no
Qiskit, Cirq, or PennyLane. The goal is to make the underlying linear algebra
explicit: states are complex vectors, gates are matrices, and applying a gate is
a tensor-product embedding in the full `2**n`-dimensional space.

> Status: v1 core complete. States, single- and two-qubit gates, circuits, and
> measurement are implemented and tested (Bell and GHZ verified against their
> analytic statevectors).

## Why

This is a learning-oriented project: the point is to *understand and demonstrate*
the mathematics of quantum simulation, not to call a library. Every quantum
component carries the relevant math in its docstring and is verified against
analytically known states (Bell, GHZ, ...).

## Theory in brief

An `n`-qubit pure state is a **statevector** — a complex vector of `2**n`
amplitudes:

```
|psi> = sum_i c_i |i>,   c_i in C,   sum_i |c_i|^2 = 1
```

**Qubit ordering (big-endian).** A basis index `i` written in binary as
`b_0 b_1 ... b_{n-1}` denotes `|b_0 b_1 ... b_{n-1}>`, where `b_0` is the most
significant bit and corresponds to qubit 0.

**Applying a single-qubit gate `U` to a target qubit `t`.** We embed `U` into the
full space with identities on the other qubits:

```
M = I_(2^t)  (x)  U  (x)  I_(2^(n-t-1))
```

and evolve the state as `|psi'> = M |psi>`. The position of `U` inside the
Kronecker product determines which qubit it acts on.

**Controlled gates.** A gate applied only when a set of control qubits are all
`|1>` is built from the same idea:

```
M = I + ( (x) |1><1| over controls ) (x) (G - I) on targets
```

Starting from the identity and adding the correction `(G - I)` on the targets,
restricted to the all-controls-`|1>` subspace, gives `G` there and identity
elsewhere. This covers CNOT, CZ, Toffoli/MCX (`G = X`) and CSWAP (`G = SWAP`).

## Install

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Or install the package itself (editable):

```bash
pip install -e ".[dev]"
```

## Run the tests

Tests import the package from `src/` via the `pythonpath` setting in
`pyproject.toml`, so no install is strictly required:

```bash
pytest
```

## Usage

```python
from qsim import Circuit, probabilities, sample

# Build a Bell state: H on qubit 0, then CNOT(0, 1).
state = Circuit(2).h(0).cnot(0, 1).run()

print(state.amplitudes)        # [0.707+0j, 0, 0, 0.707+0j]
print(probabilities(state))    # [0.5, 0, 0, 0.5]
print(sample(state, shots=1000, seed=0))   # {'00': 473, '11': 527}
```

`probabilities` and `sample` are non-destructive reads. To perform a projective
measurement that **collapses** the state, use the `StateVector` methods:

```python
bell = Circuit(2).h(0).cnot(0, 1).run()
b = bell.measure(0)            # measure qubit 0 -> 0 or 1, state collapses
# For the Bell state, qubit 1 is now forced to the same value b.
print(bell.measure_all())      # e.g. "00" or "11"
```

Available gates:

- Single-qubit: `x, y, z, h, s, t, i` and rotations `rx, ry, rz`.
- Two-qubit: `cnot, cz, swap`.
- Controlled (any number of controls): `controlled(U, controls, target)`,
  `mcx(controls, target)`, `ccx`/`toffoli(c1, c2, target)`, and the controlled
  two-qubit `controlled_2q(G, controls, a, b)` and `cswap`/`fredkin(control, a, b)`.

Use `add_1q` / `add_2q` for arbitrary custom matrices.

```python
# Toffoli (doubly-controlled X) and a Fredkin (controlled-SWAP):
state = Circuit(3).x(0).x(1).ccx(0, 1, 2).run()      # |110> -> |111>
state = Circuit(3).cswap(0, 1, 2).run(...)           # swap qubits 1,2 iff qubit 0 is |1>
```

Runnable demonstrations:

```bash
python examples/bell_state.py
python examples/ghz_state.py
```

## Fast gate application

By default gates are applied by building the full `2**n x 2**n` Kronecker
operator — clear, but `O(4**n)`. `StateVector.apply_1q_fast` / `apply_2q_fast`
(and `Circuit.run(fast=True)`) instead reshape the statevector into an `n`-axis
tensor and contract the gate against the target axes with `np.tensordot`, which
is `O(2**n)` and gives an identical result:

```
apply one H gate:      kron           tensordot
  n = 8                1.4 ms          0.04 ms      (~37x)
  n = 10              14.4 ms          0.04 ms     (~370x)
  n = 12             227.3 ms          0.06 ms    (~4000x)
```

## Visualization

The optional `qsim.viz` module (requires `matplotlib`) renders single-qubit
states on the Bloch sphere, Born probabilities, and measurement histograms:

```python
from qsim import Circuit, sample
from qsim.viz import plot_bloch, plot_probabilities, plot_histogram

plot_bloch(state)                                  # 1-qubit state -> Bloch sphere
plot_probabilities(Circuit(3).h(0).cnot(0, 1).cnot(1, 2).run())
plot_histogram(sample(bell, shots=1000, seed=0))
```

`bloch_vector(state)` returns the `(x, y, z)` coordinates on its own (no
matplotlib needed). A ready-made demo that saves all three figures:

```bash
pip install matplotlib
python examples/visualize.py     # writes PNGs to examples/output/ and shows them
```

## Project layout

```
src/qsim/
  state.py         # StateVector: init, amplitudes, normalization, gate embedding
  gates.py         # gate matrices (I,X,Y,Z,H,S,T, CNOT,CZ,SWAP) + rx/ry/rz
  circuit.py       # Circuit: add/apply gates, run
  measurement.py   # Born-rule probabilities + shot sampling
  viz.py           # optional Bloch sphere / probability / histogram plots
tests/             # pytest suite, one file per component
examples/          # Bell, GHZ, and visualization demonstrations
notebooks/         # interactive demo
```

## License

MIT.
