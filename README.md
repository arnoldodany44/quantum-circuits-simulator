# quantum-circuits-simulator

A **from-scratch quantum circuit simulator** written in pure Python + NumPy — no
Qiskit, Cirq, or PennyLane. The goal is to make the underlying linear algebra
explicit: states are complex vectors, gates are matrices, and applying a gate is
a tensor-product embedding in the full `2**n`-dimensional space.

> Status: work in progress. Currently implemented: the `StateVector`
> representation. Gates, circuits, and measurement are being added incrementally,
> each with its own tests.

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

## Project layout

```
src/qsim/
  state.py         # StateVector: init, amplitudes, normalization
  gates.py         # gate matrices + parametrized gates            (coming)
  circuit.py       # Circuit: add/apply gates, run                 (coming)
  measurement.py   # Born-rule probabilities + shot sampling        (coming)
tests/             # pytest suite, one file per component
examples/          # Bell and GHZ demonstrations                   (coming)
notebooks/         # interactive demo                               (coming)
```

## License

MIT.
