# qsim-rs

A quantum circuit simulator built from first principles in Rust.

No quantum SDK, no linear algebra crate doing the physics. State evolution is implemented directly on the amplitude vector through bit-index manipulation — the code *is* the math.

```
Circuit (Vec<Gate>) ──▶ StateVector (Vec<Complex64>, 2^n) ──▶ Counts
      build                     evolve                       measure
```

## Why

I use Qiskit for quantum computing coursework, but I wanted to know what a simulator actually does when you call `run()`. Building one from scratch answers that: how a 2×2 unitary acts on a 2^n-dimensional state without ever constructing a 2^n × 2^n matrix, why qubit ordering conventions matter, and where the Born rule enters the code.

## Quick start

```rust
use qsim_rs::Circuit;
use qsim_rs::measure::sample_counts;

// Bell state: H on q0, then CNOT(q0 → q1)
let state = Circuit::new(2).h(0).cnot(0, 1).run();

let mut rng = rand::thread_rng();
let counts = sample_counts(&state, 1024, &mut rng);
// ≈ {"00": 512, "11": 512} — never "01" or "10"
```

Run the demo:

```
cargo run --example bell_state
```

```
Final state amplitudes:
  |00⟩  amp = 0.7071+0.0000i  P = 0.5000
  |11⟩  amp = 0.7071+0.0000i  P = 0.5000

Measurement histogram (1024 shots):
  00    500  ███████████████████
  11    524  ████████████████████
```

## How it works

**State** — an n-qubit pure state is a `Vec<Complex64>` of length 2^n. Index `i` in binary labels the basis state |i⟩; qubit 0 is the least significant bit (little-endian, matching Qiskit).

**Single-qubit gates: the stride trick** — a gate on qubit `t` only couples amplitude pairs whose indices differ in bit `t`. With `stride = 1 << t`, those pairs are `(i, i | stride)` for every `i` with bit `t` clear:

```
[a']   [u00 u01] [a]
[b'] = [u10 u11] [b]
```

One pass over the vector, O(2^n), no big matrix ever built.

**Controlled gates** — same 2×2 block, applied only where the control bit is set. CNOT is a controlled-X; no separate 4×4 matrix needed.

**Measurement** — inverse transform sampling over |amplitude|² (Born rule) for full-register shots, or projective single-qubit measurement with proper state collapse and renormalization.

## Testing philosophy

Tests check *physics*, not just code paths:

- **Unitarity**: U†U = I verified numerically for every gate matrix
- **Interference**: H² = I — constructive interference restores |0⟩ exactly, which no classical-probability model reproduces
- **Identities**: HZH = X, CZ control/target symmetry
- **Entanglement**: Bell and GHZ state structure; measuring one half of a Bell pair forces the other
- **Statistics**: 80k-shot uniform-superposition histogram flat within 4σ

```
cargo test
```

## Gate set

| Gate | Method | Notes |
|------|--------|-------|
| H | `.h(q)` | Superposition |
| X, Y, Z | `.x(q)` `.y(q)` `.z(q)` | Paulis |
| S, T | `.s(q)` `.t(q)` | Phase gates; {H, T, CNOT} is universal |
| Rx, Ry, Rz | `.rx(q, θ)` … | Arbitrary rotations |
| CNOT | `.cnot(c, t)` | The entangler |
| CZ | `.cz(c, t)` | Symmetric controlled phase |

## Roadmap

- [ ] v0.2 — Grover's algorithm example (oracle + diffuser)
- [ ] v0.3 — BB84 QKD protocol simulation
- [ ] v0.4 — Noise channels (depolarizing, amplitude damping) via density-matrix or trajectory methods
- [ ] v0.5 — Benchmark against Qiskit Aer statevector output

## License

MIT
