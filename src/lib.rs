//! # qsim-rs
//!
//! A quantum circuit simulator built from first principles in Rust.
//!
//! No linear algebra crate does the physics here: state evolution is
//! implemented directly on the amplitude vector via bit-index
//! manipulation, so the code *is* the math.
//!
//! ```text
//! Circuit (Vec<Gate>) ──▶ StateVector (Vec<Complex64>, 2^n) ──▶ Counts
//!       build                     evolve                        measure
//! ```
//!
//! ## Quick start
//!
//! ```
//! use qsim_rs::circuit::Circuit;
//! use qsim_rs::measure::sample_counts;
//!
//! // Bell state: H on q0, then CNOT(q0 → q1)
//! let state = Circuit::new(2).h(0).cnot(0, 1).run();
//!
//! // Only |00⟩ and |11⟩ have nonzero probability
//! assert!((state.probability(0b00) - 0.5).abs() < 1e-12);
//! assert!((state.probability(0b11) - 0.5).abs() < 1e-12);
//! assert!(state.probability(0b01) < 1e-12);
//!
//! let mut rng = rand::thread_rng();
//! let counts = sample_counts(&state, 1024, &mut rng);
//! println!("{counts:?}"); // ≈ {"00": 512, "11": 512}
//! ```
//!
//! ## Conventions
//! - Qubit 0 is the least significant bit (little-endian, like Qiskit).
//! - Bitstrings in [`measure::sample_counts`] print qubit n−1 first
//!   (Qiskit display order).

pub mod circuit;
pub mod gate;
pub mod measure;
pub mod state;

pub use circuit::Circuit;
pub use gate::Gate;
pub use state::StateVector;
