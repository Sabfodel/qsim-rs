//! Integration tests that check *physics*, not just code paths:
//! known identities, entanglement structure, and interference.

use approx::assert_relative_eq;
use qsim_rs::Circuit;
use qsim_rs::measure::sample_counts;
use rand::SeedableRng;
use rand::rngs::StdRng;

#[test]
fn bell_state_probabilities() {
    let state = Circuit::new(2).h(0).cnot(0, 1).run();
    assert_relative_eq!(state.probability(0b00), 0.5, epsilon = 1e-12);
    assert_relative_eq!(state.probability(0b11), 0.5, epsilon = 1e-12);
    assert_relative_eq!(state.probability(0b01), 0.0, epsilon = 1e-12);
    assert_relative_eq!(state.probability(0b10), 0.0, epsilon = 1e-12);
}

#[test]
fn ghz_state_three_qubits() {
    // GHZ = (|000⟩ + |111⟩)/√2 — entanglement scales past two qubits.
    let state = Circuit::new(3).h(0).cnot(0, 1).cnot(1, 2).run();
    assert_relative_eq!(state.probability(0b000), 0.5, epsilon = 1e-12);
    assert_relative_eq!(state.probability(0b111), 0.5, epsilon = 1e-12);
    assert_relative_eq!(state.total_probability(), 1.0, epsilon = 1e-12);
}

#[test]
fn double_hadamard_is_identity() {
    // H² = I: constructive interference restores |0⟩ exactly.
    // This fails on any classical-probability model — it is the
    // signature of amplitudes over probabilities.
    let state = Circuit::new(1).h(0).h(0).run();
    assert_relative_eq!(state.probability(0), 1.0, epsilon = 1e-12);
}

#[test]
fn x_then_double_hadamard_shows_phase() {
    // H X H = Z, so on |0⟩: H X H |0⟩ = |0⟩ (up to phase).
    let state = Circuit::new(1).h(0).x(0).h(0).run();
    assert_relative_eq!(state.probability(0), 1.0, epsilon = 1e-12);
}

#[test]
fn cz_is_symmetric() {
    // CZ(a,b) = CZ(b,a) — control/target distinction is conventional.
    let s1 = Circuit::new(2).h(0).h(1).cz(0, 1).run();
    let s2 = Circuit::new(2).h(0).h(1).cz(1, 0).run();
    for i in 0..4 {
        let d = (s1.amplitudes()[i] - s2.amplitudes()[i]).norm();
        assert!(d < 1e-12, "CZ symmetry broken at index {i}");
    }
}

#[test]
fn uniform_superposition_statistics() {
    // 3 H gates → uniform over 8 outcomes; check the histogram is flat
    // within statistical noise (4σ tolerance on a binomial).
    let state = Circuit::new(3).h(0).h(1).h(2).run();
    let mut rng = StdRng::seed_from_u64(2026);
    let shots = 80_000;
    let counts = sample_counts(&state, shots, &mut rng);

    let expected = shots as f64 / 8.0;
    let sigma = (shots as f64 * (1.0 / 8.0) * (7.0 / 8.0)).sqrt();
    for (bits, n) in &counts {
        let dev = (*n as f64 - expected).abs();
        assert!(
            dev < 4.0 * sigma,
            "outcome {bits}: {n} deviates > 4σ from {expected}"
        );
    }
}
