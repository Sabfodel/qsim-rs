//! Measurement: turning amplitudes into outcomes.
//!
//! Two modes, mirroring how real quantum experiments work:
//!
//! - [`measure_all`] — one *shot*: sample a full bitstring from |ψ⟩
//!   according to the Born rule P(i) = |⟨i|ψ⟩|². Non-destructive here
//!   (the state is only read), which a real device can't do — a
//!   simulator's privilege.
//! - [`measure_qubit`] — projective measurement of a single qubit,
//!   *with* collapse: the state is updated to the post-measurement
//!   state, exactly like on hardware.
//! - [`sample_counts`] — repeat `measure_all` for many shots and
//!   histogram the results, like `qiskit`'s `get_counts()`.

use crate::state::StateVector;
use rand::Rng;
use std::collections::HashMap;

/// Sample one complete measurement outcome (a basis-state index) from
/// the state, without modifying it.
///
/// Implementation: inverse transform sampling. Draw u ∈ [0, 1), then
/// walk the cumulative probability distribution until it exceeds u.
pub fn measure_all<R: Rng>(state: &StateVector, rng: &mut R) -> usize {
    let u: f64 = rng.gen();
    let mut cumulative = 0.0;
    for (i, amp) in state.amplitudes().iter().enumerate() {
        cumulative += amp.norm_sqr();
        if u < cumulative {
            return i;
        }
    }
    // Float round-off can leave cumulative slightly below 1.0;
    // the last basis state absorbs the remainder.
    state.dim() - 1
}

/// Projectively measure a single qubit. Returns the outcome (0 or 1)
/// and collapses the state accordingly.
pub fn measure_qubit<R: Rng>(
    state: &mut StateVector,
    target: usize,
    rng: &mut R,
) -> u8 {
    let p1 = state.prob_one(target);
    let outcome: u8 = if rng.gen::<f64>() < p1 { 1 } else { 0 };
    state.collapse(target, outcome);
    outcome
}

/// Run `shots` measurements of the full register and return a histogram
/// keyed by bitstring (qubit n−1 leftmost, qubit 0 rightmost — matching
/// Qiskit's display convention).
pub fn sample_counts<R: Rng>(
    state: &StateVector,
    shots: usize,
    rng: &mut R,
) -> HashMap<String, usize> {
    let n = state.n_qubits();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for _ in 0..shots {
        let outcome = measure_all(state, rng);
        let bits: String = (0..n)
            .rev()
            .map(|q| if outcome & (1 << q) != 0 { '1' } else { '0' })
            .collect();
        *counts.entry(bits).or_insert(0) += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Circuit;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn deterministic_state_always_measures_same() {
        let state = Circuit::new(2).x(0).run(); // |01⟩ (q1=0, q0=1)
        let mut rng = StdRng::seed_from_u64(42);
        for _ in 0..100 {
            assert_eq!(measure_all(&state, &mut rng), 0b01);
        }
    }

    #[test]
    fn collapse_after_single_qubit_measurement() {
        // Bell state: measuring q0 must force q1 to the same value.
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..50 {
            let mut state = Circuit::new(2).h(0).cnot(0, 1).run();
            let m0 = measure_qubit(&mut state, 0, &mut rng);
            let m1 = measure_qubit(&mut state, 1, &mut rng);
            assert_eq!(m0, m1, "Bell state outcomes must be correlated");
        }
    }

    #[test]
    fn counts_sum_to_shots() {
        let state = Circuit::new(3).h(0).h(1).h(2).run();
        let mut rng = StdRng::seed_from_u64(1);
        let counts = sample_counts(&state, 1000, &mut rng);
        assert_eq!(counts.values().sum::<usize>(), 1000);
    }
}
