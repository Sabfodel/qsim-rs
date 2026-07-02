//! State vector representation of an n-qubit quantum register.
//!
//! An n-qubit pure state |ψ⟩ lives in a 2^n dimensional complex Hilbert
//! space. We store it as a flat `Vec<Complex64>` of length 2^n, where
//! index `i` (in binary) labels the computational basis state |i⟩.
//!
//! # Bit ordering convention
//! Qubit 0 is the **least significant bit** (little-endian), matching
//! Qiskit's convention. For a 2-qubit register, index 0b10 = 2 means
//! qubit 1 is |1⟩ and qubit 0 is |0⟩, i.e. the state |10⟩.

use num_complex::Complex64;

/// A pure quantum state of `n_qubits` qubits.
#[derive(Debug, Clone)]
pub struct StateVector {
    n_qubits: usize,
    amplitudes: Vec<Complex64>,
}

impl StateVector {
    /// Create the state |00...0⟩ on `n_qubits` qubits.
    ///
    /// # Panics
    /// Panics if `n_qubits` is 0 or large enough to overflow memory
    /// (each qubit doubles the amplitude count: 2^n × 16 bytes).
    pub fn new(n_qubits: usize) -> Self {
        assert!(n_qubits > 0, "state must contain at least one qubit");
        assert!(
            n_qubits <= 30,
            "n_qubits = {n_qubits} would need > 16 GiB of amplitudes"
        );
        let dim = 1usize << n_qubits;
        let mut amplitudes = vec![Complex64::new(0.0, 0.0); dim];
        amplitudes[0] = Complex64::new(1.0, 0.0);
        Self { n_qubits, amplitudes }
    }

    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// Dimension of the Hilbert space, 2^n.
    pub fn dim(&self) -> usize {
        self.amplitudes.len()
    }

    /// Read-only view of the amplitudes.
    pub fn amplitudes(&self) -> &[Complex64] {
        &self.amplitudes
    }

    /// Probability of measuring basis state |i⟩: |⟨i|ψ⟩|² (Born rule).
    pub fn probability(&self, basis_state: usize) -> f64 {
        self.amplitudes[basis_state].norm_sqr()
    }

    /// Sum of all probabilities. Should stay 1.0 up to float error —
    /// a cheap invariant check after long gate sequences.
    pub fn total_probability(&self) -> f64 {
        self.amplitudes.iter().map(|a| a.norm_sqr()).sum()
    }

    /// Apply a single-qubit gate (2×2 unitary `u`) to `target`.
    ///
    /// # How it works — the stride trick
    /// A gate on qubit `t` couples amplitude pairs whose indices differ
    /// only in bit `t`. With `stride = 1 << t`, those are `(i, i + stride)`
    /// for every `i` whose bit `t` is 0. Each pair transforms as:
    ///
    /// ```text
    /// [a']   [u00 u01] [a]
    /// [b'] = [u10 u11] [b]
    /// ```
    ///
    /// This is O(2^n) with no 2^n × 2^n matrix ever built.
    pub fn apply_single_qubit(&mut self, u: &[[Complex64; 2]; 2], target: usize) {
        assert!(target < self.n_qubits, "target qubit out of range");
        let stride = 1usize << target;
        let dim = self.dim();

        let mut i = 0;
        while i < dim {
            // Skip blocks where bit `target` is 1; we visit each pair once,
            // anchored at the index with bit `target` = 0.
            if i & stride == 0 {
                let j = i | stride;
                let a = self.amplitudes[i];
                let b = self.amplitudes[j];
                self.amplitudes[i] = u[0][0] * a + u[0][1] * b;
                self.amplitudes[j] = u[1][0] * a + u[1][1] * b;
            }
            i += 1;
        }
    }

    /// Apply a controlled single-qubit gate: `u` acts on `target` only
    /// in the subspace where `control` is |1⟩.
    pub fn apply_controlled(
        &mut self,
        u: &[[Complex64; 2]; 2],
        control: usize,
        target: usize,
    ) {
        assert!(control < self.n_qubits, "control qubit out of range");
        assert!(target < self.n_qubits, "target qubit out of range");
        assert_ne!(control, target, "control and target must differ");

        let c_mask = 1usize << control;
        let t_mask = 1usize << target;
        let dim = self.dim();

        for i in 0..dim {
            // Act once per pair: control bit set, target bit 0.
            if (i & c_mask != 0) && (i & t_mask == 0) {
                let j = i | t_mask;
                let a = self.amplitudes[i];
                let b = self.amplitudes[j];
                self.amplitudes[i] = u[0][0] * a + u[0][1] * b;
                self.amplitudes[j] = u[1][0] * a + u[1][1] * b;
            }
        }
    }

    /// Collapse the state after measuring `target` with `outcome` (0 or 1):
    /// zero out inconsistent amplitudes, then renormalize.
    pub(crate) fn collapse(&mut self, target: usize, outcome: u8) {
        let mask = 1usize << target;
        let want_set = outcome == 1;

        let mut norm_sqr = 0.0;
        for (i, amp) in self.amplitudes.iter_mut().enumerate() {
            if ((i & mask) != 0) != want_set {
                *amp = Complex64::new(0.0, 0.0);
            } else {
                norm_sqr += amp.norm_sqr();
            }
        }

        let norm = norm_sqr.sqrt();
        assert!(norm > 1e-12, "collapsed onto a zero-probability outcome");
        for amp in self.amplitudes.iter_mut() {
            *amp /= norm;
        }
    }

    /// Marginal probability that measuring `target` yields |1⟩.
    pub fn prob_one(&self, target: usize) -> f64 {
        let mask = 1usize << target;
        self.amplitudes
            .iter()
            .enumerate()
            .filter(|(i, _)| i & mask != 0)
            .map(|(_, a)| a.norm_sqr())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn new_state_is_all_zeros() {
        let s = StateVector::new(3);
        assert_eq!(s.dim(), 8);
        assert_relative_eq!(s.probability(0), 1.0);
        assert_relative_eq!(s.total_probability(), 1.0);
    }

    #[test]
    fn norm_preserved_after_gate() {
        use crate::gate::matrices::hadamard;
        let mut s = StateVector::new(2);
        s.apply_single_qubit(&hadamard(), 0);
        s.apply_single_qubit(&hadamard(), 1);
        assert_relative_eq!(s.total_probability(), 1.0, epsilon = 1e-12);
    }
}
