//! Quantum gates as 2×2 unitary matrices, plus the [`Gate`] instruction type.
//!
//! Every single-qubit gate is a unitary U ∈ SU(2) (up to global phase).
//! Controlled gates reuse the same 2×2 block, applied conditionally in
//! the control-set subspace — so CNOT is just a controlled-X and needs
//! no separate 4×4 matrix.

use num_complex::Complex64;
use std::f64::consts::FRAC_1_SQRT_2;

/// A gate instruction: which unitary, on which qubit(s).
///
/// This is *data*, not behavior — a [`crate::circuit::Circuit`] is a
/// `Vec<Gate>`, and the simulator interprets it against a state vector.
/// Keeping gates as plain data makes circuits inspectable, printable,
/// and (later) optimizable before execution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gate {
    /// Hadamard: |0⟩ → (|0⟩+|1⟩)/√2. The superposition-maker.
    H { target: usize },
    /// Pauli-X (NOT): bit flip.
    X { target: usize },
    /// Pauli-Y: bit flip + phase flip.
    Y { target: usize },
    /// Pauli-Z: phase flip on |1⟩.
    Z { target: usize },
    /// Phase gate S = √Z.
    S { target: usize },
    /// T gate = √S. With H and CNOT, forms a universal gate set.
    T { target: usize },
    /// Rotation about the Z axis by angle θ (radians).
    Rz { target: usize, theta: f64 },
    /// Rotation about the Y axis by angle θ (radians).
    Ry { target: usize, theta: f64 },
    /// Rotation about the X axis by angle θ (radians).
    Rx { target: usize, theta: f64 },
    /// Controlled-NOT: flips `target` iff `control` is |1⟩.
    /// The entangler.
    Cnot { control: usize, target: usize },
    /// Controlled-Z: phase flip iff both qubits are |1⟩.
    Cz { control: usize, target: usize },
}

impl Gate {
    /// The 2×2 unitary block this gate applies, if it is a
    /// (possibly controlled) single-qubit operation.
    pub(crate) fn unitary(&self) -> [[Complex64; 2]; 2] {
        use matrices::*;
        match *self {
            Gate::H { .. } => hadamard(),
            Gate::X { .. } | Gate::Cnot { .. } => pauli_x(),
            Gate::Y { .. } => pauli_y(),
            Gate::Z { .. } | Gate::Cz { .. } => pauli_z(),
            Gate::S { .. } => phase_s(),
            Gate::T { .. } => phase_t(),
            Gate::Rz { theta, .. } => rz(theta),
            Gate::Ry { theta, .. } => ry(theta),
            Gate::Rx { theta, .. } => rx(theta),
        }
    }
}

/// Concrete matrix constructors. Kept public for tests and for anyone
/// who wants raw unitaries without the `Gate` wrapper.
pub mod matrices {
    use super::*;

    const fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    pub fn hadamard() -> [[Complex64; 2]; 2] {
        let h = FRAC_1_SQRT_2;
        [[c(h, 0.0), c(h, 0.0)], [c(h, 0.0), c(-h, 0.0)]]
    }

    pub fn pauli_x() -> [[Complex64; 2]; 2] {
        [[c(0.0, 0.0), c(1.0, 0.0)], [c(1.0, 0.0), c(0.0, 0.0)]]
    }

    pub fn pauli_y() -> [[Complex64; 2]; 2] {
        [[c(0.0, 0.0), c(0.0, -1.0)], [c(0.0, 1.0), c(0.0, 0.0)]]
    }

    pub fn pauli_z() -> [[Complex64; 2]; 2] {
        [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(-1.0, 0.0)]]
    }

    pub fn phase_s() -> [[Complex64; 2]; 2] {
        [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(0.0, 1.0)]]
    }

    pub fn phase_t() -> [[Complex64; 2]; 2] {
        let t = Complex64::from_polar(1.0, std::f64::consts::FRAC_PI_4);
        [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), t]]
    }

    /// Rz(θ) = diag(e^{-iθ/2}, e^{+iθ/2})
    pub fn rz(theta: f64) -> [[Complex64; 2]; 2] {
        let m = Complex64::from_polar(1.0, -theta / 2.0);
        let p = Complex64::from_polar(1.0, theta / 2.0);
        [[m, c(0.0, 0.0)], [c(0.0, 0.0), p]]
    }

    /// Ry(θ) = [[cos θ/2, −sin θ/2], [sin θ/2, cos θ/2]]
    pub fn ry(theta: f64) -> [[Complex64; 2]; 2] {
        let (s, co) = (theta / 2.0).sin_cos();
        [[c(co, 0.0), c(-s, 0.0)], [c(s, 0.0), c(co, 0.0)]]
    }

    /// Rx(θ) = [[cos θ/2, −i sin θ/2], [−i sin θ/2, cos θ/2]]
    pub fn rx(theta: f64) -> [[Complex64; 2]; 2] {
        let (s, co) = (theta / 2.0).sin_cos();
        [[c(co, 0.0), c(0.0, -s)], [c(0.0, -s), c(co, 0.0)]]
    }
}

#[cfg(test)]
mod tests {
    use super::matrices::*;
    use approx::assert_relative_eq;
    use num_complex::Complex64;

    /// Check U†U = I for a 2×2 matrix — the definition of unitarity.
    fn assert_unitary(u: &[[Complex64; 2]; 2]) {
        for row in 0..2 {
            for col in 0..2 {
                // (U†U)[row][col] = Σ_k conj(U[k][row]) · U[k][col]
                let entry: Complex64 =
                    (0..2).map(|k| u[k][row].conj() * u[k][col]).sum();
                let expected = if row == col { 1.0 } else { 0.0 };
                assert_relative_eq!(entry.re, expected, epsilon = 1e-12);
                assert_relative_eq!(entry.im, 0.0, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn all_gates_are_unitary() {
        assert_unitary(&hadamard());
        assert_unitary(&pauli_x());
        assert_unitary(&pauli_y());
        assert_unitary(&pauli_z());
        assert_unitary(&phase_s());
        assert_unitary(&phase_t());
        assert_unitary(&rz(0.7));
        assert_unitary(&ry(1.3));
        assert_unitary(&rx(2.1));
    }
}
