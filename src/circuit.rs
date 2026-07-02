//! Circuit construction and execution.
//!
//! A [`Circuit`] is an ordered list of [`Gate`] instructions on a fixed
//! number of qubits. Building and running are separate phases:
//!
//! ```text
//! Circuit::new(n) ──.h(0).cnot(0,1)...──▶ Vec<Gate>   (build: pure data)
//!                                          │
//!                                          ▼ .run()
//!                                     StateVector      (execute: physics)
//! ```

use crate::gate::Gate;
use crate::state::StateVector;

/// An n-qubit quantum circuit.
#[derive(Debug, Clone, Default)]
pub struct Circuit {
    n_qubits: usize,
    gates: Vec<Gate>,
}

impl Circuit {
    /// Create an empty circuit on `n_qubits` qubits.
    pub fn new(n_qubits: usize) -> Self {
        Self { n_qubits, gates: Vec::new() }
    }

    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// The instruction list, in application order.
    pub fn gates(&self) -> &[Gate] {
        &self.gates
    }

    /// Number of gates in the circuit.
    pub fn len(&self) -> usize {
        self.gates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.gates.is_empty()
    }

    fn check_qubit(&self, q: usize) {
        assert!(
            q < self.n_qubits,
            "qubit {q} out of range for a {}-qubit circuit",
            self.n_qubits
        );
    }

    // --- Fluent builder methods -----------------------------------------
    // Each takes `mut self` and returns `Self`, enabling chains like
    // `Circuit::new(2).h(0).cnot(0, 1)`. Qubit indices are validated at
    // build time so errors surface where the circuit is written, not
    // deep inside the simulator loop.

    pub fn h(mut self, target: usize) -> Self {
        self.check_qubit(target);
        self.gates.push(Gate::H { target });
        self
    }

    pub fn x(mut self, target: usize) -> Self {
        self.check_qubit(target);
        self.gates.push(Gate::X { target });
        self
    }

    pub fn y(mut self, target: usize) -> Self {
        self.check_qubit(target);
        self.gates.push(Gate::Y { target });
        self
    }

    pub fn z(mut self, target: usize) -> Self {
        self.check_qubit(target);
        self.gates.push(Gate::Z { target });
        self
    }

    pub fn s(mut self, target: usize) -> Self {
        self.check_qubit(target);
        self.gates.push(Gate::S { target });
        self
    }

    pub fn t(mut self, target: usize) -> Self {
        self.check_qubit(target);
        self.gates.push(Gate::T { target });
        self
    }

    pub fn rx(mut self, target: usize, theta: f64) -> Self {
        self.check_qubit(target);
        self.gates.push(Gate::Rx { target, theta });
        self
    }

    pub fn ry(mut self, target: usize, theta: f64) -> Self {
        self.check_qubit(target);
        self.gates.push(Gate::Ry { target, theta });
        self
    }

    pub fn rz(mut self, target: usize, theta: f64) -> Self {
        self.check_qubit(target);
        self.gates.push(Gate::Rz { target, theta });
        self
    }

    pub fn cnot(mut self, control: usize, target: usize) -> Self {
        self.check_qubit(control);
        self.check_qubit(target);
        assert_ne!(control, target, "control and target must differ");
        self.gates.push(Gate::Cnot { control, target });
        self
    }

    pub fn cz(mut self, control: usize, target: usize) -> Self {
        self.check_qubit(control);
        self.check_qubit(target);
        assert_ne!(control, target, "control and target must differ");
        self.gates.push(Gate::Cz { control, target });
        self
    }

    // --- Execution -------------------------------------------------------

    /// Run the circuit on |00...0⟩ and return the final state.
    pub fn run(&self) -> StateVector {
        let mut state = StateVector::new(self.n_qubits);
        self.run_on(&mut state);
        state
    }

    /// Apply this circuit's gates to an existing state (in place).
    /// Useful for composing circuits or continuing after measurement.
    pub fn run_on(&self, state: &mut StateVector) {
        assert_eq!(
            state.n_qubits(),
            self.n_qubits,
            "state and circuit qubit counts differ"
        );
        for gate in &self.gates {
            match *gate {
                Gate::Cnot { control, target } | Gate::Cz { control, target } => {
                    state.apply_controlled(&gate.unitary(), control, target);
                }
                Gate::H { target }
                | Gate::X { target }
                | Gate::Y { target }
                | Gate::Z { target }
                | Gate::S { target }
                | Gate::T { target }
                | Gate::Rx { target, .. }
                | Gate::Ry { target, .. }
                | Gate::Rz { target, .. } => {
                    state.apply_single_qubit(&gate.unitary(), target);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn x_gate_flips_qubit() {
        let state = Circuit::new(1).x(0).run();
        assert_relative_eq!(state.probability(1), 1.0);
    }

    #[test]
    fn hzh_equals_x() {
        // Classic identity: HZH = X. Sanity-checks gate composition.
        let via_hzh = Circuit::new(1).h(0).z(0).h(0).run();
        let via_x = Circuit::new(1).x(0).run();
        for i in 0..2 {
            assert_relative_eq!(
                via_hzh.probability(i),
                via_x.probability(i),
                epsilon = 1e-12
            );
        }
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn invalid_qubit_panics_at_build_time() {
        let _ = Circuit::new(2).h(5);
    }
}
