//! The "hello world" of quantum computing: preparing and measuring
//! a Bell state Φ⁺ = (|00⟩ + |11⟩)/√2.
//!
//! Run with: cargo run --example bell_state

use qsim_rs::Circuit;
use qsim_rs::measure::sample_counts;

fn main() {
    // Circuit:
    //   q0: ──H──●──
    //            │
    //   q1: ─────X──
    let circuit = Circuit::new(2).h(0).cnot(0, 1);
    let state = circuit.run();

    println!("Final state amplitudes:");
    for (i, amp) in state.amplitudes().iter().enumerate() {
        if amp.norm_sqr() > 1e-12 {
            println!("  |{:02b}⟩  amp = {:.4}  P = {:.4}", i, amp, amp.norm_sqr());
        }
    }

    let mut rng = rand::thread_rng();
    let shots = 1024;
    let counts = sample_counts(&state, shots, &mut rng);

    println!("\nMeasurement histogram ({shots} shots):");
    let mut keys: Vec<_> = counts.keys().collect();
    keys.sort();
    for k in keys {
        let n = counts[k];
        let bar = "█".repeat(n * 40 / shots);
        println!("  {k}  {n:>5}  {bar}");
    }
}
