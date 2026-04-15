//! Gradient computation: demonstrates forward-mode AD through the XPBD solver.
//!
//! Shows how to compute the derivative of the final particle position
//! with respect to initial position using dual numbers.
//!
//! Run: `cargo run --example gradient_computation`

use xpbd_diff::diff_constraint::diff_distance_project;
use xpbd_diff::dual::Dual;

fn main() {
    let rest_length = 1.0;
    let compliance = 0.001;
    let dt = 1.0 / 60.0;
    let w_a = 1.0; // inverse mass of particle A
    let w_b = 1.0; // inverse mass of particle B
    let num_iterations = 10;

    // Initial positions: A at (2.0, 0, 0), B at origin
    let init_ax = 2.0;

    println!("Gradient Computation via Dual Numbers");
    println!("======================================");
    println!("Setup: two particles, rest_length={rest_length}, compliance={compliance}");
    println!("Initial: A=({init_ax}, 0, 0), B=(0, 0, 0)");
    println!();

    // --- Forward pass with dual numbers ---
    // We want d(final_ax)/d(init_ax)
    let mut d_ax = Dual::new(init_ax, 1.0); // seed derivative = 1
    let mut d_ay = Dual::constant(0.0);
    let mut d_az = Dual::constant(0.0);
    let mut d_bx = Dual::constant(0.0);
    let mut d_by = Dual::constant(0.0);
    let mut d_bz = Dual::constant(0.0);
    let mut d_lambda = Dual::constant(0.0);

    println!("Iteration | Position A.x | d(A.x)/d(init_ax) | Lambda");
    println!("----------|-------------|-------------------|-------");

    for i in 0..num_iterations {
        let result = diff_distance_project(
            d_ax,
            d_ay,
            d_az,
            d_bx,
            d_by,
            d_bz,
            Dual::constant(w_a),
            Dual::constant(w_b),
            Dual::constant(rest_length),
            Dual::constant(compliance),
            Dual::constant(dt),
            d_lambda,
        );
        d_ax = result.0;
        d_ay = result.1;
        d_az = result.2;
        d_bx = result.3;
        d_by = result.4;
        d_bz = result.5;
        d_lambda = result.6;

        println!(
            "    {:2}    | {:11.6} | {:17.6} | {:.6}",
            i + 1,
            d_ax.val,
            d_ax.deriv,
            d_lambda.val,
        );
    }

    println!();
    println!("Final A.x = {:.6}", d_ax.val);
    println!("d(final_ax)/d(init_ax) = {:.6}", d_ax.deriv);

    // --- Verify with finite differences ---
    let eps = 1e-7;
    let run = |start_ax: f64| -> f64 {
        let mut ax = start_ax;
        let mut bx = 0.0;
        let mut lam = 0.0;
        for _ in 0..num_iterations {
            let r = diff_distance_project(
                ax,
                0.0,
                0.0,
                bx,
                0.0,
                0.0,
                w_a,
                w_b,
                rest_length,
                compliance,
                dt,
                lam,
            );
            ax = r.0;
            bx = r.3;
            lam = r.6;
        }
        ax
    };
    let fd_grad = (run(init_ax + eps) - run(init_ax - eps)) / (2.0 * eps);

    println!();
    println!("Finite difference gradient: {fd_grad:.6}");
    println!(
        "Relative error: {:.2e}",
        (d_ax.deriv - fd_grad).abs() / fd_grad.abs().max(1e-10)
    );
}
