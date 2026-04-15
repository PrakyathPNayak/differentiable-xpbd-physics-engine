//! Inverse problem: estimate compliance from observed behavior.
//!
//! Uses differentiable simulation to recover a constraint's compliance
//! parameter from a target trajectory via gradient descent.
//!
//! Run: `cargo run --example inverse_problem`

use xpbd_diff::diff_constraint::diff_distance_project;
use xpbd_diff::dual::Dual;

fn simulate(
    init_ax: f64,
    bx: f64,
    rest_length: f64,
    compliance: f64,
    dt: f64,
    steps: usize,
) -> f64 {
    let mut ax = init_ax;
    let mut lam = 0.0;
    for _ in 0..steps {
        let r = diff_distance_project(
            ax,
            0.0,
            0.0,
            bx,
            0.0,
            0.0,
            1.0,
            1.0,
            rest_length,
            compliance,
            dt,
            lam,
        );
        ax = r.0;
        lam = r.6;
    }
    ax
}

fn main() {
    let init_ax = 2.0;
    let bx = 0.0;
    let rest_length = 1.0;
    let dt = 1.0 / 60.0;
    let steps = 10;

    // Ground truth
    let true_compliance = 0.005;
    let target_ax = simulate(init_ax, bx, rest_length, true_compliance, dt, steps);

    println!("Inverse Problem: Compliance Estimation");
    println!("=======================================");
    println!("True compliance: {true_compliance}");
    println!("Target final A.x: {target_ax:.6}");
    println!();

    // Initial guess
    let mut compliance = 0.05;
    let lr = 1e-6;
    let max_iter = 2000;

    println!("Iter |  Compliance  |    Loss    |  Gradient");
    println!("-----|-------------|------------|----------");

    for iter in 0..max_iter {
        // Forward pass with dual numbers to get gradient w.r.t. compliance
        let mut d_ax = Dual::constant(init_ax);
        let mut d_lam = Dual::constant(0.0);
        let d_compliance = Dual::new(compliance, 1.0);

        for _ in 0..steps {
            let r = diff_distance_project(
                d_ax,
                Dual::constant(0.0),
                Dual::constant(0.0),
                Dual::constant(bx),
                Dual::constant(0.0),
                Dual::constant(0.0),
                Dual::constant(1.0),
                Dual::constant(1.0),
                Dual::constant(rest_length),
                d_compliance,
                Dual::constant(dt),
                d_lam,
            );
            d_ax = r.0;
            d_lam = r.6;
        }

        let residual = d_ax.val - target_ax;
        let loss = residual * residual;
        let grad = 2.0 * residual * d_ax.deriv;

        if iter % 200 == 0 || iter == max_iter - 1 {
            println!("{iter:4} | {compliance:11.6} | {loss:10.2e} | {grad:10.2e}");
        }

        if grad.abs() < 1e-14 {
            println!("\nConverged at iteration {iter}");
            break;
        }

        compliance -= lr * grad;
        compliance = compliance.max(1e-10); // keep positive
    }

    println!();
    println!("Estimated compliance: {compliance:.6}");
    println!("True compliance:      {true_compliance:.6}");
    println!(
        "Relative error:       {:.4}%",
        100.0 * (compliance - true_compliance).abs() / true_compliance
    );
}
