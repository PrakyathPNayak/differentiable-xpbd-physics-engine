#![allow(clippy::too_many_arguments)]

use crate::optimizer::gradient_descent;
use xpbd_diff::diff_constraint::{diff_distance_project, DiffScalar};
use xpbd_diff::dual::Dual;

/// Generic XPBD simulation of a single particle (A) connected to a fixed particle (B)
/// with a distance constraint, updating velocity each step as `v = (x - x_prev) / dt`.
/// Returns final x-position of particle A.
fn simulate_with_init_vx_generic<S: DiffScalar>(
    init_ax: S,
    bx: S,
    init_vx: S,
    rest_length: S,
    compliance: S,
    dt: S,
    num_steps: usize,
    num_iters: usize,
) -> S {
    if dt.val() <= 0.0 || !dt.val().is_finite() {
        return init_ax;
    }
    let zero = S::zero();
    let one = S::one();
    let mut ax = init_ax;
    let mut vx = init_vx;
    for _ in 0..num_steps {
        let prev_ax = ax;
        ax = ax + vx * dt;
        let mut lam = zero;
        for _ in 0..num_iters {
            let r = diff_distance_project(
                ax,
                zero,
                zero,
                bx,
                zero,
                zero,
                one,
                zero,
                rest_length,
                compliance,
                dt,
                lam,
            );
            ax = r.0;
            lam = r.6;
        }
        vx = (ax - prev_ax) / dt;
    }
    ax
}

/// Simulate a single particle (A) connected to a fixed particle (B) with a distance constraint,
/// using full per-step XPBD predict and velocity update (`v = (x - x_prev) / dt`).
/// Returns final x-position of particle A.
fn simulate_with_init_vx(
    init_ax: f64,
    bx: f64,
    init_vx: f64,
    rest_length: f64,
    compliance: f64,
    dt: f64,
    num_steps: usize,
    num_iters: usize,
) -> f64 {
    simulate_with_init_vx_generic(
        init_ax,
        bx,
        init_vx,
        rest_length,
        compliance,
        dt,
        num_steps,
        num_iters,
    )
}

/// Compute loss = (final_ax - target)^2 for a given initial velocity.
fn velocity_loss(
    init_vx: f64,
    init_ax: f64,
    bx: f64,
    target: f64,
    rest_length: f64,
    compliance: f64,
    dt: f64,
    num_steps: usize,
    num_iters: usize,
) -> f64 {
    let final_ax = simulate_with_init_vx(
        init_ax,
        bx,
        init_vx,
        rest_length,
        compliance,
        dt,
        num_steps,
        num_iters,
    );
    (final_ax - target).powi(2)
}

/// Compute gradient of loss w.r.t. initial velocity using dual numbers.
fn velocity_loss_grad(
    init_vx: f64,
    init_ax: f64,
    bx: f64,
    target: f64,
    rest_length: f64,
    compliance: f64,
    dt: f64,
    num_steps: usize,
    num_iters: usize,
) -> f64 {
    let d_ax = simulate_with_init_vx_generic(
        Dual::constant(init_ax),
        Dual::constant(bx),
        Dual::new(init_vx, 1.0),
        Dual::constant(rest_length),
        Dual::constant(compliance),
        Dual::constant(dt),
        num_steps,
        num_iters,
    );

    let residual = d_ax.val - target;
    2.0 * residual * d_ax.deriv
}

/// Optimize initial velocity to hit a target final x-position.
pub fn match_trajectory(
    init_ax: f64,
    bx: f64,
    target_ax: f64,
    rest_length: f64,
    compliance: f64,
    dt: f64,
    num_steps: usize,
    num_iters: usize,
    init_vx_guess: f64,
) -> f64 {
    let f = |vx: f64| {
        velocity_loss(
            vx,
            init_ax,
            bx,
            target_ax,
            rest_length,
            compliance,
            dt,
            num_steps,
            num_iters,
        )
    };
    let g = |vx: f64| {
        velocity_loss_grad(
            vx,
            init_ax,
            bx,
            target_ax,
            rest_length,
            compliance,
            dt,
            num_steps,
            num_iters,
        )
    };

    gradient_descent(f, g, init_vx_guess, 0.5, 10000, 1e-14)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trajectory_matching_hits_target() {
        let init_ax = 0.0;
        let bx = -2.0;
        let rest_length = 2.0;
        let compliance = 0.01;
        let dt = 1.0 / 60.0;
        let num_steps = 3;
        let num_iters = 5;

        // Generate a reachable target by simulating with a known velocity
        let known_vx = 10.0;
        let target_ax = simulate_with_init_vx(
            init_ax,
            bx,
            known_vx,
            rest_length,
            compliance,
            dt,
            num_steps,
            num_iters,
        );

        let opt_vx = match_trajectory(
            init_ax,
            bx,
            target_ax,
            rest_length,
            compliance,
            dt,
            num_steps,
            num_iters,
            5.0,
        );

        // Verify: simulate with optimized velocity
        let final_ax = simulate_with_init_vx(
            init_ax,
            bx,
            opt_vx,
            rest_length,
            compliance,
            dt,
            num_steps,
            num_iters,
        );
        let err = (final_ax - target_ax).abs();
        assert!(
            err < 0.05,
            "Trajectory matching error too large: final={final_ax}, target={target_ax}, err={err}"
        );
    }

    #[test]
    fn test_velocity_loss_grad_matches_finite_diff() {
        let init_ax = 0.0;
        let bx = -2.0;
        let rest_length = 2.0;
        let compliance = 0.01;
        let dt = 1.0 / 60.0;
        let num_steps = 3;
        let num_iters = 5;
        let target = 2.1;
        let vx = 6.0;

        let grad_ad = velocity_loss_grad(
            vx,
            init_ax,
            bx,
            target,
            rest_length,
            compliance,
            dt,
            num_steps,
            num_iters,
        );
        let eps = 1e-6;
        let l_plus = velocity_loss(
            vx + eps,
            init_ax,
            bx,
            target,
            rest_length,
            compliance,
            dt,
            num_steps,
            num_iters,
        );
        let l_minus = velocity_loss(
            vx - eps,
            init_ax,
            bx,
            target,
            rest_length,
            compliance,
            dt,
            num_steps,
            num_iters,
        );
        let grad_fd = (l_plus - l_minus) / (2.0 * eps);
        let rel_err = (grad_ad - grad_fd).abs() / grad_fd.abs().max(1e-10);
        assert!(
            rel_err < 1e-5,
            "Velocity loss grad mismatch: ad={grad_ad}, fd={grad_fd}, rel_err={rel_err}"
        );
    }
}
