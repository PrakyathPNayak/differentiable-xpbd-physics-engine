#![allow(clippy::too_many_arguments)]

use crate::optimizer::gradient_descent;
use xpbd_diff::diff_constraint::diff_distance_project;
use xpbd_diff::dual::Dual;

/// Simulate a single particle (A) connected to a fixed particle (B) with a distance constraint,
/// under simple ballistic motion + constraint projection.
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
    let mut ax = init_ax;
    for step in 0..num_steps {
        // Simple ballistic step: x += v * dt (only first step uses velocity)
        if step == 0 {
            ax += init_vx * dt;
        }
        let mut lam = 0.0;
        for _ in 0..num_iters {
            let r = diff_distance_project(
                ax,
                0.0,
                0.0,
                bx,
                0.0,
                0.0,
                1.0,
                0.0,
                rest_length,
                compliance,
                dt,
                lam,
            );
            ax = r.0;
            lam = r.6;
        }
    }
    ax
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
    let d_init_vx = Dual::new(init_vx, 1.0);
    let d_dt = Dual::constant(dt);

    let mut d_ax = Dual::constant(init_ax);
    for step in 0..num_steps {
        if step == 0 {
            d_ax = d_ax + d_init_vx * d_dt;
        }
        let mut d_lam = Dual::constant(0.0);
        for _ in 0..num_iters {
            let r = diff_distance_project(
                d_ax,
                Dual::constant(0.0),
                Dual::constant(0.0),
                Dual::constant(bx),
                Dual::constant(0.0),
                Dual::constant(0.0),
                Dual::constant(1.0),
                Dual::constant(0.0),
                Dual::constant(rest_length),
                Dual::constant(compliance),
                Dual::constant(dt),
                d_lam,
            );
            d_ax = r.0;
            d_lam = r.6;
        }
    }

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
}
