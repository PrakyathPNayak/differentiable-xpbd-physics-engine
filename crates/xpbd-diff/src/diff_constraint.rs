use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::dual::Dual;

/// Trait for scalars that support differentiation (works with both f64 and Dual).
pub trait DiffScalar:
    Clone
    + Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + From<f64>
    + PartialOrd
    + std::fmt::Debug
{
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn zero() -> Self;
    fn one() -> Self;
    fn val(self) -> f64;
}

impl DiffScalar for f64 {
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn val(self) -> f64 {
        self
    }
}

impl DiffScalar for Dual {
    fn sqrt(self) -> Self {
        Dual::sqrt(self)
    }
    fn abs(self) -> Self {
        Dual::abs(self)
    }
    fn zero() -> Self {
        Dual::constant(0.0)
    }
    fn one() -> Self {
        Dual::constant(1.0)
    }
    fn val(self) -> f64 {
        self.val
    }
}

/// Differentiable distance constraint value: C = |x_a - x_b| - rest_length
pub fn distance_constraint_value<S: DiffScalar>(
    ax: S,
    ay: S,
    az: S,
    bx: S,
    by: S,
    bz: S,
    rest_length: S,
) -> S {
    let dx = ax - bx;
    let dy = ay - by;
    let dz = az - bz;
    let dist_sq = dx * dx + dy * dy + dz * dz;
    let dist = dist_sq.sqrt();
    dist - rest_length
}

/// Differentiable distance constraint projection (single iteration).
///
/// Returns updated positions (ax, ay, az, bx, by, bz) and updated lambda.
///
/// # Singularity handling
/// When `dist < 1e-12`, positions and lambda are returned unchanged. This
/// introduces a non-differentiable branch point. In practice, well-separated
/// initial configurations avoid this region. For gradients very close to the
/// singularity, use finite differences as a cross-check.
#[allow(clippy::too_many_arguments)]
pub fn diff_distance_project<S: DiffScalar>(
    ax: S,
    ay: S,
    az: S,
    bx: S,
    by: S,
    bz: S,
    w_a: S,
    w_b: S,
    rest_length: S,
    compliance: S,
    dt: S,
    lambda: S,
) -> (S, S, S, S, S, S, S) {
    let dx = ax - bx;
    let dy = ay - by;
    let dz = az - bz;
    let dist_sq = dx * dx + dy * dy + dz * dz;

    // Guard: avoid division by zero when particles overlap.
    // This check uses the primal value only so the branch does not
    // corrupt dual derivatives for configurations away from the singularity.
    if dist_sq.val() < 1e-24 {
        return (ax, ay, az, bx, by, bz, lambda);
    }

    let dist = dist_sq.sqrt();

    let c = dist - rest_length;
    let alpha_tilde = compliance / (dt * dt);
    let w_sum = w_a + w_b;
    let denom = w_sum + alpha_tilde;

    if denom.val().abs() < 1e-20 {
        return (ax, ay, az, bx, by, bz, lambda);
    }

    let d_lambda = (S::zero() - c - alpha_tilde * lambda) / denom;

    let nx = dx / dist;
    let ny = dy / dist;
    let nz = dz / dist;

    let new_ax = ax + nx * (w_a * d_lambda);
    let new_ay = ay + ny * (w_a * d_lambda);
    let new_az = az + nz * (w_a * d_lambda);

    let new_bx = bx - nx * (w_b * d_lambda);
    let new_by = by - ny * (w_b * d_lambda);
    let new_bz = bz - nz * (w_b * d_lambda);

    let new_lambda = lambda + d_lambda;

    (new_ax, new_ay, new_az, new_bx, new_by, new_bz, new_lambda)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual::Dual;

    #[test]
    fn test_gradient_vs_finite_diff() {
        // Two particles at known positions, compute dC/d(ax)
        let ax = 1.0_f64;
        let ay = 0.0;
        let az = 0.0;
        let bx = 0.0;
        let by = 0.0;
        let bz = 0.0;
        let rest_length = 0.5;

        // Dual number gradient
        let c_dual = distance_constraint_value(
            Dual::new(ax, 1.0),
            Dual::constant(ay),
            Dual::constant(az),
            Dual::constant(bx),
            Dual::constant(by),
            Dual::constant(bz),
            Dual::constant(rest_length),
        );
        let grad_dual = c_dual.deriv;

        // Finite difference gradient
        let eps = 1e-7;
        let c_plus = distance_constraint_value(ax + eps, ay, az, bx, by, bz, rest_length);
        let c_minus = distance_constraint_value(ax - eps, ay, az, bx, by, bz, rest_length);
        let grad_fd = (c_plus - c_minus) / (2.0 * eps);

        let rel_err = (grad_dual - grad_fd).abs() / grad_fd.abs().max(1e-10);
        assert!(
            rel_err < 1e-4,
            "Relative error too large: {rel_err} (dual={grad_dual}, fd={grad_fd})"
        );
    }

    #[test]
    fn test_differentiate_through_solver_steps() {
        // Differentiate position after 5 projection steps w.r.t. initial position
        let rest_length = 1.0;
        let compliance = 0.0001;
        let dt = 1.0 / 60.0;
        let w_a = 1.0;
        let w_b = 1.0;

        // Initial positions
        let init_ax = 1.5_f64;
        let ay = 0.0;
        let az = 0.0;
        let bx = 0.0;
        let by = 0.0;
        let bz = 0.0;

        // Forward pass with dual to get gradient of final ax w.r.t. init_ax
        let mut d_ax = Dual::new(init_ax, 1.0);
        let mut d_ay = Dual::constant(ay);
        let mut d_az = Dual::constant(az);
        let mut d_bx = Dual::constant(bx);
        let mut d_by = Dual::constant(by);
        let mut d_bz = Dual::constant(bz);
        let mut d_lambda = Dual::constant(0.0);

        for _ in 0..5 {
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
        }
        let grad_dual = d_ax.deriv;

        // Finite difference
        let eps = 1e-7;
        let run = |start_ax: f64| -> f64 {
            let mut ax = start_ax;
            let mut ay_ = ay;
            let mut az_ = az;
            let mut bx_ = bx;
            let mut by_ = by;
            let mut bz_ = bz;
            let mut lam = 0.0;
            for _ in 0..5 {
                let r = diff_distance_project(
                    ax,
                    ay_,
                    az_,
                    bx_,
                    by_,
                    bz_,
                    w_a,
                    w_b,
                    rest_length,
                    compliance,
                    dt,
                    lam,
                );
                ax = r.0;
                ay_ = r.1;
                az_ = r.2;
                bx_ = r.3;
                by_ = r.4;
                bz_ = r.5;
                lam = r.6;
            }
            ax
        };

        let fd_grad = (run(init_ax + eps) - run(init_ax - eps)) / (2.0 * eps);

        let rel_err = (grad_dual - fd_grad).abs() / fd_grad.abs().max(1e-10);
        assert!(
            rel_err < 1e-4,
            "5-step gradient error too large: {rel_err} (dual={grad_dual}, fd={fd_grad})"
        );
    }

    #[test]
    fn test_gradients_away_from_singularity() {
        // Verify dual-number gradients match finite differences for well-separated particles
        let configs: Vec<(f64, f64)> = vec![
            (2.0, 0.0), // along x-axis
            (0.0, 3.0), // along y-axis
            (1.5, 1.5), // diagonal
        ];
        let rest_length = 1.0;
        let eps = 1e-7;

        for (ax, ay) in configs {
            let c_dual = distance_constraint_value(
                Dual::new(ax, 1.0),
                Dual::constant(ay),
                Dual::constant(0.0),
                Dual::constant(0.0),
                Dual::constant(0.0),
                Dual::constant(0.0),
                Dual::constant(rest_length),
            );

            let c_plus = distance_constraint_value(ax + eps, ay, 0.0, 0.0, 0.0, 0.0, rest_length);
            let c_minus = distance_constraint_value(ax - eps, ay, 0.0, 0.0, 0.0, 0.0, rest_length);
            let grad_fd = (c_plus - c_minus) / (2.0 * eps);

            let rel_err = (c_dual.deriv - grad_fd).abs() / grad_fd.abs().max(1e-10);
            assert!(
                rel_err < 1e-4,
                "Gradient mismatch at ({ax},{ay}): dual={}, fd={grad_fd}, err={rel_err}",
                c_dual.deriv
            );
        }
    }

    #[test]
    fn test_singularity_behavior_documented() {
        // When particles overlap (dist ~ 0), the constraint returns positions unchanged.
        // This documents the non-differentiable branch: gradients are zero at the singularity.
        let ax = 0.0_f64;
        let bx = 0.0;

        let result = diff_distance_project(
            Dual::new(ax, 1.0),
            Dual::constant(0.0),
            Dual::constant(0.0),
            Dual::constant(bx),
            Dual::constant(0.0),
            Dual::constant(0.0),
            Dual::constant(1.0),
            Dual::constant(1.0),
            Dual::constant(1.0),
            Dual::constant(0.001),
            Dual::constant(1.0 / 60.0),
            Dual::constant(0.0),
        );

        // At the singularity, positions should be returned unchanged
        assert!(
            (result.0.val - ax).abs() < 1e-15,
            "Position should be unchanged at singularity"
        );
        // Gradient at singularity is identity (pass-through)
        assert!(
            (result.0.deriv - 1.0).abs() < 1e-15,
            "Gradient should be identity (pass-through) at singularity"
        );
    }
}
