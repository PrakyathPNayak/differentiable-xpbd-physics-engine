/// Projected gradient descent with backtracking line search.
///
/// Minimizes `f(x)` subject to `min_x <= x <= max_x` using gradient `grad_f(x)`
/// starting from `x0.clamp(min_x, max_x)`. Halves the step size until the
/// objective strictly decreases.
#[allow(clippy::too_many_arguments)]
pub fn projected_gradient_descent<F, G>(
    f: F,
    grad_f: G,
    x0: f64,
    lr: f64,
    max_iter: usize,
    tol: f64,
    min_x: f64,
    max_x: f64,
) -> f64
where
    F: Fn(f64) -> f64,
    G: Fn(f64) -> f64,
{
    let mut x = x0.clamp(min_x, max_x);
    let mut fx = f(x);
    for _ in 0..max_iter {
        let g = grad_f(x);
        if !g.is_finite() || g.abs() < tol {
            break;
        }
        let mut step = lr;
        let mut accepted = false;
        for _ in 0..32 {
            let candidate = (x - step * g).clamp(min_x, max_x);
            if candidate == x {
                break;
            }
            let f_cand = f(candidate);
            if f_cand.is_finite() && f_cand < fx {
                x = candidate;
                fx = f_cand;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    x
}

/// Gradient descent optimizer with backtracking line search.
///
/// Minimizes `f(x)` using gradient `grad_f(x)` starting from `x0`.
/// Returns the optimized value.
pub fn gradient_descent<F, G>(f: F, grad_f: G, x0: f64, lr: f64, max_iter: usize, tol: f64) -> f64
where
    F: Fn(f64) -> f64,
    G: Fn(f64) -> f64,
{
    projected_gradient_descent(
        f,
        grad_f,
        x0,
        lr,
        max_iter,
        tol,
        f64::NEG_INFINITY,
        f64::INFINITY,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gradient_descent_backtracks_when_lr_too_large() {
        // f(x) = (x - 3)^2; lr = 5.0 would diverge without backtracking
        let x = gradient_descent(
            |x| (x - 3.0).powi(2),
            |x| 2.0 * (x - 3.0),
            0.0,
            5.0,
            200,
            1e-10,
        );
        assert!((x - 3.0).abs() < 1e-6, "Expected x near 3.0, got {x}");
    }

    #[test]
    fn test_projected_gradient_descent_clamps_to_bounds() {
        // Unconstrained minimum is at -2.0; clamped to [0.0, inf) it should stop at 0.0
        let x = projected_gradient_descent(
            |x| (x + 2.0).powi(2),
            |x| 2.0 * (x + 2.0),
            1.0,
            0.5,
            100,
            1e-10,
            0.0,
            f64::INFINITY,
        );
        assert_eq!(x, 0.0);
    }
}
