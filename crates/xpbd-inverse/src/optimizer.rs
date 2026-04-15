/// Simple gradient descent optimizer.
///
/// Minimizes `f(x)` using gradient `grad_f(x)` starting from `x0`.
/// Returns the optimized value.
pub fn gradient_descent<F, G>(f: F, grad_f: G, x0: f64, lr: f64, max_iter: usize, tol: f64) -> f64
where
    F: Fn(f64) -> f64,
    G: Fn(f64) -> f64,
{
    let mut x = x0;
    for _ in 0..max_iter {
        let g = grad_f(x);
        if g.abs() < tol {
            break;
        }
        x -= lr * g;
        let _val = f(x);
    }
    x
}
