use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Dual number for forward-mode automatic differentiation.
#[derive(Debug, Clone, Copy)]
pub struct Dual {
    pub val: f64,
    pub deriv: f64,
}

impl Dual {
    /// Create a new dual number with the given value and derivative.
    pub fn new(val: f64, deriv: f64) -> Self {
        Self { val, deriv }
    }

    /// Create a constant (derivative = 0).
    pub fn constant(val: f64) -> Self {
        Self { val, deriv: 0.0 }
    }

    /// Create a variable (derivative = 1) for differentiation.
    pub fn variable(val: f64) -> Self {
        Self { val, deriv: 1.0 }
    }

    /// Square root with derivative propagation: `d(√x)/dx = 1/(2√x)`.
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        Self {
            val: s,
            deriv: if s.abs() < 1e-20 {
                0.0
            } else {
                self.deriv / (2.0 * s)
            },
        }
    }

    /// Absolute value with derivative propagation.
    pub fn abs(self) -> Self {
        if self.val >= 0.0 {
            self
        } else {
            -self
        }
    }
}

impl fmt::Display for Dual {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({} + {}ε)", self.val, self.deriv)
    }
}

impl From<f64> for Dual {
    fn from(val: f64) -> Self {
        Self::constant(val)
    }
}

impl PartialEq for Dual {
    fn eq(&self, other: &Self) -> bool {
        self.val == other.val
    }
}

impl PartialOrd for Dual {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.val.partial_cmp(&other.val)
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val + rhs.val,
            deriv: self.deriv + rhs.deriv,
        }
    }
}

impl Sub for Dual {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val - rhs.val,
            deriv: self.deriv - rhs.deriv,
        }
    }
}

impl Mul for Dual {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            val: self.val * rhs.val,
            deriv: self.val * rhs.deriv + self.deriv * rhs.val,
        }
    }
}

impl Div for Dual {
    type Output = Self;
    /// Division with derivative propagation: `d(a/b) = (a'b - ab') / b²`.
    ///
    /// Guards against zero divisors (or `rhs.val²` underflowing to zero) by
    /// returning `Dual::new(0.0, 0.0)` instead of propagating `NaN`/`Inf`.
    fn div(self, rhs: Self) -> Self {
        let denom = rhs.val * rhs.val;
        if rhs.val == 0.0 || denom == 0.0 {
            return Self {
                val: 0.0,
                deriv: 0.0,
            };
        }
        Self {
            val: self.val / rhs.val,
            deriv: (self.deriv * rhs.val - self.val * rhs.deriv) / denom,
        }
    }
}

impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            deriv: -self.deriv,
        }
    }
}

pub type DualVec3 = nalgebra::Vector3<Dual>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dual_arithmetic() {
        let a = Dual::new(3.0, 1.0);
        let b = Dual::new(2.0, 0.0);

        let sum = a + b;
        assert!((sum.val - 5.0).abs() < 1e-10);
        assert!((sum.deriv - 1.0).abs() < 1e-10);

        let prod = a * b;
        assert!((prod.val - 6.0).abs() < 1e-10);
        assert!((prod.deriv - 2.0).abs() < 1e-10);

        let div = a / b;
        assert!((div.val - 1.5).abs() < 1e-10);
        assert!((div.deriv - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_dual_sqrt() {
        let x = Dual::new(4.0, 1.0);
        let s = x.sqrt();
        assert!((s.val - 2.0).abs() < 1e-10);
        assert!((s.deriv - 0.25).abs() < 1e-10);
    }

    #[test]
    fn test_dual_div_by_zero_guard() {
        let a = Dual::new(3.0, 1.0);
        let zero = Dual::new(0.0, 2.0);
        let res = a / zero;
        assert!(res.val.is_finite() && res.deriv.is_finite());
        assert_eq!(res.val, 0.0);
        assert_eq!(res.deriv, 0.0);

        let tiny = Dual::new(1e-200, 1.0);
        let res_tiny = a / tiny;
        assert!(res_tiny.val.is_finite() && res_tiny.deriv.is_finite());
        assert_eq!(res_tiny.val, 0.0);
        assert_eq!(res_tiny.deriv, 0.0);
    }

    #[test]
    fn test_dual_vec3_construction() {
        let v = DualVec3::new(
            Dual::new(1.0, 1.0),
            Dual::constant(2.0),
            Dual::constant(3.0),
        );
        assert!((v.x.val - 1.0).abs() < 1e-12);
        assert!((v.x.deriv - 1.0).abs() < 1e-12);
        assert!((v.y.val - 2.0).abs() < 1e-12);
        assert!((v.z.val - 3.0).abs() < 1e-12);
    }
}
