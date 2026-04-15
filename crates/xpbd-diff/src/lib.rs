//! # XPBD Diff
//!
//! Forward-mode automatic differentiation for XPBD simulations.
//!
//! ## Overview
//!
//! This crate provides dual numbers and differentiable constraint implementations
//! that enable computing exact gradients of simulation outputs with respect to
//! input parameters in a single forward pass.
//!
//! ## Key Types
//!
//! - [`dual::Dual`]: Dual number type `a + bε` for forward-mode AD
//! - [`diff_constraint::DiffScalar`]: Trait abstracting over `f64` and `Dual`
//! - [`diff_constraint::diff_distance_project`]: Differentiable distance constraint
//!
//! ## Example
//!
//! ```rust
//! use xpbd_diff::dual::Dual;
//! use xpbd_diff::diff_constraint::distance_constraint_value;
//!
//! // Compute dC/d(ax) using dual numbers
//! let c = distance_constraint_value(
//!     Dual::new(1.0, 1.0), // ax with seed derivative
//!     Dual::constant(0.0), Dual::constant(0.0),
//!     Dual::constant(0.0), Dual::constant(0.0), Dual::constant(0.0),
//!     Dual::constant(0.5),
//! );
//! assert!((c.val - 0.5).abs() < 1e-10);  // C = |1-0| - 0.5 = 0.5
//! assert!((c.deriv - 1.0).abs() < 1e-10); // dC/d(ax) = 1.0
//! ```

pub mod diff_constraint;
pub mod dual;
