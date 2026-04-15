//! # XPBD Inverse
//!
//! Inverse problem solvers using differentiable XPBD simulation.
//!
//! ## Overview
//!
//! This crate provides tools for solving inverse problems: given observed
//! simulation results, recover the input parameters that produced them.
//! It leverages forward-mode AD from `xpbd-diff` to compute gradients
//! for gradient-based optimization.
//!
//! ## Modules
//!
//! - [`optimizer`]: Simple gradient descent optimizer
//! - [`parameter_estimation`]: Estimate constraint parameters (e.g., compliance)
//! - [`trajectory_matching`]: Find initial conditions that match target trajectories

pub mod optimizer;
pub mod parameter_estimation;
pub mod trajectory_matching;
