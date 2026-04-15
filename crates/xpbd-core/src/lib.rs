//! # XPBD Core
//!
//! Core library for Extended Position-Based Dynamics simulation.
//!
//! ## Overview
//!
//! XPBD extends PBD by introducing compliance-based constraint relaxation
//! with Lagrange multiplier accumulation, enabling physically accurate
//! simulation with convergence guarantees.
//!
//! ## Architecture
//!
//! - [`particle::ParticleSystem`]: SoA particle storage (positions, velocities, masses)
//! - [`constraint::Constraint`] trait: Extensible constraint interface
//! - [`solver::XPBDSolver`]: Main simulation loop
//! - [`collision::Collider`]: Collision primitives (plane, sphere)
//! - [`scene::Scene`]: RON-based scene serialization
//! - [`types`]: Core type aliases (`Real`, `Vec3`, `SimConfig`)
//!
//! ## Quick Start
//!
//! ```rust
//! use xpbd_core::particle::ParticleSystem;
//! use xpbd_core::constraint::{Constraint, DistanceConstraint};
//! use xpbd_core::solver::XPBDSolver;
//! use xpbd_core::types::{SimConfig, Vec3};
//!
//! let mut particles = ParticleSystem::new();
//! particles.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 0.0); // fixed
//! particles.add_particle(Vec3::new(2.0, 0.0, 0.0), Vec3::zeros(), 1.0); // free
//!
//! let mut constraints: Vec<Box<dyn Constraint>> = vec![
//!     Box::new(DistanceConstraint::new(0, 1, 1.0, 0.001)),
//! ];
//!
//! let config = SimConfig::default();
//! XPBDSolver::step(&mut particles, &mut constraints, &[], &config);
//! ```

pub mod collision;
pub mod constraint;
pub mod math_utils;
pub mod particle;
pub mod scene;
pub mod solver;
pub mod types;
