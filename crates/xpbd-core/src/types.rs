use serde::{Deserialize, Serialize};

/// Floating-point type used throughout the simulation.
pub type Real = f64;

/// 3D vector type (nalgebra column vector).
pub type Vec3 = nalgebra::Vector3<Real>;

/// Simulation configuration parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimConfig {
    /// Time step per frame (seconds).
    pub dt: Real,
    /// Number of substeps per frame. More substeps improve stability.
    pub substeps: usize,
    /// Gravitational acceleration vector (m/s²). Applied as acceleration, not force.
    pub gravity: Vec3,
    /// Number of constraint solver iterations per substep.
    pub num_solver_iterations: usize,
    /// Velocity damping factor applied each frame (0.0 = full damping, 1.0 = none).
    pub damping: Real,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            substeps: 1,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            num_solver_iterations: 10,
            damping: 0.99,
        }
    }
}
