use serde::{Deserialize, Serialize};

pub type Real = f64;
pub type Vec3 = nalgebra::Vector3<Real>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimConfig {
    pub dt: Real,
    pub substeps: usize,
    pub gravity: Vec3,
    pub num_solver_iterations: usize,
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
