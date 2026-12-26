use crate::types::{Real, Vec3};

/// Struct-of-Arrays particle storage for cache-friendly access.
///
/// All vectors are parallel: index `i` refers to the same particle across all arrays.
#[derive(Debug, Clone)]
pub struct ParticleSystem {
    /// Current particle positions.
    pub positions: Vec<Vec3>,
    /// Positions at the start of the current substep (for velocity update).
    pub prev_positions: Vec<Vec3>,
    /// Particle velocities.
    pub velocities: Vec<Vec3>,
    /// Inverse masses (0.0 = infinite mass / static particle).
    pub inv_masses: Vec<Real>,
    /// External accelerations (e.g., gravity). Applied as `v += a * dt`.
    pub external_forces: Vec<Vec3>,
}

impl ParticleSystem {
    /// Create an empty particle system.
    pub fn new() -> Self {
        Self {
            positions: Vec::new(),
            prev_positions: Vec::new(),
            velocities: Vec::new(),
            inv_masses: Vec::new(),
            external_forces: Vec::new(),
        }
    }

    /// Number of particles in the system.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Returns true if the system contains no particles.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Add a particle and return its index.
    ///
    /// A mass of 0.0 (or negative) creates a static (infinite mass) particle.
    pub fn add_particle(&mut self, pos: Vec3, vel: Vec3, mass: Real) -> usize {
        let idx = self.positions.len();
        self.positions.push(pos);
        self.prev_positions.push(pos);
        self.velocities.push(vel);
        self.inv_masses
            .push(if mass > 0.0 { 1.0 / mass } else { 0.0 });
        self.external_forces.push(Vec3::zeros());
        idx
    }

    /// Apply external forces as accelerations: `v += a * dt`.
    ///
    /// Note: despite the legacy field name `external_forces`, entries store
    /// accelerations (matching `XPBDSolver::step`). Only affects dynamic
    /// particles (inv_mass > 0).
    pub fn apply_external_forces(&mut self, dt: Real) {
        for i in 0..self.len() {
            if self.inv_masses[i] > 0.0 {
                self.velocities[i] += self.external_forces[i] * dt;
            }
        }
    }

    /// Save current positions and predict new positions: `x += v * dt`.
    pub fn predict_positions(&mut self, dt: Real) {
        for i in 0..self.len() {
            self.prev_positions[i] = self.positions[i];
            if self.inv_masses[i] > 0.0 {
                self.positions[i] += self.velocities[i] * dt;
            }
        }
    }

    /// Recompute velocities from position changes: `v = (x - x_prev) / dt`.
    pub fn update_velocities(&mut self, dt: Real) {
        if dt == 0.0 || !dt.is_finite() {
            return;
        }
        let inv_dt = 1.0 / dt;
        for i in 0..self.len() {
            if self.inv_masses[i] > 0.0 {
                self.velocities[i] = (self.positions[i] - self.prev_positions[i]) * inv_dt;
            }
        }
    }

    /// Apply velocity damping: `v *= factor`.
    pub fn apply_damping(&mut self, factor: Real) {
        for i in 0..self.len() {
            self.velocities[i] *= factor;
        }
    }
}

impl Default for ParticleSystem {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_apply_external_forces_as_acceleration() {
        let mut ps = ParticleSystem::new();
        ps.add_particle(Vec3::zeros(), Vec3::zeros(), 0.0); // static
        ps.add_particle(Vec3::zeros(), Vec3::zeros(), 2.0); // dynamic, mass != 1
        let g = Vec3::new(0.0, -9.81, 0.0);
        ps.external_forces[0] = g;
        ps.external_forces[1] = g;

        let dt = 0.5;
        ps.apply_external_forces(dt);

        assert_eq!(ps.velocities[0], Vec3::zeros());
        assert!((ps.velocities[1] - g * dt).norm() < 1e-12);
    }
}
