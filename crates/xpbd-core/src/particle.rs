use crate::types::{Real, Vec3};

#[derive(Debug, Clone)]
pub struct ParticleSystem {
    pub positions: Vec<Vec3>,
    pub prev_positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub inv_masses: Vec<Real>,
    pub external_forces: Vec<Vec3>,
}

impl ParticleSystem {
    pub fn new() -> Self {
        Self {
            positions: Vec::new(),
            prev_positions: Vec::new(),
            velocities: Vec::new(),
            inv_masses: Vec::new(),
            external_forces: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Add a particle. A mass of 0.0 (or negative) means infinite mass (static particle).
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

    pub fn apply_external_forces(&mut self, dt: Real) {
        for i in 0..self.len() {
            if self.inv_masses[i] > 0.0 {
                self.velocities[i] += self.external_forces[i] * self.inv_masses[i] * dt;
            }
        }
    }

    pub fn predict_positions(&mut self, dt: Real) {
        for i in 0..self.len() {
            self.prev_positions[i] = self.positions[i];
            if self.inv_masses[i] > 0.0 {
                self.positions[i] += self.velocities[i] * dt;
            }
        }
    }

    pub fn update_velocities(&mut self, dt: Real) {
        let inv_dt = 1.0 / dt;
        for i in 0..self.len() {
            if self.inv_masses[i] > 0.0 {
                self.velocities[i] = (self.positions[i] - self.prev_positions[i]) * inv_dt;
            }
        }
    }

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
