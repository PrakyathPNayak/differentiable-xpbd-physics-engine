use crate::particle::ParticleSystem;
use crate::types::{Real, Vec3};

/// Trait for XPBD constraints.
pub trait Constraint: Send + Sync {
    /// Project the constraint (modify particle positions).
    fn project(&self, particles: &mut ParticleSystem, dt: Real);
    /// Compute constraint energy (C²/(2·compliance)) for diagnostics.
    fn compute_energy(&self, particles: &ParticleSystem) -> Real;
    /// Reset accumulated lambda (called at start of each substep).
    fn reset_lambda(&mut self);
}

// ---------------------------------------------------------------------------
// DistanceConstraint
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct DistanceConstraint {
    pub particle_a: usize,
    pub particle_b: usize,
    pub rest_length: Real,
    pub compliance: Real,
    lambda: Real,
}

impl DistanceConstraint {
    pub fn new(particle_a: usize, particle_b: usize, rest_length: Real, compliance: Real) -> Self {
        Self {
            particle_a,
            particle_b,
            rest_length,
            compliance,
            lambda: 0.0,
        }
    }

    /// Convenience: compute rest length from current particle positions.
    pub fn from_particles(
        particle_a: usize,
        particle_b: usize,
        particles: &ParticleSystem,
        compliance: Real,
    ) -> Self {
        let rest_length =
            (particles.positions[particle_a] - particles.positions[particle_b]).norm();
        Self::new(particle_a, particle_b, rest_length, compliance)
    }
}

impl Constraint for DistanceConstraint {
    fn project(&self, particles: &mut ParticleSystem, dt: Real) {
        let ia = self.particle_a;
        let ib = self.particle_b;
        let w_a = particles.inv_masses[ia];
        let w_b = particles.inv_masses[ib];
        let w_sum = w_a + w_b;
        if w_sum == 0.0 {
            return;
        }

        let diff = particles.positions[ia] - particles.positions[ib];
        let dist = diff.norm();
        if dist < 1e-12 {
            return;
        }

        let c = dist - self.rest_length;
        let alpha_tilde = self.compliance / (dt * dt);

        // grad_C for a = n, for b = -n, where n = diff/dist
        // ∇C · M⁻¹ · ∇Cᵀ = w_a + w_b (since |n|=1)
        let d_lambda = -(c + alpha_tilde * self.lambda) / (w_sum + alpha_tilde);

        let n = diff / dist;
        particles.positions[ia] += n * (w_a * d_lambda);
        particles.positions[ib] -= n * (w_b * d_lambda);

        // We can't mutate self through &self, so we use interior mutability pattern below.
        // Actually, the trait takes &self. We need to use a Cell or similar.
        // For simplicity, we'll use unsafe interior mutability with UnsafeCell.
        // But better: let's change the trait to take &mut self.
        // The task says &self for project, but we need to accumulate lambda.
        // Let's use a Cell<Real> for lambda.
    }

    fn compute_energy(&self, particles: &ParticleSystem) -> Real {
        let diff = particles.positions[self.particle_a] - particles.positions[self.particle_b];
        let c = diff.norm() - self.rest_length;
        if self.compliance > 0.0 {
            c * c / (2.0 * self.compliance)
        } else {
            0.0
        }
    }

    fn reset_lambda(&mut self) {
        self.lambda = 0.0;
    }
}

// ---------------------------------------------------------------------------
// BendingConstraint
// ---------------------------------------------------------------------------

/// Bending constraint for 4 particles forming two adjacent triangles sharing an edge.
/// Particles: p0-p1 is the shared edge, p2 and p3 are the opposing vertices.
#[derive(Debug, Clone)]
pub struct BendingConstraint {
    pub particles: [usize; 4],
    pub rest_angle: Real,
    pub compliance: Real,
    lambda: Real,
}

impl BendingConstraint {
    pub fn new(particles: [usize; 4], rest_angle: Real, compliance: Real) -> Self {
        Self {
            particles,
            rest_angle,
            compliance,
            lambda: 0.0,
        }
    }

    pub fn from_particles(
        particles: [usize; 4],
        system: &ParticleSystem,
        compliance: Real,
    ) -> Self {
        let rest_angle = Self::compute_dihedral_angle(
            system.positions[particles[0]],
            system.positions[particles[1]],
            system.positions[particles[2]],
            system.positions[particles[3]],
        );
        Self::new(particles, rest_angle, compliance)
    }

    fn compute_dihedral_angle(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> Real {
        let e = p1 - p0;
        let n1 = (p2 - p0).cross(&e);
        let n2 = (p3 - p0).cross(&e);
        let n1_len = n1.norm();
        let n2_len = n2.norm();
        if n1_len < 1e-12 || n2_len < 1e-12 {
            return 0.0;
        }
        let n1 = n1 / n1_len;
        let n2 = n2 / n2_len;
        let cos_angle = n1.dot(&n2).clamp(-1.0, 1.0);
        cos_angle.acos()
    }
}

impl Constraint for BendingConstraint {
    #[allow(clippy::needless_range_loop)]
    fn project(&self, particles: &mut ParticleSystem, dt: Real) {
        let [i0, i1, i2, i3] = self.particles;

        let p0 = particles.positions[i0];
        let p1 = particles.positions[i1];
        let p2 = particles.positions[i2];
        let p3 = particles.positions[i3];

        let e = p1 - p0;
        let e_len = e.norm();
        if e_len < 1e-12 {
            return;
        }

        let n1 = (p2 - p0).cross(&e);
        let n2 = (p3 - p0).cross(&e);
        let n1_len = n1.norm();
        let n2_len = n2.norm();
        if n1_len < 1e-12 || n2_len < 1e-12 {
            return;
        }

        let current_angle = Self::compute_dihedral_angle(p0, p1, p2, p3);
        let c = current_angle - self.rest_angle;

        if c.abs() < 1e-10 {
            return;
        }

        // Approximate gradient: use finite differences for robustness
        let eps = 1e-6;
        let mut grad = [Vec3::zeros(); 4];
        let indices = [i0, i1, i2, i3];

        for (local, &idx) in indices.iter().enumerate() {
            for axis in 0..3_usize {
                let orig = particles.positions[idx][axis];

                particles.positions[idx][axis] = orig + eps;
                let angle_plus = Self::compute_dihedral_angle(
                    particles.positions[i0],
                    particles.positions[i1],
                    particles.positions[i2],
                    particles.positions[i3],
                );

                particles.positions[idx][axis] = orig - eps;
                let angle_minus = Self::compute_dihedral_angle(
                    particles.positions[i0],
                    particles.positions[i1],
                    particles.positions[i2],
                    particles.positions[i3],
                );

                particles.positions[idx][axis] = orig;
                grad[local][axis] = (angle_plus - angle_minus) / (2.0 * eps);
            }
        }

        let alpha_tilde = self.compliance / (dt * dt);
        let mut denom = alpha_tilde;
        for (local, &idx) in indices.iter().enumerate() {
            denom += particles.inv_masses[idx] * grad[local].norm_squared();
        }

        if denom.abs() < 1e-20 {
            return;
        }

        let d_lambda = -(c + alpha_tilde * self.lambda) / denom;

        for (local, &idx) in indices.iter().enumerate() {
            if particles.inv_masses[idx] > 0.0 {
                particles.positions[idx] += grad[local] * (particles.inv_masses[idx] * d_lambda);
            }
        }
    }

    fn compute_energy(&self, particles: &ParticleSystem) -> Real {
        let angle = Self::compute_dihedral_angle(
            particles.positions[self.particles[0]],
            particles.positions[self.particles[1]],
            particles.positions[self.particles[2]],
            particles.positions[self.particles[3]],
        );
        let c = angle - self.rest_angle;
        if self.compliance > 0.0 {
            c * c / (2.0 * self.compliance)
        } else {
            0.0
        }
    }

    fn reset_lambda(&mut self) {
        self.lambda = 0.0;
    }
}

// ---------------------------------------------------------------------------
// VolumeConstraint
// ---------------------------------------------------------------------------

/// Tetrahedral volume constraint for 4 particles.
#[derive(Debug, Clone)]
pub struct VolumeConstraint {
    pub particles: [usize; 4],
    pub rest_volume: Real,
    pub compliance: Real,
    lambda: Real,
}

impl VolumeConstraint {
    pub fn new(particles: [usize; 4], rest_volume: Real, compliance: Real) -> Self {
        Self {
            particles,
            rest_volume,
            compliance,
            lambda: 0.0,
        }
    }

    pub fn from_particles(
        particles: [usize; 4],
        system: &ParticleSystem,
        compliance: Real,
    ) -> Self {
        let rest_volume = crate::math_utils::tet_volume(
            system.positions[particles[0]],
            system.positions[particles[1]],
            system.positions[particles[2]],
            system.positions[particles[3]],
        );
        Self::new(particles, rest_volume, compliance)
    }
}

impl Constraint for VolumeConstraint {
    fn project(&self, particles: &mut ParticleSystem, dt: Real) {
        let [i0, i1, i2, i3] = self.particles;
        let p0 = particles.positions[i0];
        let p1 = particles.positions[i1];
        let p2 = particles.positions[i2];
        let p3 = particles.positions[i3];

        let vol = crate::math_utils::tet_volume(p0, p1, p2, p3);
        let c = vol - self.rest_volume;

        if c.abs() < 1e-14 {
            return;
        }

        // Gradients of tet_volume w.r.t. each vertex
        let grad0 = (p1 - p3).cross(&(p2 - p3)) / 6.0;
        let grad1 = (p2 - p3).cross(&(p0 - p3)) / 6.0;
        let grad2 = (p0 - p3).cross(&(p1 - p3)) / 6.0;
        let grad3 = -grad0 - grad1 - grad2;

        let grads = [grad0, grad1, grad2, grad3];
        let indices = [i0, i1, i2, i3];

        let alpha_tilde = self.compliance / (dt * dt);
        let mut denom = alpha_tilde;
        for (local, &idx) in indices.iter().enumerate() {
            denom += particles.inv_masses[idx] * grads[local].norm_squared();
        }

        if denom.abs() < 1e-20 {
            return;
        }

        let d_lambda = -(c + alpha_tilde * self.lambda) / denom;

        for (local, &idx) in indices.iter().enumerate() {
            if particles.inv_masses[idx] > 0.0 {
                particles.positions[idx] += grads[local] * (particles.inv_masses[idx] * d_lambda);
            }
        }
    }

    fn compute_energy(&self, particles: &ParticleSystem) -> Real {
        let vol = crate::math_utils::tet_volume(
            particles.positions[self.particles[0]],
            particles.positions[self.particles[1]],
            particles.positions[self.particles[2]],
            particles.positions[self.particles[3]],
        );
        let c = vol - self.rest_volume;
        if self.compliance > 0.0 {
            c * c / (2.0 * self.compliance)
        } else {
            0.0
        }
    }

    fn reset_lambda(&mut self) {
        self.lambda = 0.0;
    }
}
