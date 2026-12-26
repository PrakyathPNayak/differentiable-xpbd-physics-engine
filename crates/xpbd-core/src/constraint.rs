use crate::particle::ParticleSystem;
use crate::types::{Real, Vec3};

/// Trait for XPBD constraints.
///
/// XPBD constraints accumulate Lagrange multipliers (lambda) across solver
/// iterations within each substep. The `project` method takes `&mut self`
/// so that implementations can update their internal lambda values.
pub trait Constraint: Send + Sync {
    /// Project the constraint using the XPBD update rule.
    ///
    /// Computes the position correction Δx = -α̃⁻¹ · ∇C · Δλ and
    /// accumulates the Lagrange multiplier: λ += Δλ.
    fn project(&mut self, particles: &mut ParticleSystem, dt: Real);

    /// Compute constraint energy C²/(2·compliance) for diagnostics.
    fn compute_energy(&self, particles: &ParticleSystem) -> Real;

    /// Reset accumulated lambda (called at the start of each substep).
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
    /// Projects the distance constraint using XPBD.
    ///
    /// The constraint function is:
    ///   C(x) = |x_a - x_b| - rest_length
    ///
    /// The position correction is:
    ///   Δx = -α̃⁻¹ · ∇C · Δλ
    ///
    /// where α̃ = α/dt² (scaled compliance) and
    ///   Δλ = (-C - α̃·λ) / (∇Cᵀ·M⁻¹·∇C + α̃)
    fn project(&mut self, particles: &mut ParticleSystem, dt: Real) {
        let ia = self.particle_a;
        let ib = self.particle_b;
        let w_a = particles.inv_masses[ia];
        let w_b = particles.inv_masses[ib];
        let w_sum = w_a + w_b;
        if w_sum == 0.0 {
            return;
        }

        let diff = particles.positions[ia] - particles.positions[ib];
        let dist_sq = diff.norm_squared();
        if dist_sq < 1e-24 {
            return;
        }
        let dist = dist_sq.sqrt();

        let c = dist - self.rest_length;
        let alpha_tilde = self.compliance / (dt * dt);

        // grad_C for a = n, for b = -n, where n = diff/dist
        // ∇Cᵀ · M⁻¹ · ∇C = w_a + w_b (since |n|=1)
        let d_lambda = -(c + alpha_tilde * self.lambda) / (w_sum + alpha_tilde);

        let n = diff / dist;
        particles.positions[ia] += n * (w_a * d_lambda);
        particles.positions[ib] -= n * (w_b * d_lambda);

        self.lambda += d_lambda;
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
    /// Projects the bending (dihedral angle) constraint using XPBD.
    ///
    /// The constraint function is:
    ///   C(x) = θ(x) - θ_rest
    ///
    /// where θ is the dihedral angle between the two triangles sharing
    /// edge (p0, p1), with opposing vertices p2 and p3.
    ///
    /// Gradients are computed via central finite differences for robustness.
    #[allow(clippy::needless_range_loop)]
    fn project(&mut self, particles: &mut ParticleSystem, dt: Real) {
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

        self.lambda += d_lambda;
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
    /// Projects the tetrahedral volume constraint using XPBD.
    ///
    /// The constraint function is:
    ///   C(x) = V(x) - V_rest
    ///
    /// where V = (1/6)·(p1-p0)×(p2-p0)·(p3-p0) is the signed tet volume.
    fn project(&mut self, particles: &mut ParticleSystem, dt: Real) {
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

        // Gradients of signed tet_volume w.r.t. each vertex:
        //   V = (1/6) · (p1 - p0) × (p2 - p0) · (p3 - p0)
        // By cyclic permutation of the scalar triple product and translation invariance:
        //   ∂V/∂p1 = (1/6) · (p2 - p0) × (p3 - p0)
        //   ∂V/∂p2 = (1/6) · (p3 - p0) × (p1 - p0)
        //   ∂V/∂p3 = (1/6) · (p1 - p0) × (p2 - p0)
        //   ∂V/∂p0 = -(∂V/∂p1 + ∂V/∂p2 + ∂V/∂p3)
        let grad1 = (p2 - p0).cross(&(p3 - p0)) / 6.0;
        let grad2 = (p3 - p0).cross(&(p1 - p0)) / 6.0;
        let grad3 = (p1 - p0).cross(&(p2 - p0)) / 6.0;
        let grad0 = -grad1 - grad2 - grad3;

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

        self.lambda += d_lambda;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::particle::ParticleSystem;
    use crate::types::Vec3;

    fn two_particle_system(a: Vec3, b: Vec3) -> ParticleSystem {
        let mut ps = ParticleSystem::new();
        ps.add_particle(a, Vec3::zeros(), 1.0);
        ps.add_particle(b, Vec3::zeros(), 1.0);
        ps
    }

    #[test]
    fn test_distance_constraint_moves_particles() {
        let mut ps = two_particle_system(Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0));
        let mut c = DistanceConstraint::new(0, 1, 1.0, 0.0001);
        let dt = 1.0 / 60.0;

        let initial_dist = (ps.positions[0] - ps.positions[1]).norm();
        assert!((initial_dist - 2.0).abs() < 1e-10);

        for _ in 0..10 {
            c.project(&mut ps, dt);
        }

        let final_dist = (ps.positions[0] - ps.positions[1]).norm();
        assert!(
            (final_dist - 1.0).abs() < (initial_dist - 1.0).abs(),
            "Constraint should move particles closer to rest length"
        );
    }

    #[test]
    fn test_lambda_accumulates_across_iterations() {
        // Create 3 particles with 2 competing constraints to force multi-iteration convergence
        let mut ps = ParticleSystem::new();
        ps.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 0.0); // fixed
        ps.add_particle(Vec3::new(1.5, 0.0, 0.0), Vec3::zeros(), 1.0);
        ps.add_particle(Vec3::new(3.0, 0.0, 0.0), Vec3::zeros(), 1.0);

        let mut c1 = DistanceConstraint::new(0, 1, 1.0, 0.001);
        let mut c2 = DistanceConstraint::new(1, 2, 1.0, 0.001);
        let dt = 1.0 / 60.0;

        assert!(c1.lambda.abs() < 1e-15, "lambda should start at 0");

        // Iteration 1
        c1.project(&mut ps, dt);
        c2.project(&mut ps, dt);
        let lambda1_iter1 = c1.lambda;
        assert!(
            lambda1_iter1.abs() > 1e-10,
            "lambda should be non-zero after first projection: {lambda1_iter1}"
        );

        // Iteration 2 — projecting c2 disturbs c1, so c1 should accumulate more
        c1.project(&mut ps, dt);
        c2.project(&mut ps, dt);
        let lambda1_iter2 = c1.lambda;
        assert!(
            lambda1_iter2.abs() > lambda1_iter1.abs(),
            "lambda should accumulate: |{lambda1_iter2}| > |{lambda1_iter1}|"
        );
    }

    #[test]
    fn test_lambda_reset() {
        let mut ps = two_particle_system(Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0));
        let mut c = DistanceConstraint::new(0, 1, 1.0, 0.001);
        let dt = 1.0 / 60.0;

        c.project(&mut ps, dt);
        assert!(c.lambda.abs() > 1e-10);

        c.reset_lambda();
        assert!(c.lambda.abs() < 1e-15, "lambda should be 0 after reset");
    }

    #[test]
    fn test_xpbd_converges_faster_with_compliance() {
        let dt = 1.0 / 60.0;
        let iters = 5;

        let mut ps_stiff = two_particle_system(Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0));
        let mut c_stiff = DistanceConstraint::new(0, 1, 1.0, 1e-6);
        for _ in 0..iters {
            c_stiff.project(&mut ps_stiff, dt);
        }
        let err_stiff = ((ps_stiff.positions[0] - ps_stiff.positions[1]).norm() - 1.0).abs();

        let mut ps_comp = two_particle_system(Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0));
        let mut c_comp = DistanceConstraint::new(0, 1, 1.0, 0.1);
        for _ in 0..iters {
            c_comp.project(&mut ps_comp, dt);
        }
        let err_comp = ((ps_comp.positions[0] - ps_comp.positions[1]).norm() - 1.0).abs();

        assert!(
            err_stiff < err_comp,
            "Stiffer constraint should converge more: err_stiff={err_stiff}, err_comp={err_comp}"
        );
    }

    #[test]
    fn test_zero_distance_particles_singularity() {
        let mut ps = two_particle_system(Vec3::new(1.0, 1.0, 1.0), Vec3::new(1.0, 1.0, 1.0));
        let mut c = DistanceConstraint::new(0, 1, 1.0, 0.001);
        c.project(&mut ps, 1.0 / 60.0);
        assert!(!ps.positions[0].x.is_nan());
        assert!(!ps.positions[1].x.is_nan());
    }

    #[test]
    fn test_zero_mass_particles_fixed() {
        let mut ps = ParticleSystem::new();
        ps.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 0.0);
        ps.add_particle(Vec3::new(2.0, 0.0, 0.0), Vec3::zeros(), 1.0);
        let mut c = DistanceConstraint::new(0, 1, 1.0, 0.0001);
        let dt = 1.0 / 60.0;

        let a_initial = ps.positions[0];
        for _ in 0..10 {
            c.project(&mut ps, dt);
        }

        assert!(
            (ps.positions[0] - a_initial).norm() < 1e-15,
            "Fixed particle should not move"
        );
        assert!(
            (ps.positions[1].x - 2.0).abs() > 1e-10,
            "Free particle should move towards rest length"
        );
    }

    #[test]
    fn test_both_zero_mass_no_movement() {
        let mut ps = ParticleSystem::new();
        ps.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 0.0);
        ps.add_particle(Vec3::new(2.0, 0.0, 0.0), Vec3::zeros(), 0.0);
        let mut c = DistanceConstraint::new(0, 1, 1.0, 0.001);
        let a_initial = ps.positions[0];
        let b_initial = ps.positions[1];
        c.project(&mut ps, 1.0 / 60.0);
        assert!((ps.positions[0] - a_initial).norm() < 1e-15);
        assert!((ps.positions[1] - b_initial).norm() < 1e-15);
    }

    #[test]
    fn test_energy_bounded() {
        use crate::collision::Collider;
        use crate::solver::XPBDSolver;
        use crate::types::SimConfig;

        let mut ps = ParticleSystem::new();
        ps.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 0.0);
        ps.add_particle(Vec3::new(1.5, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 1.0);

        let mut constraints: Vec<Box<dyn Constraint>> =
            vec![Box::new(DistanceConstraint::new(0, 1, 1.0, 0.001))];
        let config = SimConfig {
            dt: 1.0 / 60.0,
            substeps: 1,
            gravity: Vec3::zeros(),
            num_solver_iterations: 10,
            damping: 0.99, // light damping to test energy doesn't explode
        };
        let colliders: Vec<Collider> = vec![];

        for _ in 0..200 {
            XPBDSolver::step(&mut ps, &mut constraints, &colliders, &config);
        }

        // With damping, kinetic energy should decrease over time, not explode
        let final_ke = 0.5 * ps.velocities[1].norm_squared();
        assert!(
            final_ke < 100.0,
            "Energy should not explode: final_ke={final_ke}"
        );
        assert!(!ps.positions[1].x.is_nan(), "No NaN in positions");
    }

    #[test]
    fn test_pure_ballistic_no_constraints() {
        use crate::collision::Collider;
        use crate::solver::XPBDSolver;
        use crate::types::SimConfig;

        let mut ps = ParticleSystem::new();
        ps.add_particle(Vec3::new(0.0, 10.0, 0.0), Vec3::zeros(), 1.0);

        let mut constraints: Vec<Box<dyn Constraint>> = vec![];
        let colliders: Vec<Collider> = vec![];
        let config = SimConfig {
            dt: 1.0 / 60.0,
            substeps: 1,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            num_solver_iterations: 10,
            damping: 1.0,
        };

        XPBDSolver::step(&mut ps, &mut constraints, &colliders, &config);
        assert!(
            ps.positions[0].y < 10.0,
            "Particle should fall under gravity"
        );
        assert!(!ps.positions[0].y.is_nan());
    }

    #[test]
    fn test_single_particle_system() {
        use crate::collision::Collider;
        use crate::solver::XPBDSolver;
        use crate::types::SimConfig;

        let mut ps = ParticleSystem::new();
        ps.add_particle(Vec3::new(0.0, 5.0, 0.0), Vec3::zeros(), 1.0);

        let mut constraints: Vec<Box<dyn Constraint>> = vec![];
        let colliders: Vec<Collider> = vec![];
        let config = SimConfig::default();

        for _ in 0..10 {
            XPBDSolver::step(&mut ps, &mut constraints, &colliders, &config);
        }
        assert!(!ps.positions[0].y.is_nan());
    }

    #[test]
    fn test_collision_ground_plane() {
        use crate::collision::Collider;
        use crate::solver::XPBDSolver;
        use crate::types::SimConfig;

        let mut ps = ParticleSystem::new();
        ps.add_particle(Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.0, -10.0, 0.0), 1.0);

        let mut constraints: Vec<Box<dyn Constraint>> = vec![];
        let colliders = vec![Collider::Plane {
            normal: Vec3::new(0.0, 1.0, 0.0),
            offset: 0.0,
        }];
        let config = SimConfig {
            dt: 1.0 / 60.0,
            substeps: 4,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            num_solver_iterations: 10,
            damping: 0.99,
        };

        for _ in 0..120 {
            XPBDSolver::step(&mut ps, &mut constraints, &colliders, &config);
        }

        assert!(
            ps.positions[0].y >= -1e-6,
            "Particle should stay above ground: y={}",
            ps.positions[0].y
        );
    }

    #[test]
    fn test_volume_constraint_compressed_tet() {
        let mut ps = ParticleSystem::new();
        ps.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 1.0);
        ps.add_particle(Vec3::new(1.0, 0.0, 0.0), Vec3::zeros(), 1.0);
        ps.add_particle(Vec3::new(0.0, 1.0, 0.0), Vec3::zeros(), 1.0);
        ps.add_particle(Vec3::new(0.0, 0.0, 1.0), Vec3::zeros(), 1.0);

        let rest_vol = crate::math_utils::tet_volume(
            ps.positions[0],
            ps.positions[1],
            ps.positions[2],
            ps.positions[3],
        );
        let mut c = VolumeConstraint::new([0, 1, 2, 3], rest_vol, 1e-6);

        // Compress the tet
        ps.positions[3] = Vec3::new(0.0, 0.0, 0.5);
        let initial_vol = crate::math_utils::tet_volume(
            ps.positions[0],
            ps.positions[1],
            ps.positions[2],
            ps.positions[3],
        );
        let initial_err = (initial_vol - rest_vol).abs();

        let dt = 1.0 / 60.0;
        for _ in 0..20 {
            c.project(&mut ps, dt);
        }

        let final_vol = crate::math_utils::tet_volume(
            ps.positions[0],
            ps.positions[1],
            ps.positions[2],
            ps.positions[3],
        );
        let final_err = (final_vol - rest_vol).abs();

        // Lambda should be non-zero (accumulated)
        assert!(c.lambda.abs() > 1e-15, "Lambda should be accumulated");
        assert!(
            final_vol > initial_vol,
            "Compressed tet should expand: initial_vol={initial_vol}, final_vol={final_vol}"
        );
        assert!(
            final_err < initial_err * 0.1,
            "Volume should converge toward rest_vol={rest_vol}: initial_err={initial_err}, final_err={final_err}"
        );

        // Positions should not be NaN
        for p in &ps.positions {
            assert!(!p.x.is_nan() && !p.y.is_nan() && !p.z.is_nan());
        }
    }

    #[test]
    fn test_volume_constraint_gradient_matches_finite_diff() {
        // Asymmetric tetrahedron to catch any sign or vertex-permutation errors
        let pts = [
            Vec3::new(0.1, 0.2, 0.3),
            Vec3::new(1.3, 0.4, -0.2),
            Vec3::new(0.0, 1.5, 0.6),
            Vec3::new(0.4, -0.3, 1.7),
        ];
        let [p0, p1, p2, p3] = pts;

        let grad1 = (p2 - p0).cross(&(p3 - p0)) / 6.0;
        let grad2 = (p3 - p0).cross(&(p1 - p0)) / 6.0;
        let grad3 = (p1 - p0).cross(&(p2 - p0)) / 6.0;
        let grad0 = -grad1 - grad2 - grad3;
        let analytic = [grad0, grad1, grad2, grad3];

        let eps = 1e-7;
        for v in 0..4 {
            for axis in 0..3 {
                let mut plus = pts;
                let mut minus = pts;
                plus[v][axis] += eps;
                minus[v][axis] -= eps;
                let v_plus = crate::math_utils::tet_volume(plus[0], plus[1], plus[2], plus[3]);
                let v_minus = crate::math_utils::tet_volume(minus[0], minus[1], minus[2], minus[3]);
                let fd = (v_plus - v_minus) / (2.0 * eps);
                let err = (analytic[v][axis] - fd).abs();
                assert!(
                    err < 1e-9,
                    "Volume gradient mismatch at vertex {v} axis {axis}: analytic={}, fd={fd}",
                    analytic[v][axis]
                );
            }
        }

        // Verify a single projection with one free vertex moves along +grad for a compressed tet
        let rest_vol = crate::math_utils::tet_volume(p0, p1, p2, p3);
        let mut ps = ParticleSystem::new();
        for (i, &p) in pts.iter().enumerate() {
            let mass = if i == 3 { 1.0 } else { 0.0 };
            ps.add_particle(p, Vec3::zeros(), mass);
        }
        ps.positions[3] -= grad3.normalize() * 0.05;
        let before_vol = crate::math_utils::tet_volume(
            ps.positions[0],
            ps.positions[1],
            ps.positions[2],
            ps.positions[3],
        );
        assert!(before_vol < rest_vol);

        let mut c = VolumeConstraint::new([0, 1, 2, 3], rest_vol, 0.0);
        c.project(&mut ps, 1.0 / 60.0);
        let after_vol = crate::math_utils::tet_volume(
            ps.positions[0],
            ps.positions[1],
            ps.positions[2],
            ps.positions[3],
        );
        assert!(
            (after_vol - rest_vol).abs() < (before_vol - rest_vol).abs(),
            "Single projection should move volume closer to rest_vol: before={before_vol}, after={after_vol}, rest={rest_vol}"
        );
    }
}
