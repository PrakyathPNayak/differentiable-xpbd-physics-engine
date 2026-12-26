use crate::collision::{resolve_collisions, Collider};
use crate::constraint::Constraint;
use crate::particle::ParticleSystem;
use crate::types::SimConfig;

/// Main XPBD simulation driver.
///
/// Implements the substep loop: predict → reset λ → project → collide → update velocities.
pub struct XPBDSolver;

impl XPBDSolver {
    /// Advance the simulation by one frame (dt) split into `config.substeps` substeps.
    pub fn step(
        particles: &mut ParticleSystem,
        constraints: &mut [Box<dyn Constraint>],
        colliders: &[Collider],
        config: &SimConfig,
    ) {
        if config.substeps == 0 || config.dt <= 0.0 || !config.dt.is_finite() {
            return;
        }
        let sub_dt = config.dt / config.substeps as f64;

        // Treat gravity as acceleration: external_forces stores acceleration directly.
        // In the substep loop, apply_external_forces updates v += a * dt.
        for i in 0..particles.len() {
            particles.external_forces[i] = config.gravity;
        }

        for _ in 0..config.substeps {
            // Apply external forces as acceleration: v += a * dt
            particles.apply_external_forces(sub_dt);

            // Predict positions: x_prev = x; x += v * dt
            particles.predict_positions(sub_dt);

            // Reset Lagrange multipliers at the start of each substep
            for c in constraints.iter_mut() {
                c.reset_lambda();
            }

            // Solver iterations: project constraints with lambda accumulation
            for _ in 0..config.num_solver_iterations {
                for c in constraints.iter_mut() {
                    c.project(particles, sub_dt);
                }
            }

            // Resolve collisions (position-level)
            resolve_collisions(particles, colliders);

            // Update velocities from position deltas: v = (x - x_prev) / dt
            particles.update_velocities(sub_dt);
        }

        // Global velocity damping
        particles.apply_damping(config.damping);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Vec3;

    #[test]
    fn test_step_guards_zero_substeps_and_zero_dt() {
        let mut ps = ParticleSystem::new();
        ps.add_particle(Vec3::new(0.0, 5.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 1.0);
        let mut constraints: Vec<Box<dyn Constraint>> = Vec::new();
        let colliders: Vec<Collider> = Vec::new();

        let zero_substeps = SimConfig {
            substeps: 0,
            ..SimConfig::default()
        };
        XPBDSolver::step(&mut ps, &mut constraints, &colliders, &zero_substeps);
        assert_eq!(ps.positions[0], Vec3::new(0.0, 5.0, 0.0));
        assert_eq!(ps.velocities[0], Vec3::new(1.0, 0.0, 0.0));

        let zero_dt = SimConfig {
            dt: 0.0,
            ..SimConfig::default()
        };
        XPBDSolver::step(&mut ps, &mut constraints, &colliders, &zero_dt);
        assert_eq!(ps.positions[0], Vec3::new(0.0, 5.0, 0.0));
        assert_eq!(ps.velocities[0], Vec3::new(1.0, 0.0, 0.0));
    }
}
