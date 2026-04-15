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
        let sub_dt = config.dt / config.substeps as f64;

        // Treat gravity as acceleration: external_forces stores acceleration directly.
        // In the substep loop, velocity is updated as v += a * dt (not F * inv_mass * dt).
        for i in 0..particles.len() {
            particles.external_forces[i] = config.gravity;
        }

        for _ in 0..config.substeps {
            // Apply external forces as acceleration: v += a * dt
            for i in 0..particles.len() {
                if particles.inv_masses[i] > 0.0 {
                    particles.velocities[i] += particles.external_forces[i] * sub_dt;
                }
            }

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
