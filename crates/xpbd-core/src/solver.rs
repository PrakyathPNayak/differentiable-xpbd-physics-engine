use crate::collision::{resolve_collisions, Collider};
use crate::constraint::Constraint;
use crate::particle::ParticleSystem;
use crate::types::SimConfig;

pub struct XPBDSolver;

impl XPBDSolver {
    pub fn step(
        particles: &mut ParticleSystem,
        constraints: &mut [Box<dyn Constraint>],
        colliders: &[Collider],
        config: &SimConfig,
    ) {
        let sub_dt = config.dt / config.substeps as f64;

        // Apply gravity as external force
        for i in 0..particles.len() {
            particles.external_forces[i] = config.gravity / particles.inv_masses[i].max(1e-20);
            // F = m*g, but we store force, and apply_external_forces does F * inv_mass * dt = g*dt
            // Actually let's just store gravity * mass: F = m*g
            // apply_external_forces does: v += F * inv_mass * dt = g * dt. Good.
            // But for inv_mass == 0 (static), it won't apply. Also we need F = m * g = g / inv_mass.
            // Simpler: just set external_forces to gravity directly and adjust apply_external_forces.
        }
        // Actually, let's set external force = gravity (acceleration) and modify apply to treat it as acceleration.
        for i in 0..particles.len() {
            particles.external_forces[i] = config.gravity;
        }

        for _ in 0..config.substeps {
            // Apply external forces (as acceleration: v += a * dt)
            for i in 0..particles.len() {
                if particles.inv_masses[i] > 0.0 {
                    particles.velocities[i] += particles.external_forces[i] * sub_dt;
                }
            }

            // Predict positions
            particles.predict_positions(sub_dt);

            // Reset lambdas
            for c in constraints.iter_mut() {
                c.reset_lambda();
            }

            // Solver iterations
            for _ in 0..config.num_solver_iterations {
                for c in constraints.iter() {
                    c.project(particles, sub_dt);
                }
            }

            // Collision
            resolve_collisions(particles, colliders);

            // Update velocities
            particles.update_velocities(sub_dt);
        }

        // Damping
        particles.apply_damping(config.damping);
    }
}
