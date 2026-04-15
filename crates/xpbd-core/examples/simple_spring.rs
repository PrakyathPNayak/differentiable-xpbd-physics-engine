//! Simple spring: two particles connected by a distance constraint.
//!
//! Demonstrates the core XPBD simulation loop with a single constraint.
//!
//! Run: `cargo run --example simple_spring`

use xpbd_core::collision::Collider;
use xpbd_core::constraint::{Constraint, DistanceConstraint};
use xpbd_core::particle::ParticleSystem;
use xpbd_core::solver::XPBDSolver;
use xpbd_core::types::{SimConfig, Vec3};

fn main() {
    // Create two particles: A (fixed) and B (free, displaced from rest length)
    let mut particles = ParticleSystem::new();
    let _a = particles.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 0.0); // fixed
    let _b = particles.add_particle(Vec3::new(2.0, 0.0, 0.0), Vec3::zeros(), 1.0); // free

    // Distance constraint with rest length 1.0 and small compliance (stiff spring)
    let mut constraints: Vec<Box<dyn Constraint>> = vec![Box::new(DistanceConstraint::new(
        0, 1, 1.0,   // rest length
        0.001, // compliance (inverse stiffness)
    ))];

    let config = SimConfig {
        dt: 1.0 / 60.0,
        substeps: 4,
        gravity: Vec3::new(0.0, -9.81, 0.0),
        num_solver_iterations: 10,
        damping: 0.99,
    };

    let colliders = vec![Collider::Plane {
        normal: Vec3::new(0.0, 1.0, 0.0),
        offset: 0.0,
    }];

    println!("Simple Spring Simulation");
    println!("========================");
    println!(
        "Particle B starts at {:?}, rest length = 1.0",
        particles.positions[1]
    );
    println!();

    for frame in 0..120 {
        XPBDSolver::step(&mut particles, &mut constraints, &colliders, &config);

        if frame % 20 == 0 {
            let dist = (particles.positions[0] - particles.positions[1]).norm();
            println!(
                "Frame {frame:4}: B = ({:7.4}, {:7.4}, {:7.4})  dist = {dist:.4}",
                particles.positions[1].x, particles.positions[1].y, particles.positions[1].z,
            );
        }
    }
}
