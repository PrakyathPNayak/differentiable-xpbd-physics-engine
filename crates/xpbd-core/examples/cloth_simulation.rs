//! Cloth simulation: grid of particles with distance and bending constraints.
//!
//! Demonstrates a 2D cloth dropped onto a ground plane.
//!
//! Run: `cargo run --example cloth_simulation`

use xpbd_core::collision::Collider;
use xpbd_core::constraint::{BendingConstraint, Constraint, DistanceConstraint};
use xpbd_core::particle::ParticleSystem;
use xpbd_core::solver::XPBDSolver;
use xpbd_core::types::{SimConfig, Vec3};

fn main() {
    let n = 10; // 10x10 grid
    let spacing = 0.1;

    // Create particle grid on the XZ plane at height 2.0
    let mut particles = ParticleSystem::new();
    for j in 0..n {
        for i in 0..n {
            let x = i as f64 * spacing;
            let y = 2.0;
            let z = j as f64 * spacing;
            let mass = if j == 0 && (i == 0 || i == n - 1) {
                0.0 // pin top corners
            } else {
                1.0
            };
            particles.add_particle(Vec3::new(x, y, z), Vec3::zeros(), mass);
        }
    }

    let mut constraints: Vec<Box<dyn Constraint>> = Vec::new();

    // Structural constraints (horizontal + vertical)
    for j in 0..n {
        for i in 0..(n - 1) {
            let a = j * n + i;
            let b = j * n + i + 1;
            constraints.push(Box::new(DistanceConstraint::from_particles(
                a, b, &particles, 0.0, // zero compliance = rigid
            )));
        }
    }
    for j in 0..(n - 1) {
        for i in 0..n {
            let a = j * n + i;
            let b = (j + 1) * n + i;
            constraints.push(Box::new(DistanceConstraint::from_particles(
                a, b, &particles, 0.0,
            )));
        }
    }

    // Bending constraints across interior edges of the triangulated grid
    // (each quad split along the diagonal from (i, j) to (i+1, j+1)).
    // Horizontal interior edges: edge (i,j)-(i+1,j), opposing (i,j-1) and (i+1,j+1)
    for j in 1..(n - 1) {
        for i in 0..(n - 1) {
            let p0 = j * n + i;
            let p1 = j * n + i + 1;
            let p2 = (j - 1) * n + i;
            let p3 = (j + 1) * n + i + 1;
            constraints.push(Box::new(BendingConstraint::from_particles(
                [p0, p1, p2, p3],
                &particles,
                0.01, // bending compliance (softer than structural)
            )));
        }
    }
    // Vertical interior edges: edge (i,j)-(i,j+1), opposing (i-1,j) and (i+1,j+1)
    for j in 0..(n - 1) {
        for i in 1..(n - 1) {
            let p0 = j * n + i;
            let p1 = (j + 1) * n + i;
            let p2 = j * n + i - 1;
            let p3 = (j + 1) * n + i + 1;
            constraints.push(Box::new(BendingConstraint::from_particles(
                [p0, p1, p2, p3],
                &particles,
                0.01,
            )));
        }
    }
    // Diagonal interior edges: edge (i,j)-(i+1,j+1), opposing (i+1,j) and (i,j+1)
    for j in 0..(n - 1) {
        for i in 0..(n - 1) {
            let p0 = j * n + i;
            let p1 = (j + 1) * n + i + 1;
            let p2 = j * n + i + 1;
            let p3 = (j + 1) * n + i;
            constraints.push(Box::new(BendingConstraint::from_particles(
                [p0, p1, p2, p3],
                &particles,
                0.01,
            )));
        }
    }

    let config = SimConfig {
        dt: 1.0 / 60.0,
        substeps: 4,
        gravity: Vec3::new(0.0, -9.81, 0.0),
        num_solver_iterations: 10,
        damping: 0.98,
    };

    let colliders = vec![Collider::Plane {
        normal: Vec3::new(0.0, 1.0, 0.0),
        offset: 0.0,
    }];

    println!("Cloth Simulation ({n}x{n} grid)");
    println!("================================");
    println!(
        "Particles: {}, Constraints: {}",
        particles.len(),
        constraints.len()
    );
    println!("Pinned corners: (0,0) and ({},0)", n - 1);
    println!();

    for frame in 0..300 {
        XPBDSolver::step(&mut particles, &mut constraints, &colliders, &config);

        if frame % 60 == 0 {
            // Print center particle position
            let center = (n / 2) * n + (n / 2);
            let bottom_center = (n - 1) * n + (n / 2);
            println!(
                "Frame {frame:4}: center=({:.3}, {:.3}, {:.3})  bottom=({:.3}, {:.3}, {:.3})",
                particles.positions[center].x,
                particles.positions[center].y,
                particles.positions[center].z,
                particles.positions[bottom_center].x,
                particles.positions[bottom_center].y,
                particles.positions[bottom_center].z,
            );
        }
    }
}
