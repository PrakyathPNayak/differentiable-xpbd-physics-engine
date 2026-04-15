use xpbd_core::constraint::{Constraint, DistanceConstraint};
use xpbd_core::particle::ParticleSystem;
use xpbd_core::types::Vec3;

/// Generate an NxN cloth grid on the XY plane.
pub fn cloth_grid(n: usize) -> (ParticleSystem, Vec<Box<dyn Constraint>>) {
    let mut ps = ParticleSystem::new();
    let spacing = 1.0 / n as f64;

    for j in 0..n {
        for i in 0..n {
            let x = i as f64 * spacing;
            let y = 2.0; // start height
            let z = j as f64 * spacing;
            ps.add_particle(Vec3::new(x, y, z), Vec3::zeros(), 1.0);
        }
    }

    let mut constraints: Vec<Box<dyn Constraint>> = Vec::new();

    // Horizontal constraints
    for j in 0..n {
        for i in 0..(n - 1) {
            let a = j * n + i;
            let b = j * n + i + 1;
            constraints.push(Box::new(DistanceConstraint::from_particles(a, b, &ps, 0.0)));
        }
    }

    // Vertical constraints
    for j in 0..(n - 1) {
        for i in 0..n {
            let a = j * n + i;
            let b = (j + 1) * n + i;
            constraints.push(Box::new(DistanceConstraint::from_particles(a, b, &ps, 0.0)));
        }
    }

    (ps, constraints)
}

/// Generate a chain (rope) of n particles.
pub fn rope(n: usize) -> (ParticleSystem, Vec<Box<dyn Constraint>>) {
    let mut ps = ParticleSystem::new();
    let spacing = 0.1;

    for i in 0..n {
        let mass = if i == 0 { 0.0 } else { 1.0 }; // first particle is fixed
        ps.add_particle(Vec3::new(i as f64 * spacing, 2.0, 0.0), Vec3::zeros(), mass);
    }

    let mut constraints: Vec<Box<dyn Constraint>> = Vec::new();
    for i in 0..(n - 1) {
        constraints.push(Box::new(DistanceConstraint::from_particles(
            i,
            i + 1,
            &ps,
            0.0,
        )));
    }

    (ps, constraints)
}
