use xpbd_core::collision::Collider;
use xpbd_core::constraint::{Constraint, DistanceConstraint, VolumeConstraint};
use xpbd_core::math_utils::tet_volume;
use xpbd_core::particle::ParticleSystem;
use xpbd_core::solver::XPBDSolver;
use xpbd_core::types::{SimConfig, Vec3};

#[test]
fn test_distance_constraint_moves_particles() {
    let mut ps = ParticleSystem::new();
    ps.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 1.0);
    ps.add_particle(Vec3::new(2.0, 0.0, 0.0), Vec3::zeros(), 1.0);

    let rest_length = 1.0;
    let mut constraint = DistanceConstraint::new(0, 1, rest_length, 0.0);
    let dt = 1.0 / 60.0;

    for _ in 0..50 {
        constraint.reset_lambda();
        constraint.project(&mut ps, dt);
    }

    let dist = (ps.positions[0] - ps.positions[1]).norm();
    assert!(
        (dist - rest_length).abs() < 0.01,
        "Distance should converge to rest length: got {dist}, expected {rest_length}"
    );
}

#[test]
fn test_particle_under_gravity_falls() {
    let mut ps = ParticleSystem::new();
    ps.add_particle(Vec3::new(0.0, 10.0, 0.0), Vec3::zeros(), 1.0);

    let config = SimConfig {
        dt: 1.0 / 60.0,
        substeps: 1,
        gravity: Vec3::new(0.0, -9.81, 0.0),
        num_solver_iterations: 1,
        damping: 1.0, // no damping
    };

    let mut constraints: Vec<Box<dyn Constraint>> = Vec::new();
    let colliders: Vec<Collider> = Vec::new();

    let initial_y = ps.positions[0].y;

    for _ in 0..60 {
        XPBDSolver::step(&mut ps, &mut constraints, &colliders, &config);
    }

    assert!(
        ps.positions[0].y < initial_y,
        "Particle should have fallen: y={}, initial={}",
        ps.positions[0].y,
        initial_y
    );
}

#[test]
fn test_particle_collision_with_plane() {
    let mut ps = ParticleSystem::new();
    ps.add_particle(Vec3::new(0.0, 1.0, 0.0), Vec3::zeros(), 1.0);

    let config = SimConfig {
        dt: 1.0 / 60.0,
        substeps: 1,
        gravity: Vec3::new(0.0, -9.81, 0.0),
        num_solver_iterations: 1,
        damping: 0.99,
    };

    let mut constraints: Vec<Box<dyn Constraint>> = Vec::new();
    let colliders = vec![Collider::Plane {
        normal: Vec3::new(0.0, 1.0, 0.0),
        offset: 0.0,
    }];

    for _ in 0..300 {
        XPBDSolver::step(&mut ps, &mut constraints, &colliders, &config);
    }

    assert!(
        ps.positions[0].y >= -0.01,
        "Particle should not go below plane: y={}",
        ps.positions[0].y
    );
}

#[test]
fn test_energy_conservation() {
    // No damping, no collision, particle on a spring (distance constraint)
    let mut ps = ParticleSystem::new();
    // Fixed particle at origin
    ps.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 0.0);
    // Moving particle displaced
    ps.add_particle(Vec3::new(2.0, 0.0, 0.0), Vec3::zeros(), 1.0);

    let rest_length = 1.0;
    let compliance = 0.001;
    let mut constraints: Vec<Box<dyn Constraint>> = vec![Box::new(DistanceConstraint::new(
        0,
        1,
        rest_length,
        compliance,
    ))];
    let colliders: Vec<Collider> = Vec::new();

    let config = SimConfig {
        dt: 1.0 / 60.0,
        substeps: 4,
        gravity: Vec3::zeros(),
        num_solver_iterations: 10,
        damping: 1.0, // no damping
    };

    // Compute initial energy
    let compute_energy = |ps: &ParticleSystem, constraints: &[Box<dyn Constraint>]| -> f64 {
        let mut ke = 0.0;
        for i in 0..ps.len() {
            if ps.inv_masses[i] > 0.0 {
                let mass = 1.0 / ps.inv_masses[i];
                ke += 0.5 * mass * ps.velocities[i].norm_squared();
            }
        }
        let pe: f64 = constraints.iter().map(|c| c.compute_energy(ps)).sum();
        ke + pe
    };

    let initial_energy = compute_energy(&ps, &constraints);

    for _ in 0..100 {
        XPBDSolver::step(&mut ps, &mut constraints, &colliders, &config);
    }

    let final_energy = compute_energy(&ps, &constraints);

    // XPBD uses implicit position-based integration, which is numerically
    // dissipative (energy may decay toward zero) but should never blow up
    // above the initial energy.
    assert!(
        final_energy.is_finite() && final_energy >= 0.0,
        "Energy must be finite and non-negative: initial={initial_energy}, final={final_energy}"
    );
    assert!(
        final_energy <= initial_energy * 1.01,
        "Energy grew unexpectedly: initial={initial_energy}, final={final_energy}"
    );
}

#[test]
fn test_cloth_no_nan() {
    let mut ps = ParticleSystem::new();
    let n = 10;
    let spacing = 0.1;

    for j in 0..n {
        for i in 0..n {
            let x = i as f64 * spacing;
            let y = 2.0;
            let z = j as f64 * spacing;
            ps.add_particle(Vec3::new(x, y, z), Vec3::zeros(), 1.0);
        }
    }

    let mut constraints: Vec<Box<dyn Constraint>> = Vec::new();

    // Horizontal
    for j in 0..n {
        for i in 0..(n - 1) {
            let a = j * n + i;
            let b = j * n + i + 1;
            constraints.push(Box::new(DistanceConstraint::from_particles(a, b, &ps, 0.0)));
        }
    }

    // Vertical
    for j in 0..(n - 1) {
        for i in 0..n {
            let a = j * n + i;
            let b = (j + 1) * n + i;
            constraints.push(Box::new(DistanceConstraint::from_particles(a, b, &ps, 0.0)));
        }
    }

    let colliders = vec![Collider::Plane {
        normal: Vec3::new(0.0, 1.0, 0.0),
        offset: 0.0,
    }];

    let config = SimConfig {
        dt: 1.0 / 60.0,
        substeps: 1,
        gravity: Vec3::new(0.0, -9.81, 0.0),
        num_solver_iterations: 10,
        damping: 0.99,
    };

    for _ in 0..100 {
        XPBDSolver::step(&mut ps, &mut constraints, &colliders, &config);
    }

    for (i, pos) in ps.positions.iter().enumerate() {
        assert!(
            !pos.x.is_nan() && !pos.y.is_nan() && !pos.z.is_nan(),
            "NaN detected at particle {i}: {pos:?}"
        );
    }
}

#[test]
fn test_volume_constraint_compressed_tet() {
    let mut ps = ParticleSystem::new();
    ps.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 1.0);
    ps.add_particle(Vec3::new(1.0, 0.0, 0.0), Vec3::zeros(), 1.0);
    ps.add_particle(Vec3::new(0.0, 1.0, 0.0), Vec3::zeros(), 1.0);
    ps.add_particle(Vec3::new(0.0, 0.0, 1.0), Vec3::zeros(), 1.0);

    let rest_vol = tet_volume(
        ps.positions[0],
        ps.positions[1],
        ps.positions[2],
        ps.positions[3],
    );
    let mut constraints: Vec<Box<dyn Constraint>> = vec![Box::new(VolumeConstraint::new(
        [0, 1, 2, 3],
        rest_vol,
        1e-6,
    ))];

    // Compress the tetrahedron to half its rest volume
    ps.positions[3] = Vec3::new(0.0, 0.0, 0.5);
    let initial_vol = tet_volume(
        ps.positions[0],
        ps.positions[1],
        ps.positions[2],
        ps.positions[3],
    );

    let config = SimConfig {
        dt: 1.0 / 60.0,
        substeps: 4,
        gravity: Vec3::zeros(),
        num_solver_iterations: 20,
        damping: 0.9,
    };
    let colliders: Vec<Collider> = Vec::new();

    for _ in 0..30 {
        XPBDSolver::step(&mut ps, &mut constraints, &colliders, &config);
    }

    let final_vol = tet_volume(
        ps.positions[0],
        ps.positions[1],
        ps.positions[2],
        ps.positions[3],
    );
    let initial_err = (initial_vol - rest_vol).abs();
    let final_err = (final_vol - rest_vol).abs();
    assert!(
        final_err < initial_err * 0.1,
        "Volume did not converge to rest volume: rest={rest_vol}, initial={initial_vol}, final={final_vol}"
    );
}
