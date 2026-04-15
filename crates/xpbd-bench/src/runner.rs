use std::time::Instant;
use xpbd_core::collision::Collider;
use xpbd_core::constraint::Constraint;
use xpbd_core::particle::ParticleSystem;
use xpbd_core::solver::XPBDSolver;
use xpbd_core::types::SimConfig;

pub struct BenchResult {
    pub name: String,
    pub steps: usize,
    pub wall_time_ms: f64,
    pub has_nan: bool,
}

/// Run a simulation for `num_steps` and report timing + NaN check.
pub fn run_bench(
    name: &str,
    particles: &mut ParticleSystem,
    constraints: &mut [Box<dyn Constraint>],
    colliders: &[Collider],
    config: &SimConfig,
    num_steps: usize,
) -> BenchResult {
    let start = Instant::now();

    for _ in 0..num_steps {
        XPBDSolver::step(particles, constraints, colliders, config);
    }

    let elapsed = start.elapsed();

    let has_nan = particles
        .positions
        .iter()
        .any(|p| p.x.is_nan() || p.y.is_nan() || p.z.is_nan());

    BenchResult {
        name: name.to_string(),
        steps: num_steps,
        wall_time_ms: elapsed.as_secs_f64() * 1000.0,
        has_nan,
    }
}
