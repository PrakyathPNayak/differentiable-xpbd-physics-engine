use clap::Parser;
use xpbd_core::collision::Collider;
use xpbd_core::types::{SimConfig, Vec3};

mod runner;
mod scenes;

#[derive(Parser)]
#[command(name = "xpbd-bench", about = "XPBD Physics Engine Benchmark")]
struct Cli {
    /// Number of simulation steps
    #[arg(short, long, default_value_t = 100)]
    steps: usize,

    /// Cloth grid size (NxN)
    #[arg(short, long, default_value_t = 10)]
    grid_size: usize,

    /// Rope length (number of particles)
    #[arg(short, long, default_value_t = 20)]
    rope_len: usize,
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    let config = SimConfig::default();
    let ground = vec![Collider::Plane {
        normal: Vec3::new(0.0, 1.0, 0.0),
        offset: 0.0,
    }];

    // Cloth benchmark
    {
        let (mut ps, mut constraints) = scenes::cloth_grid(cli.grid_size);
        let result = runner::run_bench(
            "cloth",
            &mut ps,
            &mut constraints,
            &ground,
            &config,
            cli.steps,
        );
        println!(
            "[{}] {} steps in {:.2} ms | NaN: {}",
            result.name, result.steps, result.wall_time_ms, result.has_nan
        );
    }

    // Rope benchmark
    {
        let (mut ps, mut constraints) = scenes::rope(cli.rope_len);
        let result = runner::run_bench(
            "rope",
            &mut ps,
            &mut constraints,
            &ground,
            &config,
            cli.steps,
        );
        println!(
            "[{}] {} steps in {:.2} ms | NaN: {}",
            result.name, result.steps, result.wall_time_ms, result.has_nan
        );
    }
}
