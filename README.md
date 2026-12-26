# Differentiable XPBD Physics Engine

[![CI](https://github.com/PrakyathPNayak/differentiable-xpbd-physics-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/PrakyathPNayak/differentiable-xpbd-physics-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A Rust implementation of Extended Position-Based Dynamics (XPBD) with forward-mode
automatic differentiation for inverse problems. This was an experimental project used to see the capabilities of different systems.

## XPBD Algorithm

XPBD extends PBD by introducing compliance-based constraint relaxation with
Lagrange multiplier accumulation, enabling physically accurate simulation with
convergence guarantees independent of iteration count.

The core update rule:

```
Δλ = -(C + α̃·λ) / (∇Cᵀ·M⁻¹·∇C + α̃)    where α̃ = α/dt²
Δx_i = w_i · ∇C_i · Δλ                     position correction
λ += Δλ                                      accumulate multiplier
```

**Reference**: Macklin, Müller, and Chentanez, "XPBD: Position-Based Simulation
of Compliant Constrained Dynamics", *Proc. MIG 2016*.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      xpbd-bench                              │
│  (benchmarks, scene generators, CLI)                         │
├─────────────────────────────────────────────────────────────┤
│  xpbd-inverse                    │  xpbd-diff               │
│  (parameter estimation,          │  (dual numbers,           │
│   trajectory matching,           │   DiffScalar trait,       │
│   gradient descent)              │   differentiable          │
│                                  │   constraint projection)  │
├──────────────────────────────────┴───────────────────────────┤
│                        xpbd-core                             │
│  ParticleSystem │ Constraint trait │ XPBDSolver │ Collider   │
│  (SoA storage)  │ Distance/Bending │ (substep   │ (plane,    │
│                 │ /Volume          │  loop)     │  sphere)   │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

```rust
use xpbd_core::particle::ParticleSystem;
use xpbd_core::constraint::{Constraint, DistanceConstraint};
use xpbd_core::solver::XPBDSolver;
use xpbd_core::types::{SimConfig, Vec3};

let mut particles = ParticleSystem::new();
particles.add_particle(Vec3::new(0.0, 0.0, 0.0), Vec3::zeros(), 0.0); // fixed
particles.add_particle(Vec3::new(2.0, 0.0, 0.0), Vec3::zeros(), 1.0); // free

let mut constraints: Vec<Box<dyn Constraint>> = vec![
    Box::new(DistanceConstraint::new(0, 1, 1.0, 0.001)),
];

let config = SimConfig::default();
XPBDSolver::step(&mut particles, &mut constraints, &[], &config);
```

## Build

```bash
cargo build --workspace
```

## Test

```bash
cargo test --workspace
```

## Run Benchmarks

```bash
cargo run -p xpbd-bench -- --steps 200 --grid-size 20 --rope-len 50
```

## Examples

```bash
cargo run -p xpbd-core --example simple_spring
cargo run -p xpbd-core --example cloth_simulation
cargo run -p xpbd-diff --example gradient_computation
cargo run -p xpbd-diff --example inverse_problem
```

See [examples/README.md](examples/README.md) for details.

## Verification

```bash
./scripts/check_all.sh
```

## Scene Files

Scene files in `scenes/` use the [RON](https://github.com/ron-rs/ron) format:

- `cloth_drop.ron` — 10×10 cloth grid dropped onto a ground plane
- `rope_swing.ron` — Chain of 20 particles, first particle fixed

## Differentiable Mode

Forward-mode AD via dual numbers currently differentiates single distance constraint
projections (`diff_distance_project`) — not full `XPBDSolver` scenes (bending/volume
constraints and collisions are not yet differentiated). Within that scope, it computes
exact gradients with respect to compliance, initial positions, and initial velocity in
a single forward pass. See [docs/differentiability.md](docs/differentiability.md).

## Performance Characteristics

- **Struct-of-Arrays** particle storage for cache-friendly access
- Distance constraint projection: O(1) per constraint per iteration
- Bending constraint: O(1) with finite-difference gradients (12 angle evaluations)
- Volume constraint: O(1) with analytic gradients
- Overall: O(N·K·I) where N = constraints, K = substeps, I = iterations

## Comparison with PBD

| Feature | PBD | XPBD |
|---------|-----|------|
| Stiffness control | Iteration-dependent | Compliance parameter |
| Convergence | Depends on iterations | Guaranteed (with enough iterations) |
| Lambda accumulation | None | Per-substep |
| Physical units | Unitless stiffness | Compliance in m/N |

## Known Limitations

- `xpbd-diff` and `xpbd-inverse` currently differentiate single distance constraints only (not full `XPBDSolver` scenes, bending/volume constraints, or collisions)
- Collisions are not differentiable (hard position clamping)
- Singularity at zero particle distance (handled with early return)
- Forward-mode AD scales linearly with number of input parameters
- See [docs/known-issues.md](docs/known-issues.md) for full details

## Documentation

- [Architecture](docs/architecture.md)
- [XPBD Algorithm](docs/xpbd-algorithm.md)
- [Differentiability](docs/differentiability.md)
- [Known Issues](docs/known-issues.md)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines.

## License

MIT — see [LICENSE](LICENSE).
