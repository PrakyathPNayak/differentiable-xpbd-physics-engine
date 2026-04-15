# Architecture

## Workspace Layout

```
differentiable-xpbd-physics-engine/
├── Cargo.toml                  # Workspace root
├── crates/
│   ├── xpbd-core/              # Core simulation library
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── types.rs        # Real, Vec3, SimConfig
│   │       ├── particle.rs     # Struct-of-Arrays ParticleSystem
│   │       ├── math_utils.rs   # safe_normalize, triangle_area, tet_volume
│   │       ├── constraint.rs   # Constraint trait + Distance/Bending/Volume
│   │       ├── collision.rs    # Collider enum + resolve_collisions
│   │       ├── solver.rs       # XPBDSolver::step
│   │       └── scene.rs        # Scene serialization (RON)
│   ├── xpbd-diff/              # Differentiable mode
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── dual.rs         # Dual numbers for forward-mode AD
│   │       └── diff_constraint.rs  # DiffScalar trait + generic constraints
│   ├── xpbd-inverse/           # Inverse problem solvers
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── optimizer.rs    # Gradient descent
│   │       ├── parameter_estimation.rs
│   │       └── trajectory_matching.rs
│   └── xpbd-bench/             # Benchmark harness
│       └── src/
│           ├── main.rs
│           ├── lib.rs
│           ├── scenes.rs       # Programmatic scene generation
│           └── runner.rs       # Timing + NaN checking
├── scenes/                     # RON scene files
│   ├── cloth_drop.ron
│   └── rope_swing.ron
├── scripts/
│   └── check_all.sh
└── docs/
    └── architecture.md
```

## Data Flow

1. **Scene loading**: RON file → `Scene` struct → `ParticleSystem` + `Vec<Box<dyn Constraint>>`
2. **Simulation**: `XPBDSolver::step()` iterates substeps with constraint projection
3. **Differentiation**: `DiffScalar` trait enables same constraint code to run with `f64` or `Dual`
4. **Inverse problems**: Gradient descent using forward-mode AD gradients

## Key Design Decisions

- **Struct-of-Arrays** for `ParticleSystem` — cache-friendly access patterns
- **Trait-based constraints** — extensible via `dyn Constraint`
- **XPBD with accumulated lambdas** — better convergence than PBD
- **Forward-mode AD** via dual numbers — simple, exact gradients without tape overhead
- **RON scene format** — human-readable, Rust-native serialization
