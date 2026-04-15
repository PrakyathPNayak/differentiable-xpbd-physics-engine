# Differentiable XPBD Physics Engine

A Rust implementation of Extended Position-Based Dynamics (XPBD) with forward-mode automatic differentiation for inverse problems.

## Architecture

- **xpbd-core** — Core simulation: particles, constraints (distance, bending, volume), collision, solver, scene I/O
- **xpbd-diff** — Differentiable mode: dual numbers for forward-mode AD, generic constraint evaluation
- **xpbd-inverse** — Inverse problem solvers: gradient descent, parameter estimation, trajectory matching
- **xpbd-bench** — Benchmark harness: scene generation, timing, NaN checking

## Build

```bash
source $HOME/.cargo/env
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

## Verification

```bash
./scripts/check_all.sh
```

## Scene Files

Scene files in `scenes/` use the [RON](https://github.com/ron-rs/ron) format:

- `cloth_drop.ron` — 10×10 cloth grid dropped onto a ground plane
- `rope_swing.ron` — Chain of 20 particles, first particle fixed

## XPBD Algorithm

Each simulation step:
1. Apply external forces (gravity), predict positions
2. For each substep:
   a. Reset constraint lambdas
   b. Iterate solver: project all constraints using XPBD update rule
   c. Resolve collisions
3. Update velocities from position deltas
4. Apply damping

The XPBD update formula for constraint Lagrange multipliers:

```
Δλ = -(C + α̃·λ) / (∇C·M⁻¹·∇Cᵀ + α̃)
```

where `α̃ = compliance / dt²`.

## Differentiable Mode

Forward-mode AD via dual numbers allows computing exact gradients of simulation outputs with respect to parameters (compliance, initial conditions, etc.) in a single forward pass.
