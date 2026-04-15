# Examples

Runnable examples demonstrating the XPBD physics engine capabilities.

## Simple Spring

Two particles connected by a distance constraint, dropped under gravity onto a ground plane.

```bash
cargo run -p xpbd-core --example simple_spring
```

## Cloth Simulation

10×10 grid of particles with structural (distance) and bending constraints,
pinned at two corners and dropped onto a ground plane.

```bash
cargo run -p xpbd-core --example cloth_simulation
```

## Gradient Computation

Demonstrates forward-mode automatic differentiation through the XPBD solver
using dual numbers. Computes d(final_position)/d(initial_position) and
verifies against finite differences.

```bash
cargo run -p xpbd-diff --example gradient_computation
```

## Inverse Problem

Estimates a constraint's compliance parameter from observed behavior using
differentiable simulation and gradient descent.

```bash
cargo run -p xpbd-diff --example inverse_problem
```
