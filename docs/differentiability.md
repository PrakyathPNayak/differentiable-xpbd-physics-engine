# Differentiability

## Approach: Forward-Mode AD via Dual Numbers

This engine uses forward-mode automatic differentiation (AD) to compute exact
gradients of simulation outputs with respect to input parameters.

### Dual Numbers

A dual number has the form `a + bε` where ε² = 0. Arithmetic operations
propagate derivatives automatically:

```
(a + bε) + (c + dε) = (a+c) + (b+d)ε
(a + bε) × (c + dε) = ac + (ad + bc)ε
f(a + bε) = f(a) + f'(a)·bε
```

By seeding the derivative component (ε-part) of an input variable with 1.0,
the output's ε-part gives the exact derivative of the output with respect to
that input — in a single forward pass.

### Implementation

The `DiffScalar` trait abstracts over scalar types (`f64` and `Dual`), enabling
the same constraint code to run in both simulation and differentiation mode:

```rust
pub trait DiffScalar: Clone + Copy + Add + Sub + Mul + Div + ... {
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn val(self) -> f64;   // extract primal value
}
```

### What Can Be Differentiated

- Final particle positions w.r.t. initial positions
- Final positions w.r.t. compliance parameters
- Final positions w.r.t. initial velocities
- Constraint values w.r.t. any input

### Limitations

1. **Non-differentiable branching**: The singularity guard (`if dist < ε`)
   creates a branch that is not differentiable. At the singularity, the
   gradient is returned as the identity (pass-through). Away from the
   singularity, gradients are exact.

2. **Collision handling**: Collisions in `xpbd-core` use hard if-then branching
   and are not yet differentiable. The diff module only differentiates through
   constraint projections, not collision resolution.

3. **Forward-mode scaling**: Forward-mode AD computes one output derivative
   per input seed. For N input parameters, N forward passes are needed.
   For large-scale problems, reverse-mode AD (not implemented) would be
   more efficient.

## Use Cases

### Parameter Estimation

Given observed particle trajectories, recover simulation parameters
(compliance, rest lengths, masses) by minimizing:

```
loss = Σ ||x_simulated(θ) - x_observed||²
grad = d(loss)/d(θ)  via dual numbers
θ ← θ - lr · grad
```

### Trajectory Matching

Find initial conditions (velocities) that produce a desired trajectory:

```
loss = ||x_final(v₀) - x_target||²
grad = d(loss)/d(v₀)  via dual numbers
```

### Sensitivity Analysis

Understand how simulation outputs change with respect to parameters:
- How does final cloth drape change with bending compliance?
- How sensitive is the rope's final position to gravity?
