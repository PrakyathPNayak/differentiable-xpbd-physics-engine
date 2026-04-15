# Known Issues

## Fixed in v0.1.0

### Lambda Accumulation Bug (CRITICAL — Fixed)

**Problem**: The `Constraint::project()` method took `&self`, preventing the
Lagrange multiplier λ from being accumulated across solver iterations. This
meant λ was effectively always 0, breaking the core XPBD algorithm and
making the solver behave like standard PBD.

**Fix**: Changed `project()` to take `&mut self` and added `self.lambda += d_lambda`
in all three constraint implementations (Distance, Bending, Volume). The solver
now uses `iter_mut()` for constraint projection.

**Impact**: Simulation now converges correctly with proper compliance behavior.

## Current Limitations

### Non-Differentiable Collisions

Collision resolution (`resolve_collisions`) uses hard position clamping and
is not differentiable. Gradients computed through `xpbd-diff` do not account
for collision events. This means inverse problems that involve collisions
may have inaccurate gradients near collision boundaries.

**Workaround**: For differentiable applications, use constraint-based
boundaries or ensure trajectories stay away from colliders.

### Singularity at Zero Distance

When two particles overlap (distance ≈ 0), the distance constraint guard
returns positions unchanged. This creates a non-differentiable point where:
- The primal value is correct (no division by zero)
- The derivative is the identity (pass-through, not the true gradient)

**Impact**: Gradient-based optimization may stall if particles approach overlap.
Initialize configurations with sufficient separation.

### Volume Constraint Stability

The tetrahedral volume constraint can diverge with very stiff parameters
(compliance ≈ 0) when the initial deformation is large. This is a known
limitation of the linear approximation in the XPBD update rule for nonlinear
volume constraints.

**Workaround**: Use moderate compliance values (≥ 0.001) and increase
solver iterations for better convergence.

### Forward-Mode AD Scaling

Forward-mode AD requires one pass per input parameter. For problems with
many parameters (e.g., per-particle mass estimation on large meshes),
reverse-mode AD would be more efficient. This is a potential future
enhancement.

### Bending Constraint Gradients

Bending constraint gradients are computed via finite differences rather than
analytically. This is more robust but slower than analytic gradients. The
finite difference step size (1e-6) is hardcoded.
