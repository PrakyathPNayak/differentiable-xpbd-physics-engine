# XPBD Algorithm

## Overview

Extended Position-Based Dynamics (XPBD) is a simulation method that extends
Position-Based Dynamics (PBD) by introducing compliance-based constraint
relaxation with Lagrange multiplier accumulation. This enables physically
accurate simulation with convergence guarantees independent of iteration count
and time step.

**Reference**: Macklin, Müller, and Chentanez, "XPBD: Position-Based Simulation
of Compliant Constrained Dynamics", *Proc. MIG 2016*.

## Algorithm

### Simulation Step

For each time step dt, divided into `substeps` substeps of size h = dt/substeps:

```
for each substep:
    1. Apply external forces:  v_i += a_ext * h  (for dynamic particles)
    2. Predict positions:      x_prev = x;  x += v * h
    3. Reset lambdas:          λ = 0  (for each constraint)
    4. Solver iterations (N times):
       for each constraint j:
           Compute Δλ_j and apply position corrections Δx
    5. Resolve collisions
    6. Update velocities:      v = (x - x_prev) / h
Apply global damping: v *= damping_factor
```

### XPBD Update Rule

For a constraint with function C(x), gradient ∇C, and compliance α:

```
α̃ = α / h²                            (scaled compliance)
Δλ = -(C + α̃·λ) / (∇Cᵀ·M⁻¹·∇C + α̃)  (Lagrange multiplier update)
Δx_i = w_i · ∇C_i · Δλ                 (position correction for particle i)
λ += Δλ                                 (accumulate multiplier)
```

Where:
- `w_i = 1/m_i` is the inverse mass of particle i
- `∇C_i` is the gradient of C with respect to particle i's position
- `λ` is the accumulated Lagrange multiplier (reset each substep)

### Key Difference from PBD

In PBD, the correction is:
```
Δx = -C / (∇Cᵀ·M⁻¹·∇C) · w_i · ∇C_i
```

This has two problems:
1. The effective stiffness depends on iteration count and time step
2. Over-relaxation for small iteration counts

XPBD fixes both by introducing compliance α and accumulating λ:
- α = 0 recovers PBD behavior (infinitely stiff)
- α > 0 models a spring with stiffness k = 1/α
- λ accumulation prevents overcorrection across iterations

## Constraints

### Distance Constraint

```
C(x) = |x_a - x_b| - d
∇C_a = n = (x_a - x_b) / |x_a - x_b|
∇C_b = -n
∇Cᵀ·M⁻¹·∇C = w_a + w_b
```

### Bending Constraint

```
C(x) = θ(x) - θ_rest
```

Where θ is the dihedral angle between two triangles sharing an edge.
Gradients are computed via finite differences for robustness.

### Volume Constraint

```
C(x) = V(x) - V_rest
V = (1/6)·(p1 - p0) × (p2 - p0) · (p3 - p0)
```

Gradients are the cross products of edge vectors divided by 6.

## Convergence

XPBD converges to the same solution regardless of iteration count (given
enough iterations). The compliance parameter α determines the equilibrium
position, not the convergence rate. More iterations → closer to equilibrium.

With lambda accumulation, the solver avoids the "iteration-dependent stiffness"
artifact of PBD, where the same constraint parameters produce different behavior
depending on solver iteration count.
