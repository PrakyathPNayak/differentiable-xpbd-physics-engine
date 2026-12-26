# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Critical**: Inverted gradient signs in `VolumeConstraint::project` (all four vertex gradients were negated relative to `tet_volume`)
- Degenerate collinear `BendingConstraint` indices in `cloth_simulation` example (now wired across interior horizontal, vertical, and diagonal edges)
- Reconciled `ParticleSystem::apply_external_forces` with `XPBDSolver::step` (both now treat `external_forces` as accelerations) and guarded zero/non-positive/non-finite `dt` and `substeps == 0`
- Guarded `Dual::div` against zero divisors and underflowing denominators
- Added backtracking line search and non-negative compliance clamping in `xpbd-inverse`, and fixed per-step velocity updates in `trajectory_matching`
- Updated CI workflow triggers (`main` and `master`), package metadata, license, README badge/scope notes, and guarded `.cargo/env` sourcing in `scripts/check_all.sh`

## [0.1.0] - 2026-04-16

### Added

- Core XPBD simulation with distance, bending, and volume constraints
- Forward-mode automatic differentiation via dual numbers
- Inverse problem solvers (gradient descent, parameter estimation, trajectory matching)
- Benchmark harness with cloth grid and rope scenes
- RON scene file format support
- Collision detection with plane and sphere primitives

### Fixed

- **Critical**: Lambda accumulation in all constraint types — `project()` now takes
  `&mut self` and properly accumulates `self.lambda += d_lambda` across solver iterations,
  as required by the XPBD algorithm
- Dead code in solver where gravity was computed then immediately overwritten
- Differentiable constraint singularity check now uses `dist_sq` instead of `dist`
  to avoid unnecessary `sqrt` before the guard

### Changed

- `Constraint::project` signature changed from `&self` to `&mut self` to support
  lambda accumulation
- Solver constraint iteration uses `iter_mut()` instead of `iter()`
- External forces in solver are now clearly documented as accelerations, not forces
