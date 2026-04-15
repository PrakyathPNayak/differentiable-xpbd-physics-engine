# Contributing to Differentiable XPBD Physics Engine

Thank you for considering contributing! This document explains how to get started.

## Development Setup

### Prerequisites

- **Rust toolchain** (stable, ≥ 1.75): install via [rustup](https://rustup.rs/)
- Components: `rustfmt`, `clippy`

```bash
rustup component add rustfmt clippy
```

### Building

```bash
source "$HOME/.cargo/env"
cargo build --workspace
```

### Running Tests

```bash
cargo test --workspace
```

### Running Benchmarks

```bash
cargo run -p xpbd-bench -- --steps 200 --grid-size 20 --rope-len 50
```

### Full Verification

```bash
./scripts/check_all.sh
```

This runs `cargo fmt --check`, `cargo clippy`, and `cargo test`.

## Coding Standards

### Formatting

All code must pass `cargo fmt --all -- --check`. Run `cargo fmt` before committing.

### Linting

All code must pass `cargo clippy --workspace -- -D warnings`. Fix all warnings before submitting.

### Testing

- Every public function should have at least one test
- Physics constraints must include gradient verification tests (dual numbers vs finite differences)
- Edge cases (zero mass, zero distance, singularities) must be tested

## Physics Implementation Guidelines

### Constraint Implementation

When adding a new constraint type:

1. Implement the `Constraint` trait with `project(&mut self, ...)` — note the `&mut self`
2. Lambda **must** be accumulated: `self.lambda += d_lambda`
3. `reset_lambda()` must set lambda back to zero
4. Document the constraint function C(x) and its gradient ∇C
5. Include the XPBD update formula in doc comments
6. Handle singularities gracefully (zero-length edges, degenerate triangles)
7. Add a corresponding `DiffScalar`-generic version in `xpbd-diff` if differentiation is needed

### Numerical Stability

- Use `norm_squared()` checks before `sqrt()` to avoid unnecessary computation
- Guard against division by zero with epsilon checks
- Document any non-differentiable branch points

## Commit Message Format

```
<type>: <short summary>

<optional body explaining the change>

Co-authored-by: Your Name <your-email@example.com>
```

Types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `ci`, `chore`

Examples:
- `feat: add isometric bending constraint`
- `fix: lambda accumulation in distance constraint`
- `docs: add XPBD algorithm explanation`
- `test: add convergence test for volume constraint`

## Pull Request Process

1. Fork the repository and create a feature branch
2. Make your changes, ensuring all checks pass
3. Write or update tests as needed
4. Update documentation if applicable
5. Submit a PR with a clear description of the changes

## Reporting Issues

Use the GitHub issue templates for bug reports and feature requests. Include:
- Steps to reproduce (for bugs)
- Expected vs actual behavior
- Rust version and OS
