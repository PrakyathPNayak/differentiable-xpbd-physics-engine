#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
. "$HOME/.cargo/env"

echo "=== cargo fmt ==="
cargo fmt --all -- --check

echo "=== cargo clippy ==="
cargo clippy --workspace -- -D warnings

echo "=== cargo test ==="
cargo test --workspace

echo "=== cargo check examples ==="
cargo check -p xpbd-core --examples
cargo check -p xpbd-diff --examples

echo "All checks passed!"
