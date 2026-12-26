#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f "$HOME/.cargo/env" ]; then
  . "$HOME/.cargo/env"
fi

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
