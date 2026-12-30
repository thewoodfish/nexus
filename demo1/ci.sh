#!/usr/bin/env bash
# Tier 0 (no weights):  ./ci.sh
# Tier 0 + Tier 1:      ./ci.sh --full   (needs weights in DEMO1_MODEL_DIR)
set -euo pipefail
cd "$(dirname "$0")"

full=0
case "${1:-}" in
  "") ;;
  --full) full=1 ;;
  *) echo "usage: ci.sh [--full]" >&2; exit 2 ;;
esac

if [ "$full" -eq 1 ]; then
  # Loading the whole model as f32 (5 GB) crashed an 8 GB Mac: docs/FAILURES.md.
  if [ "$(uname)" = Darwin ] && [ "$(sysctl -n hw.memsize)" -lt 12000000000 ]; then
    echo "ci.sh --full: not enough memory on this machine, see docs/FAILURES.md" >&2
    exit 1
  fi
  model_dir="${DEMO1_MODEL_DIR:-./models}"
  for f in config.json tokenizer.json model.safetensors; do
    if [ ! -s "$model_dir/$f" ]; then
      echo "ci.sh --full: missing $model_dir/$f." >&2
      echo "Set DEMO1_MODEL_DIR, or export HF_TOKEN and run: cargo run --bin fetch_model" >&2
      exit 1
    fi
  done
fi

cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked

if [ "$full" -eq 1 ]; then
  # One test at a time: 8 GB of RAM cannot hold two copies of the model.
  RAYON_NUM_THREADS=1 cargo test --locked --features model-tests -- --test-threads=1
fi
