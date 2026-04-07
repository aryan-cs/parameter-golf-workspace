#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEDS=(${SEEDS:-0 42 1234})

for seed in "${SEEDS[@]}"; do
  echo "=== PR1413 exact seed ${seed} ==="
  SEED="$seed" RUN_ID="h100_upstream_pr1413_exact_seed${seed}" \
    bash "$ROOT_DIR/scripts/h100_upstream_pr1413_exact.sh"
done
