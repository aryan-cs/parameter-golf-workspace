#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEDS=(${SEEDS:-314 42 999})

for seed in "${SEEDS[@]}"; do
  echo "=== PR1019 exact seed ${seed} ==="
  SEED="$seed" RUN_ID="h100_upstream_pr1019_exact_seed${seed}" \
    bash "$ROOT_DIR/scripts/h100_upstream_pr1019_exact.sh"
done
