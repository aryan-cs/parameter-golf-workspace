#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="${VENV_PYTHON:-/home/aryang9/sandbox/parameter-golf/.venv/bin/python}"
DATA_PATH="${DATA_PATH:-/home/aryang9/sandbox/parameter-golf/data/datasets/fineweb10B_sp1024}"
TOKENIZER_PATH="${TOKENIZER_PATH:-/home/aryang9/sandbox/parameter-golf/data/tokenizers/fineweb_1024_bpe.model}"

# Organizer-approved 1xH200 train proxy for the 10-minute 8xH100 cap.
H200_EQUIV_TRAIN_LIMIT_MS="${H200_EQUIV_TRAIN_LIMIT_MS:-4615816}"
MAX_WALLCLOCK_SECONDS="${MAX_WALLCLOCK_SECONDS:-4616}"

RUN_ID="${RUN_ID:-slot46_h200_equiv}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
# The canivel README notes SLOT(64) was over the 600s eval budget and suggests
# reducing to 46 steps as the first budget-fitting follow-up.
SLOT_STEPS="${SLOT_STEPS:-46}"

export DATA_PATH TOKENIZER_PATH MAX_WALLCLOCK_SECONDS RUN_ID SLOT_STEPS

echo "run_id=${RUN_ID}"
echo "data_path=${DATA_PATH}"
echo "tokenizer_path=${TOKENIZER_PATH}"
echo "max_wallclock_seconds=${MAX_WALLCLOCK_SECONDS}"
echo "h200_equiv_train_limit_ms=${H200_EQUIV_TRAIN_LIMIT_MS}"
echo "slot_steps=${SLOT_STEPS}"

exec "${VENV_PYTHON}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="${NPROC_PER_NODE}" \
  "${ROOT_DIR}/parameter-golf/records/track_10min_16mb/2026-04-03_11L_LeakyReLU2_XSA-all_GPTQ-AR_SLOT64_0.6951/train_gpt.py"
