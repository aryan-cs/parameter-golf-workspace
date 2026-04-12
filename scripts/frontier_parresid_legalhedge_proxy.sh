#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECORD_DIR_REL="records/track_non_record_16mb/2026-04-12_SP8192_ParResid_LegalHedgeTTT"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/$RECORD_DIR_REL/logs}"
SEED="${SEED:-42}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
STACK_DEFAULT_ITERATIONS="${STACK_DEFAULT_ITERATIONS:-5082}"
STACK_DEFAULT_MAX_WALLCLOCK_SECONDS="${STACK_DEFAULT_MAX_WALLCLOCK_SECONDS:-4523}"
MIN_TRAIN_SHARDS="${MIN_TRAIN_SHARDS:-80}"

RUN_ID="${RUN_ID:-frontier_parresid_legalhedge_proxy_seed${SEED}}"
LOG_PATH="${LOG_PATH:-$LOG_DIR/${RUN_ID}.txt}"

mkdir -p "$LOG_DIR"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "missing python interpreter at $PYTHON_BIN" >&2
  exit 1
fi

TOKENIZER_PATH="$DATA_DIR/tokenizers/fineweb_8192_bpe.model"
DATASET_DIR="$DATA_DIR/datasets/fineweb10B_sp8192"
if [[ ! -f "$TOKENIZER_PATH" ]]; then
  echo "missing tokenizer at $TOKENIZER_PATH" >&2
  exit 1
fi
if [[ ! -d "$DATASET_DIR" ]]; then
  echo "missing dataset directory at $DATASET_DIR" >&2
  exit 1
fi
shopt -s nullglob
train_shards=( "$DATASET_DIR"/fineweb_train_*.bin )
shopt -u nullglob
if (( ${#train_shards[@]} < MIN_TRAIN_SHARDS )); then
  echo "refusing partial sp8192 dataset: found ${#train_shards[@]} train shards at $DATASET_DIR, need >= $MIN_TRAIN_SHARDS" >&2
  exit 1
fi

cd "$ROOT_DIR/$RECORD_DIR_REL"
"$PYTHON_BIN" -m py_compile train_gpt.py

run_with_timer() {
  if [[ -x /usr/bin/time ]]; then
    /usr/bin/time -f 'elapsed=%E' "$@"
  elif [[ -x /bin/time ]]; then
    /bin/time -f 'elapsed=%E' "$@"
  else
    TIMEFORMAT='elapsed=%R'
    time "$@"
  fi
}

run_with_timer env \
  DATA_DIR="$DATA_DIR" \
  SEED="$SEED" \
  RUN_ID="$RUN_ID" \
  ITERATIONS="${ITERATIONS:-$STACK_DEFAULT_ITERATIONS}" \
  WARMUP_STEPS="${WARMUP_STEPS:-20}" \
  TRAIN_LOG_EVERY="${TRAIN_LOG_EVERY:-500}" \
  VAL_LOSS_EVERY="${VAL_LOSS_EVERY:-4000}" \
  MAX_WALLCLOCK_SECONDS="${MAX_WALLCLOCK_SECONDS:-$STACK_DEFAULT_MAX_WALLCLOCK_SECONDS}" \
  VOCAB_SIZE="${VOCAB_SIZE:-8192}" \
  QK_GAIN_INIT="${QK_GAIN_INIT:-5.25}" \
  NUM_LOOPS="${NUM_LOOPS:-2}" \
  LOOP_START="${LOOP_START:-3}" \
  LOOP_END="${LOOP_END:-5}" \
  ENABLE_LOOPING_AT="${ENABLE_LOOPING_AT:-0.35}" \
  PARALLEL_RESIDUAL_START="${PARALLEL_RESIDUAL_START:-7}" \
  WARMDOWN_FRAC="${WARMDOWN_FRAC:-0.72}" \
  MATRIX_LR="${MATRIX_LR:-0.022}" \
  MUON_WD="${MUON_WD:-0.095}" \
  EMBED_WD="${EMBED_WD:-0.085}" \
  EMA_DECAY="${EMA_DECAY:-0.9965}" \
  TTT_ENABLED="${TTT_ENABLED:-1}" \
  TTT_LR="${TTT_LR:-0.005}" \
  TTT_EPOCHS="${TTT_EPOCHS:-3}" \
  TTT_FREEZE_BLOCKS="${TTT_FREEZE_BLOCKS:-0}" \
  TTT_BATCH_SEQS="${TTT_BATCH_SEQS:-32}" \
  TTT_GRAD_CLIP="${TTT_GRAD_CLIP:-1.0}" \
  NGRAM_TTT_ENABLED="${NGRAM_TTT_ENABLED:-1}" \
  NGRAM_MAX_N="${NGRAM_MAX_N:-5}" \
  NGRAM_LAMBDA="${NGRAM_LAMBDA:-0.20}" \
  NGRAM_MIN_COUNT="${NGRAM_MIN_COUNT:-2}" \
  NGRAM_CONFIDENCE_THRESHOLD="${NGRAM_CONFIDENCE_THRESHOLD:-0.35}" \
  NGRAM_HEDGE_ENABLED="${NGRAM_HEDGE_ENABLED:-1}" \
  NGRAM_HEDGE_ETA="${NGRAM_HEDGE_ETA:-0.08}" \
  NGRAM_NEURAL_BIAS="${NGRAM_NEURAL_BIAS:-1.25}" \
  "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" train_gpt.py | tee "$LOG_PATH"
