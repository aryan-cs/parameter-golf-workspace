#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PR_REF="${PR_REF:-refs/tmp/pr1445}"
RECORD_DIR_REL="records/track_10min_16mb/2026-04-07_3Layer_DepthRecurrence_EMA0.9965_WD095_1.0889"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/records/track_non_record_16mb/2026-03-24_H200_LeakyReLU_LegalTTT_FlashFallback/logs}"
SEED="${SEED:-42}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
TIMED_MODE="${TIMED_MODE:-0}"
STACK_DEFAULT_ITERATIONS="${STACK_DEFAULT_ITERATIONS:-5102}"
STACK_DEFAULT_MAX_WALLCLOCK_SECONDS="${STACK_DEFAULT_MAX_WALLCLOCK_SECONDS:-4539}"
MIN_TRAIN_SHARDS="${MIN_TRAIN_SHARDS:-143}"
ALLOW_PARTIAL_DATA="${ALLOW_PARTIAL_DATA:-0}"

run_suffix=""
if [[ "$TIMED_MODE" == "1" ]]; then
  : "${VAL_LOSS_EVERY:=500}"
  : "${TRAIN_LOG_EVERY:=250}"
  : "${MAX_WALLCLOCK_SECONDS:=$STACK_DEFAULT_MAX_WALLCLOCK_SECONDS}"
  run_suffix="_timed"
fi

RUN_ID="${RUN_ID:-h200_upstream_pr1445_proxy600${run_suffix}_seed${SEED}}"
PATCH_RUN_DIR="${PATCH_RUN_DIR:-$ROOT_DIR/.archive/run-snapshots/parameter-golf-pr1445-run-${RUN_ID}}"
LOG_PATH="${LOG_PATH:-$LOG_DIR/${RUN_ID}.txt}"

mkdir -p "$(dirname "$PATCH_RUN_DIR")" "$LOG_DIR"

TOKENIZER_PATH="$DATA_DIR/tokenizers/fineweb_4096_bpe.model"
DATASET_DIR="$DATA_DIR/datasets/fineweb10B_sp4096"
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
if (( ${#train_shards[@]} < MIN_TRAIN_SHARDS )) && [[ "$ALLOW_PARTIAL_DATA" != "1" ]]; then
  echo "refusing partial sp4096 dataset: found ${#train_shards[@]} train shards at $DATASET_DIR, need >= $MIN_TRAIN_SHARDS" >&2
  exit 1
fi

if ! git -C "$ROOT_DIR" show-ref --verify --quiet "$PR_REF"; then
  git -C "$ROOT_DIR" fetch https://github.com/openai/parameter-golf.git pull/1445/head:"$PR_REF"
fi

rm -rf "$PATCH_RUN_DIR"
mkdir -p "$PATCH_RUN_DIR"
git -C "$ROOT_DIR" archive "$PR_REF" "$RECORD_DIR_REL" | tar -x -C "$PATCH_RUN_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "missing python interpreter at $PYTHON_BIN" >&2
  exit 1
fi

PATCH_RECORD_DIR="$PATCH_RUN_DIR/$RECORD_DIR_REL"
mkdir -p "$PATCH_RECORD_DIR/logs"
"$PYTHON_BIN" -m py_compile "$PATCH_RECORD_DIR/train_gpt.py"
cd "$PATCH_RECORD_DIR"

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
  VOCAB_SIZE="${VOCAB_SIZE:-4096}" \
  RECUR_LAYERS="${RECUR_LAYERS:-3,4,5}" \
  RECUR_START_STEP="${RECUR_START_STEP:-2000}" \
  WARMDOWN_FRAC="${WARMDOWN_FRAC:-0.72}" \
  MATRIX_LR="${MATRIX_LR:-0.022}" \
  MUON_WD="${MUON_WD:-0.095}" \
  EMBED_WD="${EMBED_WD:-0.095}" \
  EMA_DECAY="${EMA_DECAY:-0.9965}" \
  PARALLEL_START_LAYER="${PARALLEL_START_LAYER:-7}" \
  QK_GAIN_INIT="${QK_GAIN_INIT:-5.0}" \
  TTT_ENABLED="${TTT_ENABLED:-0}" \
  "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node=1 train_gpt.py | tee "$LOG_PATH"
