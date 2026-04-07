#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKTREE_DIR="${WORKTREE_DIR:-$ROOT_DIR/.archive/worktree-local-state/parameter-golf-pr1019-worktree}"
RECORD_DIR_REL="records/track_10min_16mb/2026-03-25_ValCalib_GPTQ_XSA_BigramHash3072"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/records/track_non_record_16mb/2026-03-24_H200_LeakyReLU_LegalTTT_FlashFallback/logs}"
SEED="${SEED:-42}"
DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/datasets/fineweb10B_sp1024}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$ROOT_DIR/data/tokenizers/fineweb_1024_bpe.model}"
TIMED_MODE="${TIMED_MODE:-0}"

run_suffix=""
if [[ "$TIMED_MODE" == "1" ]]; then
  : "${VAL_LOSS_EVERY:=500}"
  : "${TRAIN_LOG_EVERY:=250}"
  : "${MAX_WALLCLOCK_SECONDS:=596}"
  run_suffix="_timed"
fi

RUN_ID="${RUN_ID:-h200_upstream_pr1019_proxy600${run_suffix}_seed${SEED}}"
PATCH_RUN_DIR="${PATCH_RUN_DIR:-$ROOT_DIR/.archive/run-snapshots/parameter-golf-pr1019-run-${RUN_ID}}"
LOG_PATH="${LOG_PATH:-$LOG_DIR/${RUN_ID}.txt}"

mkdir -p "$(dirname "$WORKTREE_DIR")" "$(dirname "$PATCH_RUN_DIR")" "$LOG_DIR"

if ! git -C "$ROOT_DIR" show-ref --verify --quiet refs/heads/pr1019; then
  git -C "$ROOT_DIR" fetch https://github.com/openai/parameter-golf.git pull/1019/head:pr1019
fi
if [[ ! -d "$WORKTREE_DIR/.git" && ! -f "$WORKTREE_DIR/.git" ]]; then
  git -C "$ROOT_DIR" worktree add "$WORKTREE_DIR" pr1019
fi
git config --global --add safe.directory "$WORKTREE_DIR" >/dev/null 2>&1 || true

rm -rf "$PATCH_RUN_DIR"
mkdir -p "$PATCH_RUN_DIR"
cp -a --no-preserve=mode,ownership "$WORKTREE_DIR/." "$PATCH_RUN_DIR/"

cd "$ROOT_DIR"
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
  DATA_PATH="$DATA_PATH" \
  TOKENIZER_PATH="$TOKENIZER_PATH" \
  SEED="$SEED" \
  RUN_ID="$RUN_ID" \
  ITERATIONS="${ITERATIONS:-20000}" \
  WARMUP_STEPS="${WARMUP_STEPS:-20}" \
  VAL_LOSS_EVERY="${VAL_LOSS_EVERY:-1000}" \
  TRAIN_LOG_EVERY="${TRAIN_LOG_EVERY:-200}" \
  MAX_WALLCLOCK_SECONDS="${MAX_WALLCLOCK_SECONDS:-600}" \
  BIGRAM_VOCAB_SIZE="${BIGRAM_VOCAB_SIZE:-3072}" \
  BIGRAM_DIM="${BIGRAM_DIM:-112}" \
  XSA_LAST_N="${XSA_LAST_N:-11}" \
  WARMDOWN_ITERS="${WARMDOWN_ITERS:-4000}" \
  TARGET_MB="${TARGET_MB:-15.9}" \
  GPTQ_CALIB_BATCHES="${GPTQ_CALIB_BATCHES:-256}" \
  GPTQ_BLOCK_SIZE="${GPTQ_BLOCK_SIZE:-128}" \
  "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node=1 train_gpt.py | tee "$LOG_PATH"
