#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
BUILD_ROOT="${BUILD_ROOT:-$ROOT_DIR/.state/sp4096_data_build}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/data/tokenizer_specs_sp4096.json}"
MAX_TRAIN_SHARDS="${MAX_TRAIN_SHARDS:-143}"
TOKENIZER_TRAIN_DOCS="${TOKENIZER_TRAIN_DOCS:-}"
REPO_ID="${MATCHED_FINEWEB_REPO_ID:-willdepueoai/parameter-golf}"
REMOTE_ROOT="${MATCHED_FINEWEB_REMOTE_ROOT_PREFIX:-datasets}"
REUSE_SP_MODEL_PATH="${REUSE_SP_MODEL_PATH:-}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "missing python interpreter at $PYTHON_BIN" >&2
  exit 1
fi

if [[ -z "$TOKENIZER_TRAIN_DOCS" ]]; then
  if [[ -n "$REUSE_SP_MODEL_PATH" ]]; then
    TOKENIZER_TRAIN_DOCS=100000
  else
    TOKENIZER_TRAIN_DOCS=5000000
  fi
fi

mkdir -p "$ROOT_DIR/data/tokenizers" "$ROOT_DIR/data/datasets" "$BUILD_ROOT"

echo "Building SP4096 prefix export under $BUILD_ROOT" >&2
echo "  repo_id=$REPO_ID remote_root=$REMOTE_ROOT max_train_shards=$MAX_TRAIN_SHARDS tokenizer_train_docs=$TOKENIZER_TRAIN_DOCS" >&2
if [[ -n "$REUSE_SP_MODEL_PATH" ]]; then
  echo "  reusing SentencePiece model from $REUSE_SP_MODEL_PATH" >&2
fi

cmd=(
  "$PYTHON_BIN" "$ROOT_DIR/data/download_hf_docs_and_tokenize.py"
  --repo-id "$REPO_ID"
  --remote-root "$REMOTE_ROOT"
  --output-root "$BUILD_ROOT"
  --tokenizer-config "$CONFIG_PATH"
  --tokenizer-train-docs "$TOKENIZER_TRAIN_DOCS"
  --max-train-shards "$MAX_TRAIN_SHARDS"
)
if [[ -n "$REUSE_SP_MODEL_PATH" ]]; then
  cmd+=(--reuse-sp-model "4096=$REUSE_SP_MODEL_PATH")
fi

"${cmd[@]}"

ln -sfn "$BUILD_ROOT/tokenizers/fineweb_4096_bpe.model" "$ROOT_DIR/data/tokenizers/fineweb_4096_bpe.model"
ln -sfn "$BUILD_ROOT/tokenizers/fineweb_4096_bpe.vocab" "$ROOT_DIR/data/tokenizers/fineweb_4096_bpe.vocab"
ln -sfn "$BUILD_ROOT/datasets/fineweb10B_sp4096" "$ROOT_DIR/data/datasets/fineweb10B_sp4096"
cp -f "$BUILD_ROOT/manifest.json" "$ROOT_DIR/data/manifest_sp4096.json"

echo "Linked tokenizer to $ROOT_DIR/data/tokenizers/fineweb_4096_bpe.model" >&2
echo "Linked dataset to $ROOT_DIR/data/datasets/fineweb10B_sp4096" >&2
