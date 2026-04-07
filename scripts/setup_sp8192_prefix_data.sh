#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
BUILD_ROOT="${BUILD_ROOT:-$ROOT_DIR/.state/sp8192_data_build}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/data/tokenizer_specs_sp8192.json}"
MAX_TRAIN_SHARDS="${MAX_TRAIN_SHARDS:-80}"
TOKENIZER_TRAIN_DOCS="${TOKENIZER_TRAIN_DOCS:-}"
REPO_ID="${MATCHED_FINEWEB_REPO_ID:-willdepueoai/parameter-golf}"
REMOTE_ROOT="${MATCHED_FINEWEB_REMOTE_ROOT_PREFIX:-datasets}"
REUSE_SP_MODEL_PATH="${REUSE_SP_MODEL_PATH:-}"
PREBUILT_DIR="${PREBUILT_DIR:-$ROOT_DIR/.state/prebuilt_tokenizers}"
PR1413_TOKENIZER_MODEL_REL="records/track_10min_16mb/2026-03-24_74M_Ternary_UNet_FP8_10L_8192BPE_YaRN_NeoMuon/fineweb_8192_bpe.model"
PR1413_TOKENIZER_VOCAB_REL="records/track_10min_16mb/2026-03-24_74M_Ternary_UNet_FP8_10L_8192BPE_YaRN_NeoMuon/fineweb_8192_bpe.vocab"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "missing python interpreter at $PYTHON_BIN" >&2
  exit 1
fi

mkdir -p "$ROOT_DIR/data/tokenizers" "$ROOT_DIR/data/datasets" "$BUILD_ROOT"

bootstrap_reuse_model() {
  local model_path="$PREBUILT_DIR/fineweb_8192_bpe.model"
  local vocab_path="$PREBUILT_DIR/fineweb_8192_bpe.vocab"
  if [[ -f "$model_path" ]]; then
    REUSE_SP_MODEL_PATH="$model_path"
    return 0
  fi

  mkdir -p "$PREBUILT_DIR"
  if ! git -C "$ROOT_DIR" show-ref --verify --quiet refs/heads/pr1413; then
    git -C "$ROOT_DIR" fetch https://github.com/openai/parameter-golf.git pull/1413/head:pr1413 >/dev/null 2>&1
  fi
  git -C "$ROOT_DIR" show "pr1413:$PR1413_TOKENIZER_MODEL_REL" > "$model_path"
  git -C "$ROOT_DIR" show "pr1413:$PR1413_TOKENIZER_VOCAB_REL" > "$vocab_path"
  REUSE_SP_MODEL_PATH="$model_path"
}

if [[ -z "$REUSE_SP_MODEL_PATH" ]]; then
  bootstrap_reuse_model
fi

if [[ -z "$TOKENIZER_TRAIN_DOCS" ]]; then
  if [[ -n "$REUSE_SP_MODEL_PATH" ]]; then
    TOKENIZER_TRAIN_DOCS=100000
  else
    TOKENIZER_TRAIN_DOCS=5000000
  fi
fi

echo "Building SP8192 prefix export under $BUILD_ROOT" >&2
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
  cmd+=(--reuse-sp-model "8192=$REUSE_SP_MODEL_PATH")
fi

"${cmd[@]}"

ln -sfn "$BUILD_ROOT/tokenizers/fineweb_8192_bpe.model" "$ROOT_DIR/data/tokenizers/fineweb_8192_bpe.model"
ln -sfn "$BUILD_ROOT/tokenizers/fineweb_8192_bpe.vocab" "$ROOT_DIR/data/tokenizers/fineweb_8192_bpe.vocab"
ln -sfn "$BUILD_ROOT/datasets/fineweb10B_sp8192" "$ROOT_DIR/data/datasets/fineweb10B_sp8192"
cp -f "$BUILD_ROOT/manifest.json" "$ROOT_DIR/data/manifest_sp8192.json"

echo "Linked tokenizer to $ROOT_DIR/data/tokenizers/fineweb_8192_bpe.model" >&2
echo "Linked dataset to $ROOT_DIR/data/datasets/fineweb10B_sp8192" >&2
