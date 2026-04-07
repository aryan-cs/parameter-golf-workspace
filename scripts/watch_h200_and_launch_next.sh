#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECK_INTERVAL_SECONDS="${CHECK_INTERVAL_SECONDS:-60}"
GPU_MAX_USED_MIB="${GPU_MAX_USED_MIB:-80000}"
GPU_MAX_UTIL_PERCENT="${GPU_MAX_UTIL_PERCENT:-10}"
STATE_DIR="${STATE_DIR:-$ROOT_DIR/.state/h200_autolaunch}"
LOG_PATH="${LOG_PATH:-$STATE_DIR/watch.log}"
RUN_ONCE="${RUN_ONCE:-0}"
SP8192_MIN_TRAIN_SHARDS="${SP8192_MIN_TRAIN_SHARDS:-80}"
SP4096_MIN_TRAIN_SHARDS="${SP4096_MIN_TRAIN_SHARDS:-143}"
HOLD_FOR_STRONGER_BUILDS="${HOLD_FOR_STRONGER_BUILDS:-1}"

mkdir -p "$STATE_DIR"
touch "$LOG_PATH"

timestamp() {
  date -u +"%Y-%m-%dT%H:%M:%SZ"
}

log() {
  printf '[%s] %s\n' "$(timestamp)" "$*" | tee -a "$LOG_PATH"
}

gpu_status() {
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | head -n 1
}

gpu_is_free_enough() {
  local line util used total
  line="$(gpu_status)"
  IFS=',' read -r util used total <<<"$line"
  util="${util// /}"
  used="${used// /}"
  total="${total// /}"
  log "gpu_status util=${util}% used=${used}MiB total=${total}MiB"
  [[ "$util" =~ ^[0-9]+$ ]] || return 1
  [[ "$used" =~ ^[0-9]+$ ]] || return 1
  (( util <= GPU_MAX_UTIL_PERCENT && used <= GPU_MAX_USED_MIB ))
}

dataset_ready() {
  local manifest_path="${1:?manifest path required}"
  local min_train_shards="${2:?min train shards required}"
  if [[ ! -f "$manifest_path" ]]; then
    return 1
  fi
  MANIFEST_PATH="$manifest_path" MIN_TRAIN_SHARDS="$min_train_shards" python - <<'PY'
import json
import os
from pathlib import Path

manifest_path = Path(os.environ["MANIFEST_PATH"])
min_train_shards = int(os.environ["MIN_TRAIN_SHARDS"])
payload = json.loads(manifest_path.read_text(encoding="utf-8"))
datasets = payload.get("datasets") or []
if not datasets:
    raise SystemExit(1)
stats = (datasets[0].get("stats") or {})
files_train = int(stats.get("files_train") or 0)
raise SystemExit(0 if files_train >= min_train_shards else 1)
PY
}

pick_launch() {
  if [[ -e "$ROOT_DIR/data/tokenizers/fineweb_8192_bpe.model" \
    && -e "$ROOT_DIR/data/datasets/fineweb10B_sp8192" ]] \
    && dataset_ready "$ROOT_DIR/data/manifest_sp8192.json" "$SP8192_MIN_TRAIN_SHARDS"; then
    echo "bash $ROOT_DIR/scripts/icrn_h200_upstream_pr1413_proxybudget.sh"
    return 0
  fi
  if [[ -e "$ROOT_DIR/data/tokenizers/fineweb_4096_bpe.model" \
    && -e "$ROOT_DIR/data/datasets/fineweb10B_sp4096" ]] \
    && dataset_ready "$ROOT_DIR/data/manifest_sp4096.json" "$SP4096_MIN_TRAIN_SHARDS"; then
    echo "bash $ROOT_DIR/scripts/icrn_h200_upstream_pr1445_proxybudget.sh"
    return 0
  fi
  if [[ "$HOLD_FOR_STRONGER_BUILDS" == "1" ]]; then
    if pgrep -af "$ROOT_DIR/scripts/setup_sp8192_prefix_data.sh" >/dev/null \
      || pgrep -af "download_hf_docs_and_tokenize.py.*tokenizer_specs_sp8192.json" >/dev/null; then
      log "holding_for_sp8192_build"
      return 1
    fi
    if pgrep -af "$ROOT_DIR/scripts/setup_sp4096_prefix_data.sh" >/dev/null \
      || pgrep -af "download_hf_docs_and_tokenize.py.*tokenizer_specs_sp4096.json" >/dev/null; then
      log "holding_for_sp4096_build"
      return 1
    fi
  fi
  echo "bash $ROOT_DIR/scripts/icrn_h200_upstream_pr1019_proxybudget.sh"
}

launch_next() {
  local cmd
  if ! cmd="$(pick_launch)"; then
    return 1
  fi
  log "launching: $cmd"
  bash -lc "$cmd" 2>&1 | tee -a "$LOG_PATH"
  exit "${PIPESTATUS[0]}"
}

log "watch_start interval=${CHECK_INTERVAL_SECONDS}s gpu_max_used_mib=${GPU_MAX_USED_MIB} gpu_max_util_percent=${GPU_MAX_UTIL_PERCENT} hold_for_stronger_builds=${HOLD_FOR_STRONGER_BUILDS}"

while true; do
  if gpu_is_free_enough; then
    if ! launch_next; then
      log "launch_deferred"
    fi
  fi
  if [[ "$RUN_ONCE" == "1" ]]; then
    log "run_once_exit"
    exit 0
  fi
  sleep "$CHECK_INTERVAL_SECONDS"
done
