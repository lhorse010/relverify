#!/usr/bin/env bash
set -euo pipefail

: "${SAFE_ROOT:?Set SAFE_ROOT to the patched SAFE checkout}"
: "${SAFE_TRAIN_RECORDS:?Set SAFE_TRAIN_RECORDS to the calibration recording root}"
: "${SAFE_TEST_RECORDS:?Set SAFE_TEST_RECORDS to the evaluation recording root}"

RELVERIFY_ROOT="${RELVERIFY_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
RELVERIFY_MANIFEST="${RELVERIFY_MANIFEST:-${RELVERIFY_ROOT}/semantic_eval_client/metadata/manifest_new.jsonl}"
SAFE_RESULTS="${SAFE_RESULTS:-${RELVERIFY_ROOT}/semantic_eval_client/metadata/safe_results_reproduced.jsonl}"

cd "${SAFE_ROOT}"
export PYTHONPATH="${SAFE_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

python -m failure_prob.train \
  dataset=pizero \
  dataset.data_path="${SAFE_TRAIN_RECORDS}" \
  dataset.data_path_unseen="${SAFE_TEST_RECORDS}" \
  dataset.feat_name=pre_velocity \
  dataset.diff_idx_rel=mean \
  dataset.horizon_idx_rel=mean \
  model=logpzo \
  train.seed=0 \
  train.semantic_eval_output="${SAFE_RESULTS}" \
  train.semantic_eval_manifest="${RELVERIFY_MANIFEST}" \
  train.semantic_eval_method=safe_logpzo \
  train.semantic_eval_calibration_split=val_seen \
  train.semantic_eval_eval_split=val_unseen \
  train.semantic_eval_score_time=by_final_end \
  train.semantic_eval_threshold_strategy=target_fpr \
  train.semantic_eval_target_fpr=0.05

printf 'SAFE results: %s\n' "${SAFE_RESULTS}"
