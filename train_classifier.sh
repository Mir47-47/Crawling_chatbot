#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_PATH="${TRAIN_PATH:-data/train.json}"
VALID_PATH="${VALID_PATH:-data/valid.json}"
TEST_PATH="${TEST_PATH:-data/test.json}"
MODEL_PATH="${MODEL_PATH:-model/classifier.joblib}"
REPORT_PATH="${REPORT_PATH:-model/classifier_report.json}"
VALID_OUTPUT="${VALID_OUTPUT:-outputs/valid_pred.json}"
TEST_OUTPUT="${TEST_OUTPUT:-outputs/test_eval_output.json}"
TEST_ERRORS_OUTPUT="${TEST_ERRORS_OUTPUT:-outputs/test_eval_output_errors.json}"

mkdir -p model outputs
"$PYTHON_BIN" src/normalize_data.py
"$PYTHON_BIN" src/classifier.py \
  --fit \
  --train "$TRAIN_PATH" \
  --valid "$VALID_PATH" \
  --model "$MODEL_PATH" \
  --report "$REPORT_PATH" \
  --valid-output "$VALID_OUTPUT" \
  --train-only

if [[ -f "$TEST_PATH" ]]; then
  "$PYTHON_BIN" src/classifier.py \
    --test "$TEST_PATH" \
    --output "$TEST_OUTPUT" \
    --model "$MODEL_PATH" \
    --errors-output "$TEST_ERRORS_OUTPUT"
else
  echo "[train_classifier.sh] skip test evaluation: $TEST_PATH 없음"
fi
