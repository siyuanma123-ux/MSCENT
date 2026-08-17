#!/usr/bin/env bash
set -euo pipefail

PRED_DIR=${1:-"outputs/adc_task/predictions"}
MANIFEST=${2:-"data/manifests/test.csv"}
TARGET=${3:-"adc"}
OUTPUT_CSV=${4:-"outputs/adc_task/eval_results.csv"}

python -m src.eval.evaluate_full \
    --pred_dir "$PRED_DIR" \
    --manifest "$MANIFEST" \
    --target_modality "$TARGET" \
    --output_csv "$OUTPUT_CSV"
