#!/usr/bin/env bash
# Run external validation analysis
set -euo pipefail

EVAL_CSV=${1:-"outputs/adc_task/eval_results.csv"}
INTERNAL=${2:-"center_A"}
EXTERNAL_1=${3:-"center_B"}
EXTERNAL_2=${4:-"center_C"}

python -m src.eval.external_validation \
    --eval_csv "$EVAL_CSV" \
    --internal_centers "$INTERNAL" \
    --external_centers "$EXTERNAL_1" "$EXTERNAL_2" \
    --output_dir "outputs/external_validation"
