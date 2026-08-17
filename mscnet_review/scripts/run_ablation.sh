#!/usr/bin/env bash
# Run ablation study experiments
set -euo pipefail

ABLATION_CONFIG="configs/ablation.yaml"
BASE_EVAL="outputs/adc_task/eval_results.csv"

echo "========== Ablation Study =========="
echo "Config: $ABLATION_CONFIG"
echo ""

python -m src.eval.ablation \
    --ablation_config "$ABLATION_CONFIG" \
    --base_eval_csv "$BASE_EVAL" \
    --output_dir "outputs/ablation"

echo "========== Ablation analysis complete =========="
