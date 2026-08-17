#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-"configs/train_single_task_adc.yaml"}
CHECKPOINT=${2:-"outputs/adc_task/best_model.pt"}
OUTPUT_DIR=${3:-"outputs/adc_task/predictions"}
SPLIT=${4:-"test"}

python -m src.train.inference \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --output_dir "$OUTPUT_DIR" \
    --split "$SPLIT"
