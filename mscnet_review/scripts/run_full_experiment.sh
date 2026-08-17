#!/usr/bin/env bash
# Full experimental pipeline: train → inference → evaluate → compare
# This script runs the complete experiment described in the research proposal
set -euo pipefail

DATA_ROOT=${1:-"/path/to/nifti_data"}

echo "=============================================="
echo " Prostate MRI Multi-Sequence Completion"
echo " Full Experimental Pipeline"
echo "=============================================="

# ---- Phase 1: Single-task baselines (DynUNet) ----
echo ""
echo ">>> Phase 1: Single-task baselines"
for TASK in adc highb t2 t1 dce; do
    echo "  Training: $TASK"
    python -m src.train.train_single_task \
        --config "configs/train_single_task_${TASK}.yaml" \
        --override data_root="$DATA_ROOT"
done

# ---- Phase 2: GAN-based training (high-b DWI) ----
echo ""
echo ">>> Phase 2: GAN adversarial training"
python -m src.train.train_gan \
    --config configs/train_gan_highb.yaml \
    --override data_root="$DATA_ROOT"

# ---- Phase 3: Multi-task MSC-Net v2 ----
echo ""
echo ">>> Phase 3: Multi-task MSC-Net v2"
python -m src.train.train_multitask \
    --config configs/train_multitask.yaml \
    --override data_root="$DATA_ROOT"

# ---- Phase 4: Inference on test set ----
echo ""
echo ">>> Phase 4: Inference"
for TASK in adc highb t2 t1 dce; do
    CKPT="outputs/${TASK}_task/best_model.pt"
    if [ -f "$CKPT" ]; then
        python -m src.train.inference \
            --config "configs/train_single_task_${TASK}.yaml" \
            --checkpoint "$CKPT" \
            --output_dir "outputs/${TASK}_task/predictions" \
            --split test
    fi
done

# MSC-Net v2 inference (use single-task configs for each task with multitask checkpoint)
MSCNET_CKPT="outputs/multitask/best_model.pt"
if [ -f "$MSCNET_CKPT" ]; then
    for TASK in adc highb t2 t1 dce; do
        echo "  MSC-Net inference: $TASK"
        python -m src.train.inference \
            --config "configs/train_single_task_${TASK}.yaml" \
            --checkpoint "$MSCNET_CKPT" \
            --output_dir "outputs/multitask/predictions_${TASK}" \
            --split test
    done
fi

# ---- Phase 5: Full evaluation ----
echo ""
echo ">>> Phase 5: Evaluation"
for TASK in adc highb t2 t1 dce; do
    PRED="outputs/${TASK}_task/predictions"
    if [ -d "$PRED" ]; then
        python -m src.eval.evaluate_full \
            --pred_dir "$PRED" \
            --manifest data/manifests/test.csv \
            --target_modality "$TASK" \
            --data_root "$DATA_ROOT" \
            --output_csv "outputs/${TASK}_task/eval_results.csv"
    fi
done

# ---- Phase 6: External validation ----
echo ""
echo ">>> Phase 6: External validation"
for TASK in adc highb; do
    EVAL_CSV="outputs/${TASK}_task/eval_results.csv"
    if [ -f "$EVAL_CSV" ]; then
        python -m src.eval.external_validation \
            --eval_csv "$EVAL_CSV" \
            --internal_centers center_A \
            --external_centers center_B center_C \
            --output_dir "outputs/${TASK}_task/external_validation"
    fi
done

# ---- Phase 7: Ablation study ----
echo ""
echo ">>> Phase 7: Ablation analysis"
python -m src.eval.ablation \
    --ablation_config configs/ablation.yaml \
    --base_eval_csv outputs/adc_task/eval_results.csv \
    --output_dir outputs/ablation

echo ""
echo "=============================================="
echo " All experiments complete!"
echo "=============================================="
