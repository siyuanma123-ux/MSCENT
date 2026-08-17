#!/usr/bin/env bash
# =============================================================================
# MSCNet — end-to-end reproduction pipeline (peer-review edition)
# -----------------------------------------------------------------------------
# Reproduces the manuscript's completion results for a single task:
#   0. verify the granted checkpoint against its SHA-256 fingerprint
#   1. run inference (predicted NIfTI volumes)
#   2. compute image metrics (PSNR / SSIM / MS-SSIM / LPIPS / MAE)
#   3. (optional) lesion + clinical-proxy metrics and external validation
#
# NOTE: This peer-review distribution REDACTS three core-innovation routines
# (wavelet transform, adaptive cross-modal fusion, selective SSM scan). The
# pipeline therefore requires the unredacted sources + the trained weights,
# both made available to editors/reviewers under the confidential license
# (see ../LICENSE and ../checkpoints/PROVENANCE.md). With those in place, the
# commands below reproduce the reported numbers deterministically (seed=42).
# =============================================================================
set -euo pipefail

# ---- user-configurable paths ------------------------------------------------
TASK="${TASK:-A}"                                   # A | B | C | D | E | F | G
CONFIG="${CONFIG:-configs/renji_task${TASK}_mscnet_v3.yaml}"
WEIGHTS_DIR="${WEIGHTS_DIR:-checkpoints/granted}"    # where granted .pt live
DATA_ROOT="${DATA_ROOT:-/path/to/nifti_data}"       # NIfTI root
OUT_DIR="${OUT_DIR:-outputs/repro_task${TASK}}"
SPLIT="${SPLIT:-test}"

# map task -> logical checkpoint name + target modality
case "${TASK}" in
  A) CKPT_NAME="mscnet_taskA_T2+ADC-to-DWI_best.pt";  TGT="dwi" ;;
  B) CKPT_NAME="mscnet_taskB_T2+DWI-to-ADC_best.pt";  TGT="adc" ;;
  C) CKPT_NAME="mscnet_taskC_ADC+DWI-to-T2W_best.pt"; TGT="t2w" ;;
  *) echo "[reproduce] Task ${TASK}: checkpoint released on acceptance."; exit 2 ;;
esac
CKPT="${WEIGHTS_DIR}/${CKPT_NAME}"

echo "==============================================================="
echo " MSCNet reproduction — Task ${TASK}  (target=${TGT}, split=${SPLIT})"
echo " config : ${CONFIG}"
echo " weights: ${CKPT}"
echo "==============================================================="

# ---- 0. integrity check -----------------------------------------------------
echo "[0/3] Verifying weight fingerprint ..."
python scripts/verify_weights.py --file "${CKPT}" --name "${CKPT_NAME}"

# ---- 1. inference -----------------------------------------------------------
echo "[1/3] Running inference ..."
python -m src.train.inference \
    --config "${CONFIG}" \
    --checkpoint "${CKPT}" \
    --output_dir "${OUT_DIR}/predictions" \
    --split "${SPLIT}"

# ---- 2. image metrics -------------------------------------------------------
echo "[2/3] Computing image metrics ..."
python -m src.eval.evaluate_full \
    --pred_dir "${OUT_DIR}/predictions" \
    --manifest "$(python -c "import yaml,sys;print(yaml.safe_load(open('${CONFIG}'))['manifests']['${SPLIT}'])")" \
    --target_modality "${TGT}" \
    --data_root "${DATA_ROOT}" \
    --output_csv "${OUT_DIR}/eval_results.csv"

# ---- 3. external validation (optional) --------------------------------------
echo "[3/3] (optional) External multi-centre validation:"
echo "    python -m src.eval.external_validation \\"
echo "        --eval_csv ${OUT_DIR}/eval_results.csv \\"
echo "        --internal_centers renji \\"
echo "        --external_centers changhai shanghai2 hangzhoubay \\"
echo "        --output_dir ${OUT_DIR}/external"

echo "[done] Results written to ${OUT_DIR}/"
