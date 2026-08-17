# MSCNet — Reviewer Distribution (fully runnable)

Code accompanying the manuscript:

> **A cross-modal generative model for incomplete and degraded prostate MRI with multicentre clinical validation**
> Siyuan Ma, Liang He, Mengying Zhu, et al. (Corresponding: Yang Liu, Dacheng Tao, Guangyu Wu)

> [!IMPORTANT]
> **CONFIDENTIAL — FOR THE HANDLING EDITOR AND ASSIGNED REVIEWERS ONLY.**
> This is the **complete, runnable** implementation (no redactions), provided
> to verify the results during peer review. It is shared in confidence under
> [`LICENSE`](LICENSE) and must not be redistributed, reused, or published.
> A separate **public placeholder** distribution (`../mscnet/`) has three core
> routines redacted; the full public release follows **upon acceptance**.

---

## Difference from the public package

| | `mscnet_review/` (this) | `mscnet/` (public placeholder) |
|---|---|---|
| Wavelet DWT/IDWT | **full implementation** | redacted |
| Adaptive cross-modal fusion | **full implementation** | redacted |
| Selective SSM (Mamba) scan | **full implementation** | redacted |
| End-to-end runnable | **yes** | no (by design) |
| Trained weights | via controlled access (fingerprint-verified) | fingerprints only |
| Audience | editor + reviewers (confidential) | public record / priority |

---

## 1. Environment

```bash
conda create -n mscnet python=3.11 -y
conda activate mscnet
pip install -r requirements.txt   # PyTorch 2.1 + CUDA 12.1 (H100/A100 used)
```

## 2. Get the trained weights (controlled access)

Weights (~1.7 GB/task) are not embedded. Request access from the corresponding
author (private link or private Zenodo DOI issued to the editor). Place the
`.pt` files in `checkpoints/granted/`, then verify they are exactly ours:

```bash
python scripts/verify_weights.py --weights-dir checkpoints/granted
```

Fingerprints (`checkpoints/CHECKSUMS.sha256`) guarantee you received the exact
checkpoints used for all reported results.

## 3. Reproduce a task end-to-end

```bash
# verify → inference → image metrics (PSNR/SSIM/MS-SSIM/LPIPS/MAE)
TASK=A DATA_ROOT=/path/to/nifti_data bash scripts/reproduce.sh
```

| Task | Inputs → Target | Checkpoint |
|---|---|---|
| A | T2W + ADC → DWI | `mscnet_taskA_T2+ADC-to-DWI_best.pt` |
| B | T2W + DWI → ADC | `mscnet_taskB_T2+DWI-to-ADC_best.pt` |
| C | ADC + DWI → T2W | `mscnet_taskC_ADC+DWI-to-T2W_best.pt` |

External multi-centre validation: `python -m src.eval.external_validation`.
Ablations: `bash scripts/run_ablation.sh`. All runs are seeded (`seed: 42`).

## 4. Layout

Identical to the public package (`src/`, `configs/`, `scripts/`, `eval/`, …)
but with the three core routines in `src/models/mscnet_v3.py` fully implemented.
See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md),
[`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md) and
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

Not a medical device; not for clinical decision-making.
