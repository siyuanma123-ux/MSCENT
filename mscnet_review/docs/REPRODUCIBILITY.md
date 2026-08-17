# Reproducibility

## Determinism
- Global seed **42** is set in every config and applied via
  `src/utils/seed.py` (Python, NumPy, PyTorch, CUDA).
- Training uses fixed train/val/test manifests (`configs/renji_data.yaml`).
- Mixed precision and cosine LR schedule with 10-epoch warmup; gradient
  clipping at norm 1.0 (see any `configs/renji_task*_mscnet_v3.yaml`).

## Exact configuration (per task)
Each `configs/renji_task{A..G}_mscnet_v3.yaml` fully specifies architecture,
loss weights, optimiser and schedule. Key MSCNet settings:

| Field | Value |
|---|---|
| architecture | `mscnet_v3` |
| channels | `[32, 64, 128, 256, 512]` |
| bottleneck | `use_mamba: true`, `use_transformer: true`, heads `8` |
| wavelet | `use_wavelet: true`, `wavelet_levels: [0, 1]`, HF weight `3.0` |
| window attention | `window_attn_levels: [0, 1]` |
| losses | Charbonnier (primary) + SSIM `0.15` + MS-SSIM `0.1` + edge `0.05` + focal-frequency `0.05` + perceptual `0.02` + wavelet `0.1` |
| optimiser | AdamW, lr `2e-4`, wd `1e-4` |
| schedule | cosine, `T_max 200`, warmup 10, `eta_min 1e-6` |
| epochs | 200, batch size 2, mixed precision |

## Weight fingerprints
All reported metrics are bound to specific checkpoints via SHA-256:
- `checkpoints/CHECKSUMS.sha256`
- `checkpoints/weights_manifest.json`

Verify with:
```bash
python scripts/verify_weights.py --weights-dir <dir_with_granted_weights>
```

## End-to-end
```bash
TASK=A DATA_ROOT=/path/to/nifti_data bash scripts/reproduce.sh
```
Runs: fingerprint check → inference (`src.train.inference`) → metrics
(`src.eval.evaluate_full`). External validation via
`src.eval.external_validation`; ablations via `scripts/run_ablation.sh`.

## Redacted routines
The peer-review distribution redacts the wavelet transform, adaptive
cross-modal fusion and selective-SSM scan. With the unredacted sources
(released to editor/reviewers under `LICENSE`) plus the fingerprint-verified
weights, results reproduce deterministically.
