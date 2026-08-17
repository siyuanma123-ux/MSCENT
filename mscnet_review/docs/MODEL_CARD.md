# Model Card — MSCNet

## Overview
- **Name:** MSCNet (Multi-Sequence Completion Network, architecture `mscnet_v3`).
- **Type:** 3-D cross-modal generative model for prostate mpMRI sequence
  completion and degraded-acquisition restoration.
- **Inputs:** any available subset of {T2W, DWI, ADC, T1W} as 1-channel 3-D
  volumes; **Output:** the requested target contrast (+ optional per-voxel
  uncertainty).
- **Parameters:** ~154 M per task-specific model.

## Intended use
- **Intended:** research investigation of cross-modal reconstruction as an
  adjunct to acquired prostate MRI; methods benchmarking.
- **Out of scope / prohibited:** autonomous clinical decision-making,
  diagnosis, or replacement of acquired sequences. **Not a medical device.**

## Training data
Institutional Ren Ji cohort + public PI-CAI; three-sequence train+val = 2,550
cases, plus PI-CAI train+val = 1,200 (pretraining pool 3,750). See
`docs/DATA_AVAILABILITY.md`.

## Evaluation
- Image metrics: PSNR, SSIM, MS-SSIM, LPIPS, MAE, FID.
- Lesion/clinical: lesion fidelity, boundary SSIM, PI-RADS agreement (weighted
  κ), csPCa detection AUC.
- Reader study: blinded 1,000-case non-inferiority (overall quality met NI for
  DWI/ADC/T2W, not T1W).
- Multicentre: locked 186-case three-hospital external cohort.

## Key results (main text)
- Ten-task mean SSIM **0.818** (MSCNet) vs **0.798** (strongest comparator).
- Diagnostic (200-case): AUC 0.860 acquired / 0.841 MSCNet / 0.797 baseline.

## Limitations
- T1W completion did not meet the reader-study non-inferiority margin and does
  not recover dynamic contrast kinetics.
- Retrospective evaluation; performance varies with scanner/field strength
  (a 1.5-T site is included precisely to probe this).

## Ethics
Retrospective, de-identified; approvals and controlled access described in
`docs/DATA_AVAILABILITY.md`. Uncertainty estimation and selective-prediction
thresholds are provided to flag low-confidence reconstructions.
