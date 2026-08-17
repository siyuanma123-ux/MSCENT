# MSCNet — code packages overview

Code for the manuscript *"A cross-modal generative model for incomplete and
degraded prostate MRI with multicentre clinical validation"*, provided in two
coordinated distributions.

## `mscnet_review/` — for the editor and reviewers
- Complete, runnable implementation.
- MSCNet forward pass verified working (wavelet, cross-modal fusion and
  Mamba-attention modules included).
- Trained weights provided via controlled access (private link / private
  Zenodo DOI), with identity confirmed by SHA-256 fingerprints.
- Provided under `mscnet_review/LICENSE`.
- Satisfies the journal's code-availability requirement.

## `mscnet/` — public distribution
- Same code, with the three core routines withheld until publication.
- The full public release (complete code + weights) follows upon acceptance.

## Weights (both packages)
Weight binaries are not embedded here. Fingerprints are in
`*/checkpoints/CHECKSUMS.sha256` and `weights_manifest.json`; the access process
is described in `*/checkpoints/PROVENANCE.md`. Verify any provided `.pt` file
with `python scripts/verify_weights.py --weights-dir <dir>`.
