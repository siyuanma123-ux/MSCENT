# Model Weights — Provenance and Controlled Access

**Manuscript:** *A cross-modal generative model for incomplete and degraded prostate MRI with multicentre clinical validation*
**Model:** MSCNet (architecture `mscnet_v3`)

---

## Why the weight files are not in this package

The trained MSCNet checkpoints (≈1.7 GB each) are the primary asset behind every
quantitative result in the manuscript. To protect them during peer review while
still allowing full verification, this package ships **cryptographic fingerprints
only** (`CHECKSUMS.sha256`, `weights_manifest.json`), not the binaries.

A SHA-256 hash uniquely and irreversibly identifies each checkpoint: it is
computationally infeasible to produce a different checkpoint with the same hash.
This lets us prove, at any later date, exactly which weights generated the
reported numbers — and lets us demonstrate authorship/priority if the work is
rejected and the method later appears elsewhere.

## What the fingerprints commit to

| Logical name | Task | Inputs → Target | SHA-256 (first 16) | Trained (UTC) |
|---|---|---|---|---|
| `mscnet_taskA_...best.pt` | A | T2+ADC → DWI | `eea4c261e34c1ce4` | 2026-04-06 01:09 |
| `mscnet_taskB_...best.pt` | B | T2+DWI → ADC | `db7351b4dbe5bbd3` | 2026-04-06 09:36 |
| `mscnet_taskC_...best.pt` | C | ADC+DWI → T2W | `24649520a5476cc7` | 2026-04-06 10:34 |
| `mscnet_taskC_...altL1.pt`| C | ADC+DWI → T2W (alt objective) | `9b8bb9f12ece8620` | 2026-04-04 19:36 |

Full 64-character hashes are in `CHECKSUMS.sha256` and `weights_manifest.json`.

## Controlled access for editors / reviewers

The complete checkpoints can be made available to the handling editor and
assigned reviewers, on request and under the confidential peer-review license
(`../LICENSE`), by one of:

1. a time-limited private download link issued by the corresponding author; or
2. a private, access-controlled repository (e.g. a private Zenodo record) whose
   DOI and access token are supplied to the editor.

On acceptance, the weights and the currently redacted code will be deposited in
a public archive under a DOI and released under a permissive research license.

## Verifying a checkpoint you have been granted

```bash
# macOS / Linux
shasum -a 256 mscnet_taskA_T2+ADC-to-DWI_best.pt
# compare the printed hash against CHECKSUMS.sha256
```

Any mismatch means the file is **not** the checkpoint used in the manuscript.
