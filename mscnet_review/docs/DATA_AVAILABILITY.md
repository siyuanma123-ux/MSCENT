# Data Availability

## Public data
- **PI-CAI** (Prostate Imaging: Cancer AI) — publicly available via the Grand
  Challenge platform under its published data-use terms. Used for training and
  for the held-out completion test set (N = 276).

## Institutional data (controlled access)
- **Ren Ji Hospital** (Shanghai Jiao Tong University School of Medicine) — the
  primary institutional cohort (three-sequence and four-sequence subsets).
- Retrospective, fully de-identified prior to analysis. Ethics approval:
  Ren Ji Hospital Ethics Committee (**KY2018-212-s2**); patient consent waived
  owing to the retrospective design and de-identification.

## External validation cohort (controlled access)
Locked 186-case, three-hospital cohort used only for final transportability
assessment:

| Site | Hospital | N | Scanner | Field |
|---|---|---|---|---|
| A | Changhai Hospital, Naval Medical University | 72 | Siemens MAGNETOM Prisma | 3.0 T |
| B | Shanghai Second People's Hospital | 64 | Philips Ingenia | 3.0 T |
| C | Ningbo Hangzhou Bay Hospital | 50 | GE SIGNA Artist | 1.5 T |

## Access
Institutional and external-site data are not publicly redistributable due to
patient-privacy and ethics constraints. De-identified data may be shared with
the handling editor/reviewers for verification on reasonable request to the
corresponding author (G. Wu, danielrau@163.com), subject to a data-use
agreement and the originating ethics approvals.

## Derived artefacts
Manifests are plain CSV (see `scripts/make_manifest.py`); no protected health
information is stored in code, configs or manifests (case-level identifiers are
pseudonymised).
