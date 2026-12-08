# Archive validation

An isolated extraction was checked on 8 December 2026 with Python 3.12,
NumPy 1.26.4, SciPy 1.14.1 and PyTorch 2.5.1+cu124 with its GPU disabled.
The supplemental code was run with no external PINNSLOPE_ARCHIVE setting.
The package's paths resolved to the extraction.

- Verified file hashes, frozen source receipts, analytic Gabor derivatives,
  and the frequency-space SSA numerical fixture.
- Rescored the historical two-initialization outputs from saved predictions.
- Rescored the five-seed comparison on four field lines and the mismatch
  synthetic family, and the two-seed mask sweep on three datasets. All
  seventeen generated mask-level metric CSVs matched the archived files
  byte for byte.
- Regenerated all eight summary CSVs. Every file matched byte for byte.
- Recomputed all five 4,000-update ablation cohorts. Their per-panel
  scores and pooled statistics matched exactly.
- Audited the 3,200-update synthetic orientation-control scores and
  regenerated the Figure 1 learning curves.

The archive includes training entry points and original experiment
settings. These release checks used recorded predictions. GPU training
and checkpoint-resume behavior were not rerun as part of packaging.
