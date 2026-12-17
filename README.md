# Supplementary material: Zero-Drift Retention Baselines and the Limits of Distance-Based Verdict Reuse

Anonymous submission. This package contains the code, aggregate statistical
figures, and the result tables behind every number in the paper. It contains
only aggregate statistical figures and no raw industrial images.

## Contents

```
code/nammd_exp/        NAMMD and MMDAgg implementations, domain studies (w1-w3), feature extraction
code/theory_p1p3/      Scripts for the reported experiments (e1-e7), the DEFF and min_p studies (m5, m6)
results/               CSV/JSON result tables, mirroring the paper's tables
results/nammd_exp/     Raw result tables of the domain studies
features/              Synthetic probe array + note (industrial matrices withheld)
figures/make_fig_p2.py Regenerates the sliced-W1 vs. delta-MAE scatter
REDACTION_MAP.md   De-identification rules and restricted-file manifest
features/README.md Feature-data availability note
```

The paper cites an anonymously authored, concurrently submitted work
(Sec.~2.1, `resprotocol`). The manuscript is withheld from this public
release because it reports plant-specific dataset sizes and site furnace
identifiers. It is described in the paper only as an anonymous text result;
see `REDACTION_MAP.md` for the de-identification rules.

Script-to-claim map (also listed in Appendix J of the paper):

| Script | Claim |
|---|---|
| `e1_size.py` | synthetic size inflation under group splitting (seed 20261109) |
| `e1_real.py` | DEFF order on the nine grouped benchmarks (seven public, two industrial) |
| `e2_real.py`, `e2_transfer.py` | distance vs. error inflation on the 35 perturbations |
| `e3_real.py`, `e3_baselines.py` | gate calibration, source-level and pair-level arms |
| `e3_recal.py` | per-source anchor recalibration (Figure 2) |
| `e3_c2st_full.py` | 35-condition C2ST bank |
| `e3_weighted.py` | weighted-conformal arm (seed 20261118) |
| `e3_anchor_only_baseline.py` | paired anchor-only comparison (seed 20261109) |
| `e3_hhat_ablation.py` | score-regressor feature ablation |
| `e4_eps_holdout.py` | held-out epsilon study |
| `e5_labelfree.py`, `e5_rho_perm.py` | label-free statistics (seed 20261119) |
| `e6_theory.py` | theorem verifications (seed 20261120) |
| `e7_mmd_size_ordering.py` | MMD-size ordering check (seed 20261120) |
| `m5_minp_ablation.py`, `m6_deff_unequal.py` | min_p and unequal-group DEFF studies |

## Data

This public release ships no raw industrial images and no industrial feature
matrices. Aggregate column statistics for the iron-silicon feature bank remain
available at `results/repro_audit/iron_feature_colstats.csv`, and the only
binary array under `features/` is `mmd_var_ratio_probe.npy`, a synthetic array
regenerable with `code/theory_p1p3/_probe_mmd_var_ratio.py` (seed 20261120).

The six industrial feature matrices and four row-level result tables listed in
`REDACTION_MAP.md` have been moved to a restricted companion archive available
on request, subject to the industrial data agreement. Consequently the
"no-image" reproduction of the iron / hot-metal rows (for example
`code/repro_audit/iron_from_features.py`) requires that restricted archive;
from this public package those rows are available only as aggregate tables and
column statistics. All seven public benchmarks, all aggregate verdicts, and
the headline numbers traced by `NUMBER_LEDGER.md` remain reproducible here.

## Environment

Python 3.10+, CPU only. Install with:

```
pip install -r requirements.txt
```

## Running

Scripts read paths from constants near the top of each file. This release uses
relative paths under the package root; if you move the package, update `BASE` /
`PROJ` at the top of the script you run. Example:

```
python code/theory_p1p3/e1_size.py
python code/theory_p1p3/m6_deff_unequal.py
```

All experiments use fixed seeds and run on CPU. Outputs are written next to the
script or into `results/`.

### Verification scripts (no path editing needed)

The five scripts under `code/repro_audit/` that start with `_repro_paths` as
their path source resolve the package root themselves (first ancestor holding
both `results/` and `features/`), so they run from an unpacked copy without
editing constants. Override with `SUPP_ROOT=<dir>` if needed.

```
python code/repro_audit/number_ledger.py        # 28 headline numbers, ~5 s
python code/repro_audit/iron_from_features.py   # requires restricted feature archive
python code/repro_audit/data_fingerprints.py    # requires restricted feature archive
python code/repro_audit/end_to_end_public.py --stage pairs   # 15/33 = 0.455, ~4 min
python code/repro_audit/end_to_end_public.py --stage sweep   # public CSV -> per-cell, ~12 min
python code/repro_audit/end_to_end_public.py --stage all     # both, ~16 min
```

`--stage pairs` reads `results/nammd_exp/w1_20261030/sweep_percell.csv`, which
this package ships, and rebuilds `w1_pairs.csv` identically. `--stage sweep`
does not read it at all: it refits the nine candidates on the seven public CSVs.

## Notes

- `torch` / `torchvision` are needed only by the C2ST and feature-extraction
  scripts; the tabular experiments need `numpy`, `pandas`, `scipy`, `scikit-learn`.
- `PIL` is needed only to read images, which this package does not ship.
- Reported numbers use the seeds listed above; re-running should reproduce the
  CSV files bit-for-bit on the same library versions.
