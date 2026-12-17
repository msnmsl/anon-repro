# Post-hoc re-analysis scripts (App. J.2 / J.3)

These are the review-4 P2 re-analysis scripts named in Appendix J.2 (slag
zero-drift 12/12) and J.3 (ICC estimator sensitivity), plus the δ-sensitivity
table. Original files were kept at the project root; copies are shipped here.

| Script | Result | Runs from supplement? |
|---|---|---|
| `review4_p2_icc_analysis.py` | `results/repro_audit/review4_p2_icc_full.csv` | No — needs restricted `res_common` |
| `p2_slag_null.py` (verbatim) | `results/repro_audit/slag_null.json` | No — absolute paths to old workspace |
| `p2_slag_null_pkg.py` (adapted) | same | **Yes** — package-relative via `_paths` |
| `p2_delta_sens.py` (verbatim) | `results/repro_audit/delta_sens.json` | No — absolute paths to old workspace |
| `p2_delta_sens_pkg.py` (adapted) | same | **Yes** — package-relative via `_paths` |

The `_pkg.py` variants are byte-identical in logic to the verbatim originals;
only the three path constants at the top were changed to use `_paths.P`, so
they read and write inside this package. Both were verified to reproduce the
shipped JSON files exactly (all keys equal).

`review4_p2_icc_analysis.py` imports `w3_typei.load_slag()`, which needs the
restricted `res_common` module from the slag-manuscript data bundle that is
not redistributable. To reproduce that table, run the verbatim script from the
full project workspace with `SUPP_ROOT` pointing there:

```
cd <project_root>
SUPP_ROOT=<project_root> python review4_p2_icc_analysis.py
```

The result CSV is shipped at `results/repro_audit/review4_p2_icc_full.csv`.
The narrative write-ups `review4_p2_icc.md` and `review4_p2_data.md` are also
included under `results/repro_audit/`. This is the one table in the paper whose
*generating code* cannot be re-run from the package; its *output* is shipped, so
the numbers in the paper stay checkable, and we label the gap rather than hide it.

---

# Verification scripts (review 13 / Q6)

These four close the loop from "result table" back to "raw public CSV". They are
path-automatic: `_repro_paths.py` finds the package root by looking for a
directory that holds both `results/` and `features/`, so none of them needs a
constant edited before it runs.

| Script | What it proves | Runtime |
|---|---|---|
| `number_ledger.py` | every headline number in the paper is recomputed from a shipped table; 28/28 entries match | ~5 s |
| `iron_from_features.py` | the whole `results/e1_real.csv` (8 rows) is recomputed from the CSVs and from `features/features_all.npz`; iron row matches to 0.0, so the iron results do not need the images | ~30 s |
| `data_fingerprints.py` | sha256 + row/column counts for all 7 public CSVs, the per-cell MAE tables, the 7 feature matrices, and all 90+ result tables | ~30 s |
| `end_to_end_public.py --stage pairs` | `sweep_percell.csv` -> 66 pairs -> `w1_pairs.csv` recreated identically (66/66 rows, max distance deviation 4.5e-12, no keep-flag disagreement), giving 15/33 = 0.455 | ~4 min |
| `end_to_end_public.py --stage sweep` | `code/nammd_exp/w3/data/*.csv` -> the 14-cell per-cell MAE table, 9450/9450 rows to machine precision | ~12 min |
| `_probe_protocol.py` | the protocol reconstruction checked on one full cell (225 fits) before the full sweep | ~15 s |

Supporting artefacts land in `results/repro_audit/`: `number_ledger.{json,csv}`,
`e1_real_recomputed.{json,csv}`, `data_fingerprints.{json,csv}`,
`iron_feature_colstats.csv`, `end_to_end_public.json`, `w1_pairs_regen.csv`,
`sweep_percell_regen.csv`.

Two things the package does not ship, and why:

* the original industrial images (partner data agreement). Every number computed
  from them is reproduced from `features/*.npz`, whose per-column statistics are
  published in `iron_feature_colstats.csv`;
* the raw slag composition table (same agreement). Its per-cell MAE table
  `results/nammd_exp/slag_domain_20261030/slag_percell.csv` is shipped and is what
  the verdicts consume, so 11/12 and 12/12 are recomputable.

One thing that was lost rather than withheld: the script that originally wrote
`sweep_percell.csv` no longer exists. `sweep_regen.py` reconstructs it; the
reconstruction is validated row by row against the archived table rather than
asserted.

No paper source was modified by these additions.
