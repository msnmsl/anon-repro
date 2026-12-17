# De-identification map (public release)

This file records the **rules** used to de-identify the public release. It
contains no real plant identifiers. Only anonymized labels are listed.

## Furnace-label rule

Five plant furnaces are referred to in the public release exclusively by
anonymous codes. The substitution is a fixed one-to-one relabelling applied
to every text file (code, result tables, documentation):

| Public code | Original plant label |
|---|---|
| F1 | withheld (plant identifier) |
| F2 | withheld (plant identifier) |
| F3 | withheld (plant identifier) |
| F4 | withheld (plant identifier) |
| F5 | withheld (plant identifier) |

The mapping is positional and one-to-one; it preserves all cross-file joins
(e.g. `P_3furn→F1+F2` denotes a three-furnace reference set with F1 and F2
held together). No reverse mapping is distributed.

## Dataset-label rule

Dataset keys that embedded plant sample sizes were relabelled, consistently
in code and in every result table:

- `slag(F3,...)` → `slag(F3,proprietary)`
- `iron(512d,...)` → `iron(512d,proprietary)`

Counts embedded in descriptive text were generalized to
`industrial, counts withheld` / `proprietary plant dataset with grouped
furnace-time structure`. Structural sample-size columns in result tables are
retained so that published statistics remain traceable; see the release report
for the open item on those columns.

## Files moved out of the public package

The following files were removed from the release tree and placed in a
restricted companion archive (local / institutional sharing only; not on the
public repository). Reasons follow the source audit.

| File | Reason |
|---|---|
| anonymously cited in-progress manuscript (PDF, withheld) | Reports plant-specific dataset sizes and real furnace labels in anonymous cover |
| `results/e5_labelfree_perimage.csv` | 2,376 per-image industrial silicon labels |
| `results/nammd_exp/irontemp_domain_20261030/anchor_table.csv` | Per-timestamp hot-metal temperature labels with exact production times |
| `results/nammd_exp/irontemp_domain_20261030/e5_irontemp_predictions.csv` | 834 per-timestamp temperature truth/prediction rows |
| `results/nammd_exp/x4_sample_predictions.csv` | 396 per-sample industrial truth/prediction rows |
| `features/features_all.npz` | Industrial image-derived features; theoretical inversion risk |
| `features/features_east.npz` | Industrial image-derived features with production timestamps |
| `features/features_west.npz` | Industrial image-derived features with production timestamps |
| `features/sanity_test_features.npz` | Subset of the industrial feature bank |
| `features/x1_feature_bank.npz` | Industrial perturbation feature bank |
| `features/x1_feature_bank_full.npz` | Industrial perturbation feature bank (largest file) |

`features/mmd_var_ratio_probe.npy` is synthetic and stays in the public package.

## Consequence for reproduction

Removing the six feature matrices breaks the no-image reproduction chain for
the iron / hot-metal rows (`code/repro_audit/iron_from_features.py` and related
scripts). Those scripts remain in the package for use with the restricted
archive. Public benchmarks and aggregate tables are unaffected.
