# Reproducibility manifest — review 5 P2 additions

This file is appended to the supplement at review 5 / P2 to close the
reproducibility gaps B5 (missing scripts/results) and B2 (missing matched-FR
control). It maps the paper's headline numbers to scripts, seeds, and result
files. **No `main.tex` source file was modified.** Original files at the
project root were copied, not moved.

## 0. Environment

All numbers below were recomputed in this environment (Python 3.10.8, CPU only):

```
python 3.10.8
numpy 1.26.4   pandas 2.2.3   scipy 1.15.3
scikit-learn 1.7.2   matplotlib 3.10.8
```

Requirements are in `requirements.txt`. From the supplement root, scripts that
use the package path helper resolve data via `code/<group>/_paths.py`; set
`SUPP_ROOT` to the supplement root if the directory is relocated. The
`w3_typei` scripts need public CSVs (`airfoil.csv` is now shipped at
`code/nammd_exp/w3/data/airfoil.csv`); the restricted slag/iron raw data
(`res_common`) is not redistributable, as stated in the supplement README.

## 1. Key-number → script → result map

| Paper number | Script (in this package) | Result file | Seed / B | Status |
|---|---|---|---|---|
| Spearman 0.899 (9 pts), p=0.00097 | `code/theory_p1p3/e1_real.py` | `results/e1_real.csv` | deterministic | exact |
| 7-pt ρ=0.8469, asymptotic p=0.0162 | `code/theory_p1p3/e1_real.py` | `results/e1_real.csv` | deterministic | exact |
| 6-pt ρ=0.7537, asymptotic p=0.0835 | `code/theory_p1p3/e1_real.py` | `results/e1_real.csv` | deterministic | exact |
| **p_boot=0.050, 95% CI [−0.067,1.000]** (7 pts) | `code/theory_p1p3/repro/A_spearman_bootstrap_loo.py` | `code/theory_p1p3/repro/A1_spearman_bootstrap.csv` | B=20000, seed 20261118 (`SEED+1`) | **exact** |
| **p_boot=0.194** (6 pts) | same script | same CSV (row 3) | B=20000, seed 20261119 (`SEED+2`) | **exact** |
| p_boot=0.0017, CI[0.474,1.000] (9 pts) | same script | same CSV (row 1) | B=20000, seed 20261117 | exact |
| Full leave-one-out (9 rows, ρ 0.855–0.928) | same script | `code/theory_p1p3/repro/A2_leave_one_out.csv` | seeds 20261117+100+i | exact |
| ICC 4-estimator ρ∈[0.847,0.916]; DEFF ordering | `code/repro_audit/review4_p2_icc_analysis.py` | `results/repro_audit/review4_p2_icc_full.csv` | deterministic | exact to 1e-14 |
| slag 12/12, pair-level 95% CP CI [0.735,1], Fisher p=0.0012 | `code/repro_audit/p2_slag_null.py` | `results/repro_audit/slag_null.json` | deterministic | exact (pair-level archived output; the paper reports the cell-level exact 95% CI [0.398,1] over 4 cells and cell-level permutation p=0.026 as primary; [0.735,1]/p=0.0012 ignore within-cell correlation and are shown only as a reference) |
| **Review6 M2(a)** unified verdict: public 15/33=0.455, slag 12/12=1.000 | `code/repro_audit/p2_unified_verdict_check.py` (uses `m1_noise_floor_verdict_source.py`, byte-identical verdict) | `results/repro_audit/unified_verdict_check.json`, `unified_verdict_pairs.csv`, `verdict_condition_map.csv`, `floor_decomposition.json` | deterministic | exact (public = shipped per-cell table + same pair rule; 66/66 pair reconstruction) |
| δ∈{0.02,0.03,0.04}: 27/35, 31/35, 33/35; ε*=0.115/0.178/0.213 | `code/repro_audit/p2_delta_sens.py` | `results/repro_audit/delta_sens.json` | deterministic | exact |
| tab:eqsize AUC table (KS 0.97, PSI 0.88, W1 0.75 equal-size) | `code/nammd_exp/w1/w1_equal_size_control.py` | `results/nammd_exp/w1_equal_size_control/auc_results.csv` | 20261205 / 5000+s | exact (needs `res_common`, see §4) |
| **B2 matched-FR**: FR 0.0657/0.0967/0.1504 → ret 0.1281/0.2041/0.3436 | `code/theory_p1p3/repro/e3_baselines_matched_fr.py` | printed table (no file write) | RandomState(20261119), 200 grouped splits | **exact** |
| gate FR=0.0153, retention=0.053; distance F1 FR=0.298 | `code/theory_p1p3/e3_real.py`, `e3_baselines.py` | `results/e3_real.csv`, `results/e3_baselines.csv` | 20261109/20261119 | exact |
| hot-metal ridge-vs-released head audit: E5 4/21 comparable pairs (1 flip at δ=3/5), E6 2/24, 1/24, 0/24 flips; head gap −2.036 °C | `code/repro_audit/head_verdict_compare.py` | `results/repro_audit/head_verdict_{e5_pairs,e6_sensitivity,sanity}.csv`, `head_verdict_{summary.json,report.txt}` | deterministic (PCA/ridge seed 0) | exact given external `<EXTERNAL_DATA>/repro/out/points_*.csv` and project-root `output_nammd_exp/irontemp_domain_20261030/` |
| **Review10 M7** joint-recompute hierarchical bootstrap: ρ=0.811, 95% CI [0.628,0.920]; within-physical-sample permutation p<1e-4 | `code/repro_audit/hierarchical_boot.py` | `results/repro_audit/m7_hierarchical_boot.json`, `m7_hierarchical_boot_{conditions,rho_draws}.csv` | B=2000 boot / 20000 perm, seed 20261210 | new result (needs project-root `data/raw/`, `output_group_split_v3/`, `output_nammd_exp/features_all.npz`); recomputed NAMMD matches paper to 6.6e-4 |
| **Review11 P2-1** single-bandwidth permutation-matched power control (three-way asym / single-perm / MMDAgg, paired over R=100 reps) | `code/repro_audit/single_bandwidth_control.py` | `results/repro_audit/single_bandwidth_control.{json,csv}`, `single_bandwidth_control_replicates.csv` | SEED0=20261030 (same `w3_mmdagg.py` power loop), B1=499, B2=199, B3=30, alpha=.05, bootstrap seed 20261211 | **new control, no published table changed**; see §6 |
| **Review12 P2-1 / Review13 Q1** Nadeau--Bengio correction of Eq.(1): factor 2.25 in variance / 1.5 in SE, so the band threshold is $t_{\mathrm{crit}}\times1.5=4.1647$ (wider) and Δ*=0.109→0.1636; slag 11/12 and 12/12 unchanged, public floor 0.455 → **0.485 exact** (16/33) | `code/repro_audit/nb_correction_sensitivity.py` | `results/repro_audit/nb_correction_sensitivity.{json,csv}`, `nb_correction_sensitivity_slag.csv`, `nb_public_cell_tstats.csv` | deterministic | slag side **exact** (recomputed from `slag_percell.csv`, row-for-row match to `e3_slag_sweep_pairs.csv`); public side **exact** given the restricted `sweep_percell.csv` (33/33 archived bands reproduced; derived $|t|$ summary shipped), one-sided upper bound 0.515 if that table is absent; the earlier bracket [0.424,0.515] came from an inverted criterion and is void; see §7 |
| **Review12 P2-2** τ / band allowance sensitivity of the composite verdict (τ ∈ {0.05,…,0.20}, band ∈ {0,1,2}) | `code/repro_audit/tau_band_tolerance_sensitivity.py` | `results/repro_audit/tau_band_tolerance_sensitivity.{json,csv,tex}` | deterministic | exact from the shipped per-pair statistics (`w1_pairs.csv`, `slag_percell.csv`) |
| **Review12 P1-3** 8-point (wine\_red removed) ρ=0.8916, exact permutation p=0.0055, added as a column of `tab:icc-sens` | `code/repro_audit/icc8_robustness_row.py` | `results/repro_audit/icc8_robustness_row.{json,csv,tex}` | deterministic, 8! = 40320 permutations enumerated | exact (baseline 0.899/0.847 columns reproduce) |

## 2. The `p_boot` caliber — and why the auditor's iid recompute differs

**Where the script came from.** The `p_boot` numbers in the paper were produced
by `A_spearman_bootstrap_loo.py`, run on 2026-11-17 as part of the P1
robustness package (`p1_robustness_20261117/icml/` at the project root). That
script and its output CSVs were **not** copied into the earlier supplement,
which is exactly the B5 gap. For this release the script is copied verbatim to
`code/theory_p1p3/repro/A_spearman_bootstrap_loo.py` (an identical backup is in
`repro/original/`), together with `A1_spearman_bootstrap.csv`,
`A2_leave_one_out.csv`, `A3_icc_audit.csv` and `A_spearman_loo.png`. A fresh run
from the supplement reproduces `A1_spearman_bootstrap.csv` **bit for bit**.

**Exact mechanism.** The bootstrap is at the **dataset level**: the `n` rows of
`e1_real.csv` (9, then 7, then 6 datasets) are resampled **with replacement**
`B=20000` times, and each replicate recomputes Spearman ρ between
`predicted_size` and `observed_size`. Replicates with fewer than two distinct
x or y values are dropped (7-pt: 19993 valid; 6-pt: 19980). The 95% CI is the
2.5/97.5 percentile interval of the replicate ρ distribution. The reported
p-value is

```
p_boot = 2 * min( P(rho* <= 0), P(rho* >= 0) )
```

i.e. a **symmetric-tail mass of the bootstrap distribution about zero** — a
"does the CI exclude 0" sanity measure, **not** a permutation p-value under
H0: ρ=0. The three scenarios use consecutive seeds `SEED+j` with
`SEED=20261117` (j=0 for 9 pts, j=1 for 7 pts → 20261118, j=2 for 6 pts →
20261119). With those exact seeds the script returns:

| pts | ρ | asymptotic p | 95% bootstrap CI | p_boot |
|---|---|---|---|---|
| 9 | 0.8992 | 0.00097 | [0.474, 1.000] | 0.0017 |
| 7 | 0.8469 | 0.01620 | [−0.067, 1.000] | 0.0503 |
| 6 | 0.7537 | 0.08352 | [−0.091, 1.000] | 0.1937 |

**Auditor's iid recompute (p=0.0248, CI [0.167,1.000]) — the caliber gap.**
The auditor used `seed=20261119` for the 7-point case. In this script 20261119
is the **6-point** scenario's seed; the 7-point scenario uses 20261118. With
seed 20261119 the same iid dataset bootstrap gives CI [0.167, 1.000] and
`P(rho* <= 0) = 0.0249` (one-sided tail ≈ the auditor's 0.0248), whereas the
paper uses seed 20261118 and the **two-sided** `2*min(...)` tail = 0.0503.
So the discrepancy is two small, fully identified convention differences —
(a) a different seed in the scenario sequence, and (b) one-sided vs. two-sided
tail definition — **not** a different resampling scheme. Both calculations are
dataset-level iid bootstraps over the same 7 points. Re-running the shipped
script with the paper's seeds reproduces 0.0503 / [−0.067,1.000] exactly; the
auditor's 0.0248 / [0.167,1.000] is reproduced by the identical code with
`seed=20261119` and the one-sided tail. The `p_boot=0.050` claim should be read
as "borderline under a conservative bootstrap sanity check", not as a strict
significance test.

## 3. B2 matched-FR control — protocol

The paper's Table `tab:baselines` compares a F1-tuned distance threshold
(joint FR = 0.298, ≈19× the gate's 0.0153) with the conformal gate
(FR=0.0153, retention=0.053) at **unequal** risk — an unfair comparison. The
new script `code/theory_p1p3/repro/e3_baselines_matched_fr.py` gives the
fair-risk frontier: it caps the distance threshold on the calibration sources
at a target joint FR and measures the achieved joint FR / retention on the
test sources, over the same 200 source-level resamples (seed 20261119, alpha
0.10 block, min_p reference row 0.8245/0.5929/0.7157 — matched exactly).

```
target joint FR   achieved joint FR   retention
        0.000            0.0657          0.1281
        0.030            0.0967          0.2041
        0.100            0.1504          0.3436
```

Even the tightest cap (0.000 on calibration) lands at test FR 0.0657; joining
(0,0) to (0.0657,0.1281) gives retention ≈0.030 at FR=0.0153, **below the
gate's 0.053**. The gate therefore still dominates on the equal-risk frontier.
Caveat: shifting the threshold forfeits the α-level coverage guarantee (as
already stated in the paper for the anchor-only matched-FR comparison), so
this is a frontier comparison, not a valid-coverage claim.

## 4. Reproduce commands

```bash
# From the supplement root:
cd <supplement_root>

# 1) p_boot (dataset-level bootstrap, exact paper numbers)
python code/theory_p1p3/repro/A_spearman_bootstrap_loo.py
#   rewrites code/theory_p1p3/repro/A1_spearman_bootstrap.csv (bit-identical)

# 2) B2 matched-FR frontier (prints the table in §3; read-only)
python code/theory_p1p3/repro/e3_baselines_matched_fr.py

# 3) slag 12/12 + delta sensitivity (package-adapted, write into results/repro_audit/)
python code/repro_audit/p2_slag_null_pkg.py
python code/repro_audit/p2_delta_sens_pkg.py

# 3b) Review6 M2(a): one shared verdict on both floors + post-hoc two-channel split
python code/repro_audit/p2_unified_verdict_check.py

# 4) ICC 4-estimator sensitivity — needs the full project workspace because
#    w3_typei.load_slag() imports the restricted 'res_common' module:
cd <project_root>
SUPP_ROOT=<project_root> python review4_p2_icc_analysis.py
#   writes review4_p2_icc_full.csv (copy shipped in results/repro_audit/)

# 5) tab:eqsize — same restricted-data dependency; run from project root:
cd <project_root>
python w1_equal_size_control.py
#   writes output_nammd_exp/w1_equal_size_control/*.csv

# 6) hot-metal head audit (needs external released point CSVs at
#    <EXTERNAL_DATA>/repro/out/{east,west}/points_*_{val,test}.csv and the
#    project-root output_nammd_exp/irontemp_domain_20261030/ artifacts):
cd <supplement_root>
python code/repro_audit/head_verdict_compare.py
#   writes results/repro_audit/head_verdict_*.{csv,json,txt}

# 7) Review10 M7: hierarchical bootstrap, BOTH distance and error recomputed
#    needs the full project workspace (raw images + checkpoints):
cd <project_root>
SUPP_ROOT=<project_root> python icml2027_supplement/code/repro_audit/hierarchical_boot.py
#   writes results/repro_audit/m7_hierarchical_boot.{json,csv} (~2 min, CPU)

# 8) Review11 P2-1: single-bandwidth permutation-matched power control
cd <supplement_root>
python code/repro_audit/single_bandwidth_control.py --datasets airfoil,diabetes
#   or omit --datasets for all nine datasets (~20 min, CPU)
#   writes results/repro_audit/single_bandwidth_control.{json,csv} and
#   single_bandwidth_control_replicates.csv
```

## 5. What reproduces exactly vs. approximately

- **Exact (bit-for-bit or to all printed digits):** p_boot 0.0503 / CI
  [−0.067,1.000] and 0.1937; the B2 matched-FR table; slag 12/12, Fisher
  p=0.001169, CP lower 0.7354; δ sensitivity 27/31/33 and ε* values; the
  `min_p` reference row 0.8245/0.5929/0.7157; the tab:eqsize AUC table.
- **Exact up to last-digit float noise (~1e-14):** the ICC full table
  (e.g. DEFF 0.20721256624912948 vs ...945). This is a numpy-version
  rounding artifact, not a numeric difference; all reported 3-decimal
  numbers are unchanged.
- **Different caliber (both reproducible, not contradictions):** p_boot
  one-sided 0.0248 with seed 20261119 vs. paper's two-sided 0.0503 with seed
  20261118 — see §2.
- **Not redistributable (results published, script needs external data):**
  `w1_equal_size_control.py` and `review4_p2_icc_analysis.py` import
  `res_common` from the restricted slag-manuscript bundle. Their exact result
  files are published in `results/nammd_exp/w1_equal_size_control/` and
  `results/repro_audit/`, and the scripts are copied verbatim; re-running
  requires a workspace with that bundle, exactly as for the already-shipped
  `e12_slag_domain.py`.
- **New control, no published number changed:** the Review11 P2-1 table below
  adds three cells (asymptotic / single-bandwidth permutation / MMDAgg) over
  the same R=100 replicates. The first and third counts reproduce
  `output_nammd_exp/w3_formal_20261030/w3_typeI_9datasets_R200_mmdagg.csv`
  exactly, including the reviewer's Fisher p values.

## 6. Review11 P2-1: single-bandwidth permutation-matched control

The paper's tab:power-app compares cell `d_asym` (asymptotic SE) with cell
`d_agg` (MMDAgg, multi-bandwidth permutation), so calibration and bandwidth
aggregation change together. The new script reruns the `w3_mmdagg.py` power
loop with an added third cell:

* same `R_POWER=100`, `SEED0=20261030`, per-dataset CRC offset, random shift
  direction `u`, group split, `equalize_by_groups`, and group-mean aggregation;
* same permutation budget `B1=499`, `B2=199`, `B3=30`, `alpha=0.05`, same seed
  per replicate, same bisection level correction;
* the only removed step is the max across bandwidths: the test uses one
  bandwidth `h_med = median(adaptive_bandwidths(X,Y,n_grid=10))`, i.e. the
  geometric mid-point of the very grid MMDAgg uses on that split.

Counts are out of 100 paired replicates. Ratios are MMDAgg over the single
bandwidth; CIs are paired percentile bootstraps (10000 resamples of the 100
replicates, seed 20261211, denominator floored at one replicate).

| Dataset | delta | asym | single-perm | MMDAgg | ratio (95% CI) | McNemar p (MMDAgg better) |
|---|---|---:|---:|---:|---:|---:|
| slag | 0.25 | 2 | 12 | 22 | 1.83 [1.15, 3.38] | 0.015 |
| concrete | 0.25 | 6 | 18 | 100 | 5.56 [3.85, 9.09] | <1e-4 |
| yacht | 0.25 | 13 | 18 | 92 | 5.11 [3.62, 8.45] | <1e-4 |
| airfoil | 0.25 | 4 | 9 | 13 | 1.44 [0.88, 2.80] | 0.145 |
| diabetes | 0.25 | 5 | 27 | 16 | 0.59 [0.37, 0.85] | 0.999 |
| wine_red | 0.25 | 64 | 90 | 92 | 1.02 [0.94, 1.11] | 0.395 |
| airfoil | 0.50 | 23 | 38 | 53 | 1.39 [1.11, 1.82] | 0.005 |

At the headline shift (0.25), the matched control removes most of the gap on
the two datasets named by the reviewer: airfoil 9/100 and diabetes 27/100
already exceed the asymptotic 4/100 and 5/100, while MMDAgg is 13/100 and
16/100. Aggregation remains a real effect on slag, concrete and yacht at that
shift. The honest reading is dataset- and shift-dependent, not a uniform
3 to 17 fold gain attributable to aggregation alone. Iron, energy and
realestate add no aggregation signal (ratios 1.20, 1.33 and 1.00 at 0.25 with
CIs covering one); their asymptotic power is unchanged or spurious.

The reviewer's one-sided Fisher tests are reproduced from the same counts:
airfoil 4 to 13 gives p=0.0199, diabetes 5 to 16 gives p=0.0096.

Caveats: the single bandwidth is a grid-median choice, not an oracle optimum;
R=100 gives wide intervals; the bootstrap resamples replicates, so shared
split-level randomness is retained. Public CSVs are shipped only for airfoil;
the script falls back to `<project_root>/nammd_exp/w3/data/` for the other six,
and slag/iron require the same restricted local workspace as the originals.

## 7. Review 12 P2 additions (Nadeau--Bengio, allowance grid, 8-point row)

**7.1 Nadeau--Bengio correction of Eq.(1).** The band test of Eq.(1) compares
the mean fold-level paired difference against $t_{0.975,4}\,\mathrm{sd}(d)/\sqrt5$.
Treating the five folds as independent ignores the overlap of the training sets;
Nadeau and Bengio (2003) inflate the variance of the mean difference to
$(1/K+1/(K-1))\sigma^2$, which at $K=5$ is $2.25\times$ the naive value, i.e.
$1.5\times$ in the standard error. The corrected criterion reads
$|\bar d|\le t_{0.975,4}\,\mathrm{sd}(d)\sqrt{1/5+1/4}$, and the tolerance of
Eq.(delta) scales by the same $1.5$: $0.109\to0.1636$.

`code/repro_audit/nb_correction_sensitivity.py` re-derives both versions.
The slag side is recomputed end to end from `results/nammd_exp/slag_domain_20261030/slag_percell.csv`
and reproduces the shipped pair table exactly (band, $\Delta\tau$, keep\_all all
match row for row): the subsampling control stays at $11/12=0.917$ and the
same-size null stays at $12/12=1.000$. These two are invariant to the direction
of the correction, and in fact to the threshold itself: across the $15$ slag
cells the largest $|t|$ among in-band candidates is $0.607$ and the smallest
among out-of-band candidates is $5.909$, so any threshold in $(0.61,5.91)$ gives
the same band counts; the one failing subsampling pair fails on the $\tau$
channel ($|\Delta\tau|=0.133>0.10$), not on the band.
The public floor is recomputable from the shipped `sweep_percell.csv`
(sha256 845db651864ab960c6fd3243e1e05c9418757fd96a45ca1c2fc7cfe15505fb6a),
which `code/repro_audit/end_to_end_public.py --stage pairs` rebuilds into the
66 archived pairs with 66/66 agreement; it can also be regenerated from the
seven public CSVs. Because the corrected threshold only widens the band,
$1\le\mathrm{band}_{\mathrm{orig}}\le\mathrm{band}_{NB}\le 9$: the corrected threshold $4.1647$ can only *admit*
candidates, so nothing is forced at pair level (a forced band pass would need
$\min(\mathrm{band}_P,\mathrm{band}_Q)\ge8$, which no cell here reaches, and a
forced fail is impossible because both cells can rise to the nine-model
ceiling). Two readings are therefore reported.
(i) *Exact*: at analysis time the per-cell table was available on the author's
machine; recomputing the naive band counts from it reproduces all $33$ archived
pairs bit for bit (33/33), which licenses recomputing the corrected bands too.
The corrected floor is $16/33=0.485$ (cluster SE $0.139$, 95\% CI $[0.21,0.76]$;
mean band per cell $2.39\to3.09$, with $19$ of $42$ cells up, $23$ flat and $0$
down, i.e. the monotone direction holds on every cell). The derived per-cell,
per-model paired-$t$ values -- no raw rows -- are shipped as
`results/repro_audit/nb_public_cell_tstats.csv` (336 rows, 23 kB) and reproduce
every band count from the two thresholds alone.
(ii) *One-sided bound* if that table is unavailable: only
`keep_all` $_{NB}\le$ `keep_best` $\wedge$ `keep_tau` $=0.515$
($17$ of $33$) survives, with no non-trivial lower bound, because relaxing the
band pushes every cell toward the ceiling and so compresses band gaps.

An earlier version of the script divided $t_{\mathrm{crit}}$ by $1.5$ instead of
multiplying it, i.e. it used a *stricter* band ($|\bar d|\le t\,\mathrm{sd}(d)
\sqrt{1/5}/\sqrt{1.5}$) and hence the opposite monotonicity
($\mathrm{band}_{NB}\le\mathrm{band}_{\mathrm{orig}}$); the bracket it produced,
$[0.424,0.515]$, is void and is retained in the JSON only under `superseded`.
A local rebuild of the public sweep with the documented protocol is
included behind `--rebuild` for completeness but does **not** reproduce the
archived band counts (library-version drift, scikit-learn 1.7.2 and xgboost
3.2.0 here), so it is never used as a point estimate.

**7.2 Allowance grid.** `code/repro_audit/tau_band_tolerance_sensitivity.py`
sweeps the two margins that Table 17 never varied, using the per-pair $|\Delta\tau|$
and band gap already shipped in `results/nammd_exp/w1_20261030/w1_pairs.csv` and
the slag per-cell file. Composite retention moves with the $\tau$ allowance:
public same-size re-run $11,12,15,17,19,20$ of $33$ at
$\tau\le0.05,0.08,0.10,0.12,0.15,0.20$, slag subsampling control
$8,9,11,11,12,12$ of $12$, and band allowance $0/1/2$ moves the public floor
$10,15,16$ of $33$. At the published point ($\tau\le0.10$, band $\le1$) both
reproduce the printed $0.455$ and $0.917$. One boundary detail: the type-A pair
`diabetes n=300 sub_seed 1` has $|\Delta\tau|=0.1$ to float precision, whose
unrounded value is marginally above the allowance, so the archived flags
(15/33) rather than a `<=` test on the rounded CSV column (16/33) are used.

**7.3 Eight-point column.** `code/repro_audit/icc8_robustness_row.py` adds the
`wine_red`-removed column to `tab:icc-sens`: $\rho=0.8916$ with an exact
permutation $p=0.0055$ (all $8!=40320$ orderings enumerated; the asymptotic
$t$ approximation would print $0.0029$). The two published columns reproduce
($0.899$ over nine rows, $0.847$ over seven) and the median-ICC estimators give
$0.9157$ over the same eight rows, so the added column does not depend on the
estimator choice.
