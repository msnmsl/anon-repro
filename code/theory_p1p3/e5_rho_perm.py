# -*- coding: utf-8 -*-
"""Significance of the headline NAMMD/|dMAE| rank correlation (+0.874).

The 35 iron-vision conditions are not independent draws: they are 35 perturbations
of the same 11 physical samples (six images each).  A permutation test that treats
the conditions as exchangeable is therefore optimistic.  We report three checks:

  (a) standard permutation over all 35 conditions (the optimistic reference);
  (b) family-stratified permutation, which permutes labels only inside each
      perturbation family and keeps the between-family structure fixed;
  (c) cluster bootstrap over the 11 physical samples, recomputing each
      condition's sample MAE from per-sample predictions while holding NAMMD
      fixed (NAMMD is a condition-level statistic and cannot be recomputed
      per sample without re-extracting features).

Run: python theory_p1p3/e5_rho_perm.py
Output: theory_p1p3/results/e5_rho_perm.json
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

X4 = os.path.join(PROJ, "output_nammd_exp", "x4_domain_error.csv")
PER = os.path.join(PROJ, "output_nammd_exp", "x4_sample_predictions.csv")

B_PERM = 200_000
B_BOOT = 20_000
SEED = 20261119

d = pd.read_csv(X4, encoding="utf-8-sig")
d = d[d["condition"] != "baseline"].copy().reset_index(drop=True)
x = d["nammd_mean"].to_numpy(float)
y = np.abs(d["delta_sample_mae"].to_numpy(float))
fam = d["family"].to_numpy()
n = len(x)
rho_obs = float(spearmanr(x, y).statistic)
print(f"n conditions = {n}; rho = {rho_obs:.4f}; families = "
      f"{dict(pd.Series(fam).value_counts())}")

rng = np.random.RandomState(SEED)

# (a) standard permutation: conditions treated as exchangeable
cnt = 0
for _ in range(B_PERM):
    if abs(spearmanr(x, rng.permutation(y)).statistic) >= abs(rho_obs) - 1e-12:
        cnt += 1
p_std = (cnt + 1) / (B_PERM + 1)
print(f"(a) standard permutation p = {p_std:.2e}")

# (b) family-stratified permutation: shuffle within family only
groups = [np.where(fam == f)[0] for f in np.unique(fam)]
cnt = 0
for _ in range(B_PERM):
    yp = y.copy()
    for g in groups:
        yp[g] = rng.permutation(y[g])
    if abs(spearmanr(x, yp).statistic) >= abs(rho_obs) - 1e-12:
        cnt += 1
p_fam = (cnt + 1) / (B_PERM + 1)
print(f"(b) family-stratified permutation p = {p_fam:.2e}")

# (c) cluster bootstrap over physical samples.
# Recompute the per-condition sample MAE on resampled samples; baseline is
# recomputed on the same resample so that delta keeps its paired meaning.
per = pd.read_csv(PER, encoding="utf-8-sig")
per["ae"] = (per["pred"] - per["true"]).abs()
conds = list(d["condition"])
mat = np.column_stack([
    per[per["condition"] == c].set_index("sample")["ae"].reindex(
        sorted(per["sample"].unique())).to_numpy()
    for c in ["baseline"] + conds
])
samples = np.array(sorted(per["sample"].unique()))
assert mat.shape == (len(samples), n + 1), mat.shape
print(f"per-sample matrix {mat.shape}; samples {samples.tolist()}")

rhos = []
for _ in range(B_BOOT):
    ix = rng.randint(0, len(samples), len(samples))
    mb = mat[ix].mean(axis=0)
    dsub = mb[1:] - mb[0]
    r = spearmanr(x, np.abs(dsub)).statistic
    if np.isfinite(r):
        rhos.append(r)
rhos = np.asarray(rhos)
lo, hi = np.percentile(rhos, [2.5, 97.5])
frac_pos = float(np.mean(rhos > 0))
print(f"(c) sample-cluster bootstrap rho = {rhos.mean():.3f} "
      f"95% CI [{lo:.3f}, {hi:.3f}]; P(rho>0) = {frac_pos:.4f}")

# Effective sample size implied by the family clustering (Kish-style):
# m = n / (1 + (m_bar - 1) * rho_intra), estimated by a random-effects ANOVA
# on the within-family centered y ranks.
rank_y = pd.Series(y).rank().to_numpy(float)
grand = rank_y.mean()
ss_b = sum(len(g) * (rank_y[g].mean() - grand) ** 2 for g in groups)
ss_w = sum(((rank_y[g] - rank_y[g].mean()) ** 2).sum() for g in groups)
df_b, df_w = len(groups) - 1, n - len(groups)
ms_b, ms_w = ss_b / df_b, ss_w / df_w
m_bar = (n - sum(g ** 2 for g in [len(g) for g in groups]) / n) / (len(groups) - 1)
rho_intra = max(0.0, (ms_b - ms_w) / (ms_b + (m_bar - 1) * ms_w))
n_eff = n / (1 + (m_bar - 1) * rho_intra)
print(f"within-family ICC(y rank) = {rho_intra:.3f}; "
      f"m_bar = {m_bar:.2f}; implied n_eff = {n_eff:.1f}")

out = {
    "n_conditions": n, "rho_observed": rho_obs, "seed": SEED,
    "standard_permutation": {"B": B_PERM, "p": p_std},
    "family_stratified_permutation": {"B": B_PERM, "p": p_fam,
                                      "families": {str(k): int(v) for k, v in
                                                   pd.Series(fam).value_counts().items()}},
    "sample_cluster_bootstrap": {"B": B_BOOT, "n_samples": len(samples),
                                 "rho_mean": float(rhos.mean()),
                                 "ci95": [float(lo), float(hi)],
                                 "frac_positive": frac_pos},
    "family_icc_y_rank": float(rho_intra), "implied_n_eff": float(n_eff),
}
with open(os.path.join(RES, "e5_rho_perm.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("saved", os.path.join(RES, "e5_rho_perm.json"))
