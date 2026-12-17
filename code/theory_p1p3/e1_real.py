# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""E1 real: predict the 9-benchmark Type-I gradient from ICC/DEFF.

Observed sizes: output_nammd_exp/w3_formal_20261030/w3_typeI_9datasets_R200_mmdagg.csv
Loaders: nammd_exp/w3/w3_typei.py (slag, iron, 7 public datasets)

Run: python theory_p1p3/e1_real.py
Outputs: theory_p1p3/results/e1_real.csv, e1_real.png
"""
import csv
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
sys.path.insert(0, P("nammd_exp"))
sys.path.insert(0, P("nammd_exp/w3"))
import w3_typei as W3  # noqa: E402

ALPHA = 0.05
OBS_CSV = P("output_nammd_exp/w3_formal_20261030/w3_typeI_9datasets_R200_mmdagg.csv")


def load_all():
    data = {}
    data["slag"] = W3.load_slag()
    data["iron"] = W3.load_iron()
    for name in ["airfoil", "concrete", "energy", "realestate", "wine_red", "diabetes", "yacht"]:
        data[name] = W3.load_public(name)
    return data


def icc_per_dim(X, g):
    """One-way random-effects ICC for each feature dimension."""
    ug, counts = np.unique(g, return_counts=True)
    G = len(ug)
    N = len(g)
    if G <= 1 or N <= G:
        return np.zeros(X.shape[1])
    grand = X.mean(axis=0)
    ss_between = np.zeros(X.shape[1])
    ss_within = np.zeros(X.shape[1])
    for u, n_u in zip(ug, counts):
        idx = np.where(g == u)[0]
        mu = X[idx].mean(axis=0)
        ss_between += n_u * (mu - grand) ** 2
        ss_within += ((X[idx] - mu) ** 2).sum(axis=0)
    df_b = G - 1
    df_w = N - G
    ms_b = ss_between / df_b
    ms_w = ss_within / df_w
    n0 = (N - (counts ** 2).sum() / N) / (G - 1)
    var_b = np.maximum((ms_b - ms_w) / max(n0, 1e-12), 0.0)
    icc = var_b / (var_b + ms_w + 1e-12)
    return icc


def predicted_size(G, k_eff, rho, N):
    """Eq. (4) / main.tex L124: P1 mean-difference size with finite-arm bias
    correction. Two arms of G/2 groups each give n_arm = N/2 rows per arm;
    the row-level pooled variance has E[S_p^2] = sigma^2 * c_bias, so the
    naive t is inflated by sqrt(DEFF / c_bias). Same convention as
    e1_size.predicted_size and e7_mmd_size_ordering.p1_size.
    """
    deff = 1.0 + (k_eff - 1.0) * rho
    if G <= 2 or N <= G:
        return ALPHA
    crit = stats.t.ppf(1 - ALPHA / 2, N - 2)
    n_arm = 0.5 * N
    c_bias = (n_arm - deff) / (n_arm - 1.0)
    return 2.0 * stats.t.sf(crit / np.sqrt(deff / c_bias), G - 2)


obs = pd.read_csv(OBS_CSV)
name_map = {"slag(F3,proprietary)": "slag", "iron(512d,proprietary)": "iron"}
obs["dataset_key"] = obs["dataset"].map(lambda s: name_map.get(s, s))
obs = obs.set_index("dataset_key")

data = load_all()
rows = []
for name, (X, g, label) in data.items():
    G = len(np.unique(g))
    N = len(X)
    k_eff = N / G
    icc = icc_per_dim(np.asarray(X, float), np.asarray(g))
    icc_mean = float(np.mean(icc))
    icc_median = float(np.median(icc))
    deff = 1.0 + (k_eff - 1.0) * icc_mean
    pred = predicted_size(G, k_eff, icc_mean, N)
    observed = float(obs.loc[name, "b_asym_rate"]) if name in obs.index else np.nan
    rows.append({"dataset": name, "N": N, "G": G, "k_eff": k_eff,
                 "icc_mean": icc_mean, "icc_median": icc_median, "DEFF": deff,
                 "predicted_size": pred, "observed_size": observed,
                 "label": label})
    print(f"{name:10s} N={N:5d} G={G:5d} k={k_eff:5.2f} ICC={icc_mean:.3f} "
          f"DEFF={deff:5.2f} pred={pred:.3f} obs={observed:.3f}")

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "e1_real.csv"), index=False, encoding="utf-8-sig")

valid = out.dropna(subset=["observed_size"])
rho, p = stats.spearmanr(valid["predicted_size"], valid["observed_size"])
pear = np.corrcoef(valid["predicted_size"], valid["observed_size"])[0, 1]
print(f"\nSpearman(pred, obs) = {rho:.3f} (p={p:.3f}); Pearson = {pear:.3f}")

plt.figure(figsize=(5.2, 4.6))
plt.scatter(valid["predicted_size"], valid["observed_size"], s=40)
for _, r in valid.iterrows():
    plt.annotate(r["dataset"], (r["predicted_size"], r["observed_size"]),
                 fontsize=7, xytext=(4, 3), textcoords="offset points")
lim = max(valid["predicted_size"].max(), valid["observed_size"].max()) * 1.05
plt.plot([0, lim], [0, lim], "k--", lw=0.8)
plt.xlabel("P1 predicted size (ICC/DEFF)")
plt.ylabel("observed size (W3, cell b)")
plt.title(f"E1 real: 9 benchmarks (Spearman={rho:.2f})")
plt.tight_layout()
plt.savefig(os.path.join(RES, "e1_real.png"), dpi=170)
plt.close()
print("saved", os.path.join(RES, "e1_real.csv"))
