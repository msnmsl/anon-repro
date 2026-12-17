# -*- coding: utf-8 -*-
"""M6: sensitivity of the DEFF ordering to unequal group sizes.

P1 is derived for equal k: DEFF = 1 + (k-1) rho. Table 1 plugs in k_eff = N/G,
which is exactly the arithmetic mean group size k_bar = N/G. Under unequal
group sizes the equal-k formula understates DEFF because it omits size
dispersion. The Kerry--Bland correction replaces k_bar by the size-biased
mean (CV^2 + 1) * k_bar = sum(k_i^2) / sum(k_i):

    DEFF_KB = 1 + [ (CV^2 + 1) * k_bar - 1 ] * rho

with k_bar the arithmetic mean cluster size and CV the coefficient of variation
of the cluster sizes. This script recomputes DEFF for the seven public
benchmarks with both formulas and checks whether the ordering of datasets by
predicted size survives. The two in-house domains (slag, iron) are left out:
their group keys come from res_common and a feature archive rather than from a
crossdomain CSV, and the manuscript sentence is scoped to the public seven.

Run: python theory_p1p3/m6_deff_unequal.py
Output: theory_p1p3/results/m6_deff_unequal.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(ROOT, "nammd_exp"))
sys.path.insert(0, os.path.join(ROOT, "nammd_exp", "w3"))
import w3_typei as W3

DATASETS = ["airfoil", "concrete", "energy",
            "realestate", "wine_red", "diabetes", "yacht"]
# ICC values as printed in Table 1 (one-way random-effects estimate); the two
# zero-controls have k_eff = 1, so their DEFF is 1 whatever rho is.
ICC = dict(airfoil=0.835, concrete=0.875, energy=0.659, realestate=0.163,
           wine_red=1.000, diabetes=0.000, yacht=0.000)

rows = []
for name in DATASETS:
    try:
        X, g, _ = W3.load_public(name)
    except Exception as exc:
        print(f"{name:12s} load failed: {exc}")
        continue
    # g is a string group key (a concatenation of the non-repeated design
    # columns), not an integer label; value_counts handles both forms.
    sizes = pd.Series(g).value_counts().to_numpy()
    N = int(sizes.sum())
    G = int(len(sizes))
    k_eff = N / G
    k_bar = float(sizes.mean())
    cv = float(sizes.std(ddof=0) / k_bar)
    rho = ICC[name]
    deff_eff = 1.0 + (k_eff - 1.0) * rho
    deff_kb = 1.0 + ((cv ** 2 + 1.0) * k_bar - 1.0) * rho
    rows.append(dict(dataset=name, N=N, G=G, k_eff=k_eff, k_bar=k_bar,
                     cv_sizes=cv, ICC=rho, DEFF_table=deff_eff,
                     DEFF_KB=deff_kb, ratio=deff_kb / deff_eff))
    print(f"{name:12s} G={G:4d} k_eff={k_eff:6.2f} k_bar={k_bar:7.2f} "
          f"CV={cv:5.2f} DEFF={deff_eff:6.2f} KB={deff_kb:7.2f} "
          f"ratio={deff_kb/deff_eff:5.2f}")

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "m6_deff_unequal.csv"), index=False,
           encoding="utf-8-sig")

# Diagnostic only: ICC alone does not order DEFF across datasets, because
# DEFF = 1 + (k_eff - 1) * rho also moves with k_eff. The claim carried into
# the paper is the rank agreement between the two DEFF columns (below), not
# this correlation. ICC values here must match Table 1 of the manuscript.
nz = out[out.ICC > 0]
for col in ("DEFF_table", "DEFF_KB"):
    r, p = spearmanr(nz.ICC, nz[col])
    print(f"Spearman(ICC, {col}) over {len(nz)} nonzero-ICC datasets: "
          f"rho={r:+.3f}, p={p:.4g}")

# Rank agreement between the two DEFF columns themselves
r, p = spearmanr(out.DEFF_table, out.DEFF_KB)
print(f"Spearman(DEFF_table, DEFF_KB) over {len(out)} datasets: "
      f"rho={r:+.3f}, p={p:.4g}")
print("saved", os.path.join(RES, "m6_deff_unequal.csv"))
