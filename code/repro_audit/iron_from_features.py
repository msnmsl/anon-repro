# -*- coding: utf-8 -*-
"""Recompute the nine-row design-effect table (results/e1_real.csv) from data.

Two halves, one per data type:

  public 7 rows : from the public CSVs shipped in code/nammd_exp/w3/data/
  iron row      : from features/features_all.npz ALONE (industrial image-derived vectors,
                  grouped by physical sample id). No image is touched. This is the check that
                  answers "how do I know the iron numbers are real if you
                  cannot show the photographs".

Estimator (one-way random effects, per feature dimension, negative variance
components truncated at 0 -- the "mean, trunc" baseline of App. J.4):

  MSB = sum_i n_i (mu_i - mu)^2 / (G - 1)
  MSW = sum_i sum_j (x_ij - mu_i)^2 / (N - G)
  ICC = (MSB - MSW) / (MSB + (k_eff - 1) MSW),  k_eff = (N - sum n_i^2/N)/(G-1)
  DEFF = 1 + (N/G - 1) * mean(ICC)

Two group-size constants appear in the archived table and both are needed:
`k_eff` inside the ICC denominator uses the unequal-size correction above,
while DEFF scales by the plain mean group size N/G. Verified on realestate,
where the two differ (34.227 vs 34.5) and only this combination reproduces the
archived 0.163218 / 6.467803.

The slag row cannot be recomputed here: its feature table is not distributed.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.environ.get("REPO_ROOT", ".")  # project root, set when rerunning outside the package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _repro_paths as R                                        # noqa: E402

SUPP = R.ROOT
OUT = R.OUT
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(SUPP, "code", "nammd_exp"))
sys.path.insert(0, os.path.join(SUPP, "code", "nammd_exp", "w3"))


def icc_deff(X, g):
    """Per-dimension one-way ICC with negative components truncated, plus DEFF."""
    X = np.asarray(X, float)
    u, inv = np.unique(g, return_inverse=True)
    G, N = len(u), len(X)
    n_i = np.bincount(inv)
    k_mean = N / G                                   # plain mean group size
    if G == N:                                       # every row its own group
        return dict(N=int(N), G=int(G), k_eff=float(k_mean), icc_mean=0.0,
                    icc_median=0.0, deff=1.0)
    k_eff = (N - (n_i ** 2).sum() / N) / (G - 1)      # unequal-size correction
    means = np.vstack([X[inv == i].mean(0) for i in range(G)])
    grand = X.mean(0)
    msb = (n_i[:, None] * (means - grand) ** 2).sum(0) / (G - 1)
    msw = ((X - means[inv]) ** 2).sum(0) / (N - G)
    icc = (msb - msw) / (msb + (k_eff - 1) * msw)
    icc = np.clip(icc, 0.0, None)                     # truncation of the baseline
    return dict(N=int(N), G=int(G), k_eff=float(k_eff),
                icc_mean=float(icc.mean()), icc_median=float(np.median(icc)),
                deff=float(1.0 + (k_mean - 1.0) * icc.mean()))


def main():
    import w3_typei as W3

    ref = pd.read_csv(os.path.join(SUPP, "results", "e1_real.csv")).set_index("dataset")
    rows = []

    for ds in ["airfoil", "concrete", "diabetes", "energy", "realestate",
               "wine_red", "yacht"]:
        X, g, _ = W3.load_public(ds)
        r = icc_deff(X, g)
        r["dataset"] = ds
        r["source"] = f"code/nammd_exp/w3/data/{ds}.csv"
        rows.append(r)

    z = np.load(os.path.join(SUPP, "features", "features_all.npz"))
    r = icc_deff(z["features"], z["sample"])
    r["dataset"] = "iron"
    r["source"] = "features/features_all.npz['features'], ['sample']"
    rows.append(r)

    d = pd.DataFrame(rows).set_index("dataset")
    d["icc_mean_ref"] = ref.icc_mean
    d["deff_ref"] = ref.DEFF
    d["d_icc"] = (d.icc_mean - d.icc_mean_ref).abs()
    d["d_deff"] = (d.deff - d.deff_ref).abs()

    print(d[["N", "G", "k_eff", "icc_mean", "icc_mean_ref", "d_icc",
             "deff", "deff_ref", "d_deff"]].round(6).to_string())
    ok = bool((d.d_icc < 1e-5).all() and (d.d_deff < 1e-4).all())
    print("\nrecomputed rows match results/e1_real.csv:", ok)

    d.reset_index().to_csv(os.path.join(OUT, "e1_real_recomputed.csv"), index=False)
    json.dump(dict(all_ok=ok,
                   rows_checked=int(len(d)),
                   max_abs_d_icc=float(d.d_icc.max()),
                   max_abs_d_deff=float(d.d_deff.max()),
                   note="slag excluded: its feature table is not distributed"),
              open(os.path.join(OUT, "e1_real_recomputed.json"), "w",
                   encoding="utf-8"), indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
