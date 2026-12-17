# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""W3 v2 (handover B1+B2): formal 9-dataset Type-I/power table with MMDAgg.

Cells per dataset, R splits each, alpha=.05, H0: P == Q:
  a_asym   row split    + asymptotic NAMMD SE                      (legacy a)
  a_agg    row split    + MMDAgg permutation test (B1=499, B2=199)
  b_asym   group split  + row-level SE                             (legacy b)
  c_cluse  group split  + cluster-robust SE                        (legacy c)
  d_asym   group split  + group means, sigma_agg, asymptotic SE    (legacy d)
  d_agg    group split  + group means, MMDAgg (unequal group counts kept)
Power (R_pow reps, random-direction shift of the B side, delta in .10/.25/.50):
  a_agg_pow, d_agg_pow (MMDAgg) and d_asym_pow (legacy single-bandwidth asym).

Reuses the loaders and split helpers of w3_typei.py unchanged.  All randomness
derives from one seed per (dataset, rep) so the whole table is reproducible.
"""
import os
import sys
import time
import zlib
import numpy as np
import pandas as pd

sys.path.insert(0, P("nammd_exp"))
sys.path.insert(0, P("nammd_exp/w3"))
from nammd_core import mmd_nammd_equal, median_sigma, cluster_robust_se, dct_reject
from mmdagg_core import mmdagg_test
import w3_typei as W3                                   # loaders + helpers

OUT = P("output_nammd_exp/w3_formal_20261030")
os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05
R_TYPEI = 200
R_POWER = 100
DELTAS = (0.10, 0.25, 0.50)
B1, B2 = 499, 199
N_GRID = 10
SEED0 = 20261030

DATASETS = ["slag", "iron", "concrete", "airfoil", "energy",
            "realestate", "wine_red", "diabetes", "yacht"]


def run_dataset(X, g, name):
    off = zlib.crc32(name.encode()) % 100000     # deterministic per-dataset offset
    n = len(X)
    ug = np.unique(g)
    sigma0 = median_sigma(X, X)
    Xagg_all = W3.aggregate(X, g)
    sigma_agg = median_sigma(Xagg_all, Xagg_all)
    rms = float(np.sqrt((X.std(0) ** 2).mean()))
    keys = ["a_asym", "a_agg", "b_asym", "c_cluse", "d_asym", "d_agg"] \
        + [f"a_agg_pow{d:.2f}" for d in DELTAS] \
        + [f"d_agg_pow{d:.2f}" for d in DELTAS] \
        + [f"d_asym_pow{d:.2f}" for d in DELTAS]
    res = dict(dataset=name, n=n, n_groups=len(ug), **{k: 0 for k in keys})
    t0 = time.time()
    for r in range(R_TYPEI):
        rng = np.random.default_rng(SEED0 + off + 1000 * r)
        # ---- a: row split, both engines on the same partition -------------
        idx = rng.permutation(n)
        h = n // 2
        XA, XB = X[idx[:h]], X[idx[h:2 * h]]
        rr = mmd_nammd_equal(XA, XB, sigma0)
        if dct_reject(rr["nammd"], rr["se_nammd"], 0.0, ALPHA)[0]:
            res["a_asym"] += 1
        if mmdagg_test(XA, XB, B1=B1, B2=B2, n_grid=N_GRID,
                       seed=SEED0 + off + r)["reject"]:
            res["a_agg"] += 1
        # ---- b/c/d: group split -------------------------------------------
        XA2, gA, XB2, gB = W3.equalize_by_groups(X, g, rng)
        rr2 = mmd_nammd_equal(XA2, XB2, sigma0)
        if dct_reject(rr2["nammd"], rr2["se_nammd"], 0.0, ALPHA)[0]:
            res["b_asym"] += 1
        se_c = cluster_robust_se(XA2, XB2, sigma0, gA, gB)
        if dct_reject(rr2["nammd"], se_c, 0.0, ALPHA)[0]:
            res["c_cluse"] += 1
        dA, dB = W3.aggregate(XA2, gA), W3.aggregate(XB2, gB)
        if len(dA) != len(dB):                          # legacy d needs equal n
            m0 = min(len(dA), len(dB))
            dA_e = dA[rng.choice(len(dA), m0, replace=False)]
            dB_e = dB[rng.choice(len(dB), m0, replace=False)]
        else:
            dA_e, dB_e = dA, dB
        rr3 = mmd_nammd_equal(dA_e, dB_e, sigma_agg)
        if dct_reject(rr3["nammd"], rr3["se_nammd"], 0.0, ALPHA)[0]:
            res["d_asym"] += 1
        if mmdagg_test(dA, dB, B1=B1, B2=B2, n_grid=N_GRID,
                       seed=SEED0 + off + r + 500000)["reject"]:
            res["d_agg"] += 1
    # ---- power: shift the B side along a random direction ------------------
    for r in range(R_POWER):
        rng = np.random.default_rng(SEED0 + off + 100000 + 1000 * r)
        u = rng.normal(size=X.shape[1])
        u /= np.linalg.norm(u)
        # a_agg power: row split, row-level features
        idx = rng.permutation(n)
        h = n // 2
        XA, XB = X[idx[:h]], X[idx[h:2 * h]]
        for delta in DELTAS:
            if mmdagg_test(XA, XB + delta * rms * u, B1=B1, B2=B2,
                           n_grid=N_GRID, seed=SEED0 + off + r + 900000)["reject"]:
                res[f"a_agg_pow{delta:.2f}"] += 1
        # d_agg / d_asym power: group split, aggregate, shift before aggregation
        XA2, gA, XB2, gB = W3.equalize_by_groups(X, g, rng)
        dA = W3.aggregate(XA2, gA)
        iB = np.where(np.isin(g, gB))[0]
        for delta in DELTAS:
            XBs = X[iB] + delta * rms * u
            dBs = np.vstack([XBs[g[iB] == un].mean(0) for un in np.unique(g[iB])])
            if len(dBs) != len(dA):                     # legacy d needs equal n
                m0 = min(len(dA), len(dBs))
                dA_e = dA[rng.choice(len(dA), m0, replace=False)]
                dB_e = dBs[rng.choice(len(dBs), m0, replace=False)]
            else:
                dA_e, dB_e = dA, dBs
            if mmdagg_test(dA, dBs, B1=B1, B2=B2, n_grid=N_GRID,
                           seed=SEED0 + off + r + 800000)["reject"]:
                res[f"d_agg_pow{delta:.2f}"] += 1
            rr = mmd_nammd_equal(dA_e, dB_e, sigma_agg)
            if dct_reject(rr["nammd"], rr["se_nammd"], 0.0, ALPHA)[0]:
                res[f"d_asym_pow{delta:.2f}"] += 1
    res["sec"] = round(time.time() - t0, 1)
    return res


def main(datasets, r_typei=R_TYPEI, r_power=R_POWER, tag="_R200"):
    global R_TYPEI, R_POWER
    R_TYPEI, R_POWER = r_typei, r_power
    rows = []
    for name in datasets:
        if name == "slag":
            X, g, label = W3.load_slag()
        elif name == "iron":
            X, g, label = W3.load_iron()
        else:
            X, g, label = W3.load_public(name)
        print(f"[{label}] n={len(X)} groups={len(np.unique(g))}", flush=True)
        res = run_dataset(X, g, label)
        cols_t = ["a_asym", "a_agg", "b_asym", "c_cluse", "d_asym", "d_agg"]
        for c in cols_t:
            res[c + "_rate"] = round(res[c] / r_typei, 4)
        for c in keys_pow():
            res[c + "_rate"] = round(res[c] / r_power, 4)
        rows.append(res)
        done = {k: v for k, v in res.items() if k.endswith("_rate")}
        print("   ", done, f"({res['sec']}s)", flush=True)
    df = pd.DataFrame(rows)
    csv = os.path.join(OUT, f"w3_typeI_9datasets{tag}_mmdagg.csv")
    df.to_csv(csv, index=False)
    print("wrote", csv)
    show = (["dataset", "n", "n_groups"]
            + [c + "_rate" for c in
               ["a_asym", "a_agg", "b_asym", "c_cluse", "d_asym", "d_agg"]]
            + ["d_asym_pow0.25_rate", "d_agg_pow0.25_rate",
               "d_asym_pow0.50_rate", "d_agg_pow0.50_rate"])
    print(df[show].to_string(index=False))


def keys_pow():
    return ([f"a_agg_pow{d:.2f}" for d in DELTAS]
            + [f"d_agg_pow{d:.2f}" for d in DELTAS]
            + [f"d_asym_pow{d:.2f}" for d in DELTAS])


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "formal"
    if which == "quick":          # smoke test, two datasets, small R
        main(["slag", "energy"], r_typei=30, r_power=20, tag="_quick")
    else:
        main(DATASETS)
