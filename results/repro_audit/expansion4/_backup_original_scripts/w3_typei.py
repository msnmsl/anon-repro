# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""W3: Type-I inflation of distributional closeness testing under group structure.

Four cells per dataset (R splits each, alpha=.05, H0: NAMMD<=0):
  a  row-split    + row-SE          -> nominal baseline (~.05)
  b  group-split  + row-SE          -> the leakage cell (iron pilot: .68-.77)
  c  group-split  + cluster-robust SE
  d  group-split  + per-group mean aggregation
Power cost of calibration: cells b and d under a random-direction shift of the
second half, delta in {0.10, 0.25} feature-SD units.

Datasets: slag (industrial, counts withheld, F3 features), iron (industrial, counts withheld,
ResNet-512d), public 7 (crossdomain_data, groups recoverable from features).
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, P("nammd_exp"))
from nammd_core import mmd_nammd_equal, median_sigma, cluster_robust_se, dct_reject

MANU = P("external/slag_manuscript")
OUT = P("output_nammd_exp")
os.makedirs(OUT, exist_ok=True)
R_SPLIT = 100
R_POWER = 50
ALPHA = 0.05

def zscore(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-8)

def load_slag():
    sys.path.insert(0, MANU)
    import res_common
    df = res_common.load_data()
    cols = res_common.SCHEMES["F3"]
    X = df[cols].to_numpy(float)
    g = df["group"].to_numpy()
    return zscore(X), g, "slag(F3,proprietary)"

def load_iron():
    z = np.load(P("output_nammd_exp/features_all.npz"))
    return zscore(z["features"].astype(float)), z["sample"].astype(str), "iron(512d,proprietary)"

def _data_path(name):
    """Repo-local copy first (nammd_exp/w3/data), external project as fallback."""
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", name + ".csv")
    if os.path.exists(local):
        return local
    return os.path.join(MANU, "_data", "crossdomain_data", name + ".csv")


def load_public(name):
    df = pd.read_csv(_data_path(name))
    y = df["target"].to_numpy(float)
    X = df.drop(columns=["target"]).to_numpy(float)
    if name == "concrete":     # 7 mix columns; Age is the repeat axis
        key = df.iloc[:, :7].astype(str).agg("|".join, axis=1)
    elif name == "airfoil":    # design cols 1-4; frequency (col 0) is the repeat axis
        key = df.iloc[:, 1:5].astype(str).agg("|".join, axis=1)
    elif name == "energy":     # x1..x4 geometry; orientation/glazing within-building
        key = df.iloc[:, 1:5].astype(str).agg("|".join, axis=1)
    elif name == "realestate": # col 0 is "No"; col 1 is the date (12 half-month bands)
        key = df.iloc[:, 1].astype(str)
    elif name == "wine_red":   # full chemistry vector
        key = pd.DataFrame(X).astype(str).agg("|".join, axis=1)
    else:                      # diabetes, yacht: every row its own unit
        key = pd.Series(np.arange(len(df)).astype(str))
    return zscore(X), key.to_numpy(), name

def equalize_by_groups(X, g, rng):
    """Split groups in half, drop whole groups to balance, then trim rows."""
    ug = np.unique(g)
    perm = rng.permutation(ug)
    half = len(perm) // 2
    gA, gB = perm[:half], perm[half:2 * half]
    iA = np.where(np.isin(g, gA))[0]
    iB = np.where(np.isin(g, gB))[0]
    while len(iA) > len(iB) and len(gA) > 5:
        drop = rng.choice(gA); gA = gA[gA != drop]
        iA = np.where(np.isin(g, gA))[0]
    while len(iB) > len(iA) and len(gB) > 5:
        drop = rng.choice(gB); gB = gB[gB != drop]
        iB = np.where(np.isin(g, gB))[0]
    if len(iA) > len(iB):
        iA = rng.choice(iA, size=len(iB), replace=False)
    elif len(iB) > len(iA):
        iB = rng.choice(iB, size=len(iA), replace=False)
    return X[iA], g[iA], X[iB], g[iB]

def aggregate(X, g):
    ug = np.unique(g)
    return np.vstack([X[g == u].mean(0) for u in ug])

def run_dataset(X, g, name, n_shift=(0.10, 0.25)):
    n = len(X)
    sigma0 = median_sigma(X, X)
    # bandwidth on the aggregated scale (group-mean points are much farther
    # apart than rows; reusing sigma0 there starves the calibrated test of power)
    Xagg_all = aggregate(X, g)
    sigma_agg = median_sigma(Xagg_all, Xagg_all)
    rms = float(np.sqrt((X.std(0) ** 2).mean()))
    res = dict(dataset=name, n=n, n_groups=len(np.unique(g)),
               a_rej=0, b_rej=0, c_rej=0, d_rej=0,
               b_typeI_pow=0, d_typeI_pow=0,
               **{f"b_pow_{d:.3f}": 0 for d in (0.10, 0.25)},
               **{f"d_pow_{d:.3f}": 0 for d in (0.10, 0.25)})
    rng = np.random.default_rng(20261029)
    ug = np.unique(g)
    for r in range(R_SPLIT):
        # a: row split
        idx = rng.permutation(n)
        h = n // 2
        XA, XB = X[idx[:h]], X[idx[h:2 * h]]
        rr = mmd_nammd_equal(XA, XB, sigma0)
        if dct_reject(rr["nammd"], rr["se_nammd"], 0.0, ALPHA)[0]:
            res["a_rej"] += 1
        # b/c/d: group split
        XA2, gA, XB2, gB = equalize_by_groups(X, g, rng)
        rr2 = mmd_nammd_equal(XA2, XB2, sigma0)
        if dct_reject(rr2["nammd"], rr2["se_nammd"], 0.0, ALPHA)[0]:
            res["b_rej"] += 1
        se_c = cluster_robust_se(XA2, XB2, sigma0, gA, gB)
        if dct_reject(rr2["nammd"], se_c, 0.0, ALPHA)[0]:
            res["c_rej"] += 1
        dA, dB = aggregate(XA2, gA), aggregate(XB2, gB)
        if len(dA) != len(dB):  # row-balancing does not balance group counts
            m0 = min(len(dA), len(dB))
            dA = dA[rng.choice(len(dA), m0, replace=False)]
            dB = dB[rng.choice(len(dB), m0, replace=False)]
        rr3 = mmd_nammd_equal(dA, dB, sigma_agg)
        if dct_reject(rr3["nammd"], rr3["se_nammd"], 0.0, ALPHA)[0]:
            res["d_rej"] += 1
    # power under a random-direction shift of the second half
    for r in range(R_POWER):
        idx = rng.permutation(n)
        h = n // 2
        XA, XB = X[idx[:h]].copy(), X[idx[h:2 * h]].copy()
        u = rng.normal(size=X.shape[1]); u /= np.linalg.norm(u)
        rr_b = mmd_nammd_equal(XA, XB, sigma0)
        if dct_reject(rr_b["nammd"], rr_b["se_nammd"], 0.0, ALPHA)[0]:
            res["b_typeI_pow"] += 1
        dA, dB = aggregate(XA, np.arange(h)), aggregate(XB, np.arange(h))
        # NOTE: aggregate on row indices -- each row is its own "group" here,
        # so aggregation is a no-op for power rows; use group-aware below instead
        for delta in n_shift:
            XB2 = XB + delta * rms * u
            rr = mmd_nammd_equal(XA, XB2, sigma0)
            if dct_reject(rr["nammd"], rr["se_nammd"], 0.0, ALPHA)[0]:
                res[f"b_pow_{delta:.3f}"] += 1
    # group-aware power for the aggregated cell
    for r in range(R_POWER):
        XA2, gA, XB2, gB = equalize_by_groups(X, g, rng)
        u = rng.normal(size=X.shape[1]); u /= np.linalg.norm(u)
        dA, dB = aggregate(XA2, gA), aggregate(XB2, gB)
        if len(dA) != len(dB):
            m0 = min(len(dA), len(dB))
            dA = dA[rng.choice(len(dA), m0, replace=False)]
            dB = dB[rng.choice(len(dB), m0, replace=False)]
        rr_d = mmd_nammd_equal(dA, dB, sigma0)
        if dct_reject(rr_d["nammd"], rr_d["se_nammd"], 0.0, ALPHA)[0]:
            res["d_typeI_pow"] += 1
        for delta in n_shift:
            idxB = np.where(np.isin(g, gB))[0]
            XBs = X[idxB] + delta * rms * u
            # keep the same group aggregation pattern
            gg = g[idxB]
            dBs = np.vstack([XBs[gg == un].mean(0) for un in np.unique(gg)])
            if len(dBs) != len(dA):
                dBs = dBs[rng.choice(len(dBs), len(dA), replace=False)]
            rr = mmd_nammd_equal(dA, dBs, sigma_agg)
            if dct_reject(rr["nammd"], rr["se_nammd"], 0.0, ALPHA)[0]:
                res[f"d_pow_{delta:.3f}"] += 1
    return res

def main(datasets):
    rows = []
    for name in datasets:
        if name == "slag":
            X, g, label = load_slag()
        elif name == "iron":
            X, g, label = load_iron()
        else:
            X, g, label = load_public(name)
        print(f"[{label}] n={len(X)} groups={len(np.unique(g))}", flush=True)
        res = run_dataset(X, g, label)
        res.update(a_typeI=res["a_rej"] / R_SPLIT, b_typeI=res["b_rej"] / R_SPLIT,
                   c_typeI=res["c_rej"] / R_SPLIT, d_typeI=res["d_rej"] / R_SPLIT,
                   b_pow10=res["b_pow_0.100"] / R_POWER, d_pow10=res["d_pow_0.100"] / R_POWER,
                   b_pow25=res["b_pow_0.250"] / R_POWER, d_pow25=res["d_pow_0.250"] / R_POWER)
        rows.append(res)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    df = pd.DataFrame(rows)
    cols = ["dataset", "n", "n_groups", "a_typeI", "b_typeI", "c_typeI", "d_typeI",
            "b_pow10", "d_pow10", "b_pow25", "d_pow25"]
    df = df[cols]
    df.to_csv(OUT + r"\w3_typei.csv", index=False)
    print(df.round(3).to_string(index=False))

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if which == "pilot":
        main(["slag", "iron"])
    else:
        main(["concrete", "airfoil", "energy", "realestate", "wine_red", "diabetes", "yacht"])
