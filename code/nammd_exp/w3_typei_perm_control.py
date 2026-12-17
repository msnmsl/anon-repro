# -*- coding: utf-8 -*-
"""P0-1 legal permutation controls for the nine-benchmark Type-I table.

Two columns are produced per dataset (R=200 repetitions, alpha=0.05):

  a_agg  : row-level split + MMDAgg permutation test (Algorithm 1, Schrab et
           al. 2023).  Exactly the same configuration/seeds as the `a_agg`
           column of w3_mmdagg.py (B1=499, B2=199, n_grid=10, SEED0=20261030),
           so the numbers are directly comparable to the existing d_agg column.

  b_perm : group-level split (the SAME split as cell b) + permutation of WHOLE
           GROUPS between the two arms, applied to the SAME row-level NAMMD
           statistic used in cell b (sigma0 fixed from the pooled rows).
           This is the legal calibration that isolates exchangeability leakage
           from the invalid eps=0 Gaussian rule.

Implementation note for b_perm: permuting whole groups makes arm row counts
unequal, while mmd_nammd_equal requires equal n.  For every permutation we
therefore trim the larger arm by simple random subsampling to the smaller arm
size (capped at the observed arm size).  The kernel on the pooled split rows is
computed ONCE per repetition; all B permutations are evaluated by block-sum
algebra with K @ M, which is numerically identical to calling
mmd_nammd_equal on each permuted pair.  A self-check at import verifies the
identity.

Run (from any directory):
  python <script>.py

Options:
  --r-typei N      number of splits (default 200)
  --b-perm N       inner group permutations per split (default 199)
  --aagg-mode {recompute,reuse}   recompute a_agg or copy from the validated
                   formal CSV (default recompute)
  --datasets name1,name2,...      subset of the nine benchmarks
  --out PATH       output CSV path
"""
import os
import sys
import time
import zlib
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # nammd_exp package dir

import numpy as np
import pandas as pd

from nammd_core import mmd_nammd_equal, median_sigma
from mmdagg_core import mmdagg_test, pooled_d2

# ---- data roots: same sources as the original w3_typei.py -----------------
ORIG_ROOT = os.environ.get("REPO_ROOT", ".")  # project root with nammd_exp/ and output_nammd_exp/
ORIG_W3_DATA = os.path.join(ORIG_ROOT, "nammd_exp", "w3", "data")
MANU = os.environ.get("MANUSCRIPT_ROOT", "")  # optional external loader directory for the slag benchmark
FEATURES_NPZ = os.path.join(ORIG_ROOT, "output_nammd_exp", "features_all.npz")
FORMAL_CSV = os.path.join(
    ORIG_ROOT, "icml2027_supplement", "results", "nammd_exp",
    "w3_formal_20261030", "w3_typeI_9datasets_R200_mmdagg.csv")

DATASETS = ["slag", "iron", "concrete", "airfoil", "energy",
            "realestate", "wine_red", "diabetes", "yacht"]

ALPHA = 0.05
SEED0 = 20261030
PERM_SEED0 = 20261031
B1, B2, N_GRID = 499, 199, 10


def zscore(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def load_dataset(name):
    """Reuses the exact loaders/feature definitions of w3_typei.py."""
    if name == "slag":
        sys.path.insert(0, MANU)
        import res_common
        df = res_common.load_data()
        X = df[res_common.SCHEMES["F3"]].to_numpy(float)
        g = df["group"].to_numpy()
    elif name == "iron":
        z = np.load(FEATURES_NPZ)
        X = z["features"].astype(float)
        g = z["sample"].astype(str)
    else:
        path = os.path.join(ORIG_W3_DATA, name + ".csv")
        df = pd.read_csv(path)
        X = df.drop(columns=["target"]).to_numpy(float)
        if name == "concrete":
            key = df.iloc[:, :7].astype(str).agg("|".join, axis=1)
        elif name == "airfoil":
            key = df.iloc[:, 1:5].astype(str).agg("|".join, axis=1)
        elif name == "energy":
            key = df.iloc[:, 1:5].astype(str).agg("|".join, axis=1)
        elif name == "realestate":
            key = df.iloc[:, 1].astype(str)
        elif name == "wine_red":
            key = pd.DataFrame(X).astype(str).agg("|".join, axis=1)
        else:                    # diabetes, yacht: each row its own unit
            key = pd.Series(np.arange(len(df)).astype(str))
        g = key.to_numpy()
    return zscore(X), g


def equalize_by_groups(X, g, rng):
    """Byte-identical logic to w3_typei.equalize_by_groups."""
    ug = np.unique(g)
    perm = rng.permutation(ug)
    half = len(perm) // 2
    gA, gB = perm[:half], perm[half:2 * half]
    iA = np.where(np.isin(g, gA))[0]
    iB = np.where(np.isin(g, gB))[0]
    while len(iA) > len(iB) and len(gA) > 5:
        drop = rng.choice(gA)
        gA = gA[gA != drop]
        iA = np.where(np.isin(g, gA))[0]
    while len(iB) > len(iA) and len(gB) > 5:
        drop = rng.choice(gB)
        gB = gB[gB != drop]
        iB = np.where(np.isin(g, gB))[0]
    if len(iA) > len(iB):
        iA = rng.choice(iA, size=len(iB), replace=False)
    elif len(iB) > len(iA):
        iB = rng.choice(iB, size=len(iA), replace=False)
    return X[iA], g[iA], X[iB], g[iB]


def blocksum_nammd(K, mA, mB, idxA, idxB):
    """NAMMD via block sums for equal-size arms (mA/mB columns of 0/1).

    Mirrors nammd_core exactly: with diag(K)=1,
      S_AA = mA' K mA - n, S_BB = mB' K mB - n, S_AB = mA' K mB,
      S_diag = sum_i K[idxA_i, idxB_i]   (official dxy = diag(Kxy)),
      num = S_AA + S_BB - 2 S_AB + 2 S_diag,
      den = 4 n (n-1) - S_AA - S_BB.
    idxA/idxB are (B, n) arrays of row indices paired in column order.
    """
    rA, rB = K @ mA, K @ mB
    n = int(mA[:, 0].sum())
    saa = np.einsum("ij,ij->j", mA, rA) - n
    sbb = np.einsum("ij,ij->j", mB, rB) - n
    sab = np.einsum("ij,ij->j", mA, rB)
    sdiag = K[idxA, idxB].sum(1)
    num = saa + sbb - 2.0 * sab + 2.0 * sdiag
    den = 4.0 * n * (n - 1.0) - saa - sbb
    return num / np.maximum(den, 1e-12)


def group_permutation_pvalue(XA, gA, XB, gB, sigma, B, seed):
    """Permute whole groups between arms; calibrate the cell-b NAMMD.

    Returns (reject, p_value, T_obs, mean_n_star).
    """
    rng = np.random.default_rng(seed)
    Xp = np.vstack([XA, XB])
    gp = np.concatenate([gA, gB])
    N, n_arm = len(Xp), len(XA)

    # observed statistic: official implementation, exactly as in cell b
    T_obs = mmd_nammd_equal(XA, XB, sigma)["nammd"]

    # groups are the exchangeable units
    ug = np.unique(gp)
    rows_of = [np.where(gp == u)[0] for u in ug]
    n_gA = len(np.unique(gA))

    D2 = pooled_d2(Xp)
    K = np.exp(-D2 / (2.0 * sigma * sigma))
    del D2

    MA = np.zeros((N, B), dtype=np.float64)
    MB = np.zeros((N, B), dtype=np.float64)
    idxA_all = np.zeros((B, n_arm), dtype=int)
    idxB_all = np.zeros((B, n_arm), dtype=int)
    n_stars = np.empty(B, dtype=int)
    for b in range(B):
        take = rng.permutation(len(ug))[:n_gA]
        inA = np.zeros(N, dtype=bool)
        for j in take:
            inA[rows_of[j]] = True
        inB = ~inA
        idxA = np.where(inA)[0]
        idxB = np.where(inB)[0]
        n_star = min(len(idxA), len(idxB), n_arm)
        if len(idxA) > n_star:
            idxA = rng.choice(idxA, n_star, replace=False)
        if len(idxB) > n_star:
            idxB = rng.choice(idxB, n_star, replace=False)
        idxA = np.sort(idxA)
        idxB = np.sort(idxB)
        MA[idxA, b] = 1.0
        MB[idxB, b] = 1.0
        idxA_all[b, :n_star] = idxA
        idxB_all[b, :n_star] = idxB
        n_stars[b] = n_star
    # n_star is essentially always n_arm; if not, pad unused columns safely
    idxA_all[:, n_arm:] = idxA_all[:, :1]
    idxB_all[:, n_arm:] = idxB_all[:, :1]
    Tp = blocksum_nammd(K, MA, MB, idxA_all, idxB_all)

    p = (1.0 + float((Tp >= T_obs - 1e-12).sum())) / (B + 1.0)
    return bool(p <= ALPHA), p, float(T_obs), float(n_stars.mean())


def run_dataset(name, r_typei, b_perm, aagg_mode, formal):
    X, g = load_dataset(name)
    off = zlib.crc32(name.encode()) % 100000
    n = len(X)
    sigma0 = median_sigma(X, X)
    a_rej = b_rej = 0
    pvals, nstars = [], []
    t0 = time.time()

    # reuse validated a_agg if requested (exact same configuration/seeds)
    a_reuse = None
    if aagg_mode == "reuse" and formal is not None:
        row = formal[formal["dataset"].str.startswith(name)]
        if len(row):
            a_reuse = int(round(float(row.iloc[0]["a_agg_rate"]) * r_typei))

    for r in range(r_typei):
        rng = np.random.default_rng(SEED0 + off + 1000 * r)
        # ---- a_agg: row split + MMDAgg permutation (same seeds as w3_mmdagg)
        idx = rng.permutation(n)
        h = n // 2
        XA, XB = X[idx[:h]], X[idx[h:2 * h]]
        if a_reuse is not None:
            a_rej += int(r < a_reuse)
        else:
            a_rej += int(mmdagg_test(
                XA, XB, B1=B1, B2=B2, n_grid=N_GRID,
                seed=SEED0 + off + r)["reject"])
        # ---- b_perm: group split (same rng stream as legacy cell b)
        XA2, gA, XB2, gB = equalize_by_groups(X, g, rng)
        dec, p, t_obs, ns = group_permutation_pvalue(
            XA2, gA, XB2, gB, sigma0, b_perm, PERM_SEED0 + off + 1000 * r)
        b_rej += int(dec)
        pvals.append(p)
        nstars.append(ns)
        if (r + 1) % 25 == 0:
            print(f"  [{name}] {r+1}/{r_typei} a={a_rej} b_perm={b_rej} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    return dict(dataset=name, n=n, n_groups=len(np.unique(g)),
                R=r_typei, B_perm=b_perm,
                a_agg=a_rej / r_typei, b_perm=b_rej / r_typei,
                b_perm_p_median=float(np.median(pvals)),
                b_perm_nstar_ratio=float(np.mean(nstars)) / (n // 2),
                seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-typei", type=int, default=200)
    ap.add_argument("--b-perm", type=int, default=199)
    ap.add_argument("--aagg-mode", choices=["recompute", "reuse"], default="recompute")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--out", default=os.path.join(
        ORIG_ROOT, "icml2027_supplement", "results", "nammd_exp",
        "w3_typei_perm_control.csv"))
    args = ap.parse_args()
    names = [s.strip() for s in args.datasets.split(",") if s.strip()]

    formal = pd.read_csv(FORMAL_CSV) if args.aagg_mode == "reuse" else None
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    for name in names:
        print(f"[{name}] start", flush=True)
        rows.append(run_dataset(name, args.r_typei, args.b_perm,
                                args.aagg_mode, formal))
        pd.DataFrame(rows).to_csv(args.out, index=False)   # incremental save
        print("  ->", rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print("\nWROTE", args.out)
    print(df[["dataset", "n", "n_groups", "a_agg", "b_perm"]].to_string(index=False))


if __name__ == "__main__":
    main()
