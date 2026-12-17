# -*- coding: utf-8 -*-
"""P3-Q1: airfoil EQUAL-SIZE (type-A) control for the C4 mechanism claim.

Question (external review W5): the AUC ~0.94-0.97 of KS / PSI / sliced-W1 for
predicting verdict failure on the airfoil sweep may be driven by SAMPLE SIZE
(smaller subsamples scatter group means more), not by genuine distribution
shift.  Under equal-size pairs the size-driven component should vanish.

This script tests that claim with REAL runs, no main.tex edits:

  1. reproduce the type-B AUCs from the shipped e4_baselines_sweep.csv;
  2. PRIMARY: reconstruct the type-A (two independent same-size subsamples of
     the same cell) airfoil pairs from w1_transfer.py, recompute all six
     distances with the shipped e4_baselines functions, and measure AUC for
     predicting verdict failure (keep_all == False);
  3. SECONDARY: on type-B pairs, remove the sample-size component either by
     linear residualization on log(n_P/n_Q) or by within-n_Q centering, and
     re-measure AUC; also recompute a matched-size (type-A-like) distance
     against the original type-B verdict.

Inputs (READ ONLY):
  output_nammd_exp/w1_20261030/w1_pairs.csv
  output_nammd_exp/slag_domain_20261030/e4_baselines_sweep.csv
  nammd_exp/w3/data/airfoil.csv          (via w3_typei.load_public)

Outputs (new directory):
  output_nammd_exp/w1_equal_size_control/typeA_pairs_metrics.csv
  output_nammd_exp/w1_equal_size_control/auc_results.csv
  output_nammd_exp/w1_equal_size_control/report.txt

Reproduce (Python 3.10 with numpy/pandas/scipy):
  cd <supplement-root>
  python <script>.py
Set P3Q1_ROOT to the directory that contains nammd_exp/ and output_nammd_exp/.
"""
import os
import sys
import zlib
import itertools
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("P3Q1_ROOT", ".")  # project root, set when rerunning outside the package
for p in ("nammd_exp", r"nammd_exp\w3", r"nammd_exp\w1"):
    sys.path.insert(0, os.path.join(ROOT, p))
import e4_baselines as E            # all_metrics / agg_points (shipped code)
import w3_typei as W3               # load_public (shipped code)
from nammd_core import median_sigma, mmd_nammd_equal

OUT = os.path.join(ROOT, "output_nammd_exp", "w1_equal_size_control")
W1 = os.path.join(ROOT, "output_nammd_exp", "w1_20261030")
SLAG = os.path.join(ROOT, "output_nammd_exp", "slag_domain_20261030")
SIZES = [80, 150, 300, 600, 1503]
METRICS = ["nammd_agg", "ks_mean", "ks_max", "psi_mean", "raw_mmd", "energy", "sw1"]
BCAUSE = "fail = (keep_all == False)"


# ------------------------------------------------------------------- utils ---
def auc(fail, score):
    """AUC of `score` for detecting failure; identical convention to e4_baselines."""
    x = np.asarray(score, float)[np.asarray(fail, bool)]
    y = np.asarray(score, float)[~np.asarray(fail, bool)]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    return ((x[:, None] > y[None, :]).sum()
            + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y))


def auc_infer(fail, score, n_boot=10000, seed=20261205):
    """Hanley-McNeil SE/CI + exact permutation p + percentile bootstrap CI."""
    fail = np.asarray(fail, bool)
    A = auc(fail, score)
    n1, n0 = int(fail.sum()), int((~fail).sum())
    if min(n1, n0) == 0 or not np.isfinite(A):
        return dict(AUC=A, se=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                    p_one=np.nan, p_two=np.nan, boot_lo=np.nan, boot_hi=np.nan,
                    n_fail=n1, n_keep=n0)
    # Hanley & McNeil (1982) SE for a single ROC area
    q1 = A / (2.0 - A)
    q2 = 2.0 * A * A / (1.0 + A)
    var = (A * (1 - A) + (n1 - 1) * (q1 - A * A) + (n0 - 1) * (q2 - A * A)) / (n1 * n0)
    se = float(np.sqrt(max(var, 0.0)))
    lo, hi = max(0.0, A - 1.96 * se), min(1.0, A + 1.96 * se)
    s = np.asarray(score, float)
    # exact permutation test over all C(n1+n0, n1) label assignments
    vals = []
    for comb in itertools.combinations(range(len(s)), n1):
        f = np.zeros(len(s), bool)
        f[list(comb)] = True
        vals.append(auc(f, s))
    vals = np.asarray(vals)
    p_one = float(np.mean(vals >= A - 1e-12))
    p_two = float(np.mean(np.abs(vals - 0.5) >= abs(A - 0.5) - 1e-12))
    # percentile bootstrap over pairs (resample rows, keep both classes)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(s), len(s))
        if len(np.unique(fail[idx])) == 2:
            bs.append(auc(fail[idx], s[idx]))
    bs = np.asarray(bs)
    blo, bhi = (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))) if len(bs) else (np.nan, np.nan)
    return dict(AUC=A, se=se, ci_lo=lo, ci_hi=hi, p_one=p_one, p_two=p_two,
                boot_lo=blo, boot_hi=bhi, n_fail=n1, n_keep=n0)


def nammd_recompute(X, g, rows_P, rows_Q, seed):
    """Replicate w1_transfer.agg_distance's nammd_agg (no MMDAgg needed)."""
    gp, gq = g[rows_P], g[rows_Q]
    P = np.vstack([X[rows_P][gp == u].mean(0) for u in np.unique(gp)])
    Q = np.vstack([X[rows_Q][gq == u].mean(0) for u in np.unique(gq)])
    sigma = median_sigma(P, Q)
    rng = np.random.default_rng(seed)
    m = min(len(P), len(Q))
    Pi = rng.choice(len(P), m, replace=False) if len(P) > m else np.arange(len(P))
    Qi = rng.choice(len(Q), m, replace=False) if len(Q) > m else np.arange(len(Q))
    return float(mmd_nammd_equal(P[Pi], Q[Qi], sigma)["nammd"])


def fmt(row):
    a = row["AUC"]
    if not np.isfinite(a):
        return "undefined"
    return (f"{a:.3f} (SE {row['se']:.3f}, 95%CI [{row['ci_lo']:.3f},{row['ci_hi']:.3f}], "
            f"boot[{row['boot_lo']:.3f},{row['boot_hi']:.3f}], p1={row['p_one']:.3f}, "
            f"nF/nK={int(row['n_fail'])}/{int(row['n_keep'])})")


# ------------------------------------------------------------ 1. type-B B  ---
def reproduce_B():
    sw = pd.read_csv(os.path.join(SLAG, "e4_baselines_sweep.csv"))
    out = {}
    for ds in ("airfoil", "concrete", "diabetes"):
        sub = sw[sw.domain == f"sweep_{ds}"]
        fail = ~sub["keep"].astype(bool)
        for m in METRICS:
            if m not in sub:
                continue
            out[(f"B_{ds}", m)] = auc_infer(fail, sub[m])
    return sw, out


# ------------------------------------------------------------ 2. type-A A  ---
def build_A():
    w1 = pd.read_csv(os.path.join(W1, "w1_pairs.csv"))
    sub = w1[(w1.dataset == "airfoil") & (w1.pair_type == "A")].copy()
    X, g, _ = W3.load_public("airfoil")
    n_full = len(X)
    sub_idx = {}
    for s in range(3):
        for nw in SIZES:
            if nw >= n_full:
                continue
            sub_idx[(nw, s)] = np.random.RandomState(5000 + s).choice(n_full, nw, replace=False)
    rows = []
    pairmap = {"1": (0, 1), "2": (0, 2), "12": (1, 2)}
    for _, r in sub.iterrows():
        nw, ss = int(r["n_Q"]), str(r["sub_seed"])
        s1, s2 = pairmap[ss]
        P = E.agg_points(X, g, sub_idx[(nw, s1)])
        Q = E.agg_points(X, g, sub_idx[(nw, s2)])
        seed = zlib.crc32(f"airfoil{nw}{ss}".encode()) % 99991      # e4 convention
        m = E.all_metrics(P, Q, seed=seed)
        m["nammd_recomputed"] = nammd_recompute(
            X, g, sub_idx[(nw, s1)], sub_idx[(nw, s2)],
            seed=80000 + s1 * 100 + s2 * 10 + nw)
        m.update(pair=f"A:n{nw}:s{ss}", n_P=int(r["n_P"]), n_Q=nw, sub_seed=ss,
                 keep_all=bool(r["keep_all"]), fail=not bool(r["keep_all"]),
                 n_agg_P=len(P), n_agg_Q=len(Q),
                 nammd_agg=float(r["nammd_agg"]))
        rows.append(m)
    return pd.DataFrame(rows)


# ----------------------------------------------- 3. de-sized type-B (resid) --
def desize_B(sw):
    sub = sw[sw.domain == "sweep_airfoil"].copy()
    sub["fail"] = ~sub["keep"].astype(bool)
    sub["d_size"] = np.log(sub["n_P"] / sub["n_Q"])
    res = {}
    for m in METRICS:
        if m not in sub:
            continue
        # linear residual on the pure size-gap variable
        b, a = np.polyfit(sub["d_size"].to_numpy(), sub[m].to_numpy(), 1)
        sub[m + "_linres"] = sub[m].to_numpy() - (a + b * sub["d_size"].to_numpy())
        # saturated size control: subtract the mean within each n_Q level
        sub[m + "_strat"] = sub[m].to_numpy() - sub.groupby("n_Q")[m].transform("mean").to_numpy()
    return sub


# ------------------------------------- 4. matched-size distance, B verdict ---
def matched_size_B(sw):
    sub = sw[sw.domain == "sweep_airfoil"].copy()
    # e4_baselines.sweep_pairs() iterates w1 type-B rows in (n_Q, sub_seed)
    # order, so the within-n_Q row position recovers sub_seed = 0,1,2.
    sub["sub_seed"] = sub.groupby("n_Q").cumcount()
    X, g, _ = W3.load_public("airfoil")
    n_full = len(X)
    rows = []
    for _, r in sub.iterrows():
        nw, s = int(r["n_Q"]), int(r["sub_seed"])
        idx_Q = np.random.RandomState(5000 + s).choice(n_full, nw, replace=False)
        idx_P = np.random.RandomState(500000 + s * 100 + nw).choice(n_full, nw, replace=False)
        P = E.agg_points(X, g, idx_P)
        Q = E.agg_points(X, g, idx_Q)
        seed = zlib.crc32(f"airfoil{nw}{s}MATCHED".encode()) % 99991
        m = E.all_metrics(P, Q, seed=seed)
        m.update(pair=f"B→matched:{nw}:s{s}", n_P=nw, n_Q=nw, n_agg_P=len(P),
                 n_agg_Q=len(Q), keep_all=bool(r["keep"]), fail=not bool(r["keep"]),
                 nammd_agg=nammd_recompute(X, g, idx_P, idx_Q, seed=seed))
        rows.append(m)
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- main ---
def main():
    os.makedirs(OUT, exist_ok=True)
    lines = []
    lines.append("P3-Q1 / C4 mechanism check: airfoil equal-size control (real runs)")
    lines.append("=" * 78)
    sw, res = reproduce_B()
    A = build_A()
    A.to_csv(os.path.join(OUT, "typeA_pairs_metrics.csv"), index=False)
    Bs = desize_B(sw)
    M = matched_size_B(sw)

    # ---- table rows ---------------------------------------------------------
    results = []
    def add(dataset, design, metric, fail, score, note=""):
        d = auc_infer(fail, score)
        d.update(dataset=dataset, design=design, metric=metric, note=note)
        results.append(d)

    af = sw[sw.domain == "sweep_airfoil"]
    for m in METRICS:
        add("airfoil", "B (full→sub, shipped)", m, ~af["keep"].astype(bool), af[m],
            "reproduces e4_baselines_sweep.csv")
    for m in METRICS:
        add("airfoil", "A (equal-size, measured)", m, A["fail"].to_numpy(), A[m],
            "two independent same-size subsamples")
    for m in METRICS:
        add("airfoil", "B residualized on log(nP/nQ)", m, Bs["fail"].to_numpy(),
            Bs[m + "_linres"], "linear size control")
    for m in METRICS:
        add("airfoil", "B within-nQ centered", m, Bs["fail"].to_numpy(),
            Bs[m + "_strat"], "saturated size control")
    for m in METRICS:
        add("airfoil", "B verdict / matched-size distance", m, M["fail"].to_numpy(),
            M[m], "type-A-like distance vs type-B verdict")
    # type-A residualized on its own (common) log n: removes the absolute-size
    # component that survives even under equal-size pairing.
    logn_A = np.log(A["n_Q"].to_numpy(dtype=float))
    for m in METRICS:
        b, a = np.polyfit(logn_A, A[m].to_numpy(), 1)
        add("airfoil", "A residualized on log(n) [absolute size]", m,
            A["fail"].to_numpy(), A[m].to_numpy() - (a + b * logn_A),
            "within size-stratum residual; small-n caveat")
    # SW1 projection-seed robustness on type A
    for sd in (1, 2, 3, 7, 11):
        X, g, _ = W3.load_public("airfoil")
        n_full = len(X)
        vals = []
        pm = {"1": (0, 1), "2": (0, 2), "12": (1, 2)}
        sub_idx = {(nw, s): np.random.RandomState(5000 + s).choice(n_full, nw, replace=False)
                   for s in range(3) for nw in SIZES if nw < n_full}
        for _, r in A.iterrows():
            nw, ss = int(r["n_Q"]), str(r["sub_seed"])
            s1, s2 = pm[ss]
            vals.append(E.sliced_w(E.agg_points(X, g, sub_idx[(nw, s1)]),
                                   E.agg_points(X, g, sub_idx[(nw, s2)]), seed=sd))
        add("airfoil", f"A SW1 seed={sd}", "sw1", A["fail"].to_numpy(), vals,
            "projection-seed robustness")

    R = pd.DataFrame(results)[["dataset", "design", "metric", "AUC", "se", "ci_lo",
                               "ci_hi", "boot_lo", "boot_hi", "p_one", "p_two",
                               "n_fail", "n_keep", "note"]]
    R.to_csv(os.path.join(OUT, "auc_results.csv"), index=False)

    # ---- report -------------------------------------------------------------
    lines.append("")
    lines.append("Design: fail = verdict failure (keep_all == False). AUC>0.5 means a larger")
    lines.append("distance predicts failure. Type-B = full(1503) vs subsample (shipped).")
    lines.append("Type-A = two independent same-size subsamples (distance ~ 0 anchor).")
    lines.append("")
    for design in R.design.unique():
        lines.append(f"-- {design} --")
        d = R[R.design == design]
        for _, r in d.iterrows():
            lines.append(f"   {r['metric']:10s} {fmt(r)}")
        lines.append("")
    lines.append("== type-A pairs (distances) ==")
    cols = ["pair", "n_P", "n_Q", "n_agg_P", "n_agg_Q", "nammd_agg", "nammd_recomputed",
            "ks_mean", "ks_max", "psi_mean", "raw_mmd", "energy", "sw1", "keep_all"]
    lines.append(A[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    lines.append("")
    lines.append("== size confounding in shipped type-B (Spearman rho / R^2 vs log nP/nQ) ==")
    for m in METRICS:
        rho = stats.spearmanr(Bs["d_size"], Bs[m])[0]
        ss_res = ((Bs[m] - np.polyval(np.polyfit(Bs["d_size"], Bs[m], 1),
                                      Bs["d_size"])) ** 2).sum()
        r2 = 1 - ss_res / ((Bs[m] - Bs[m].mean()) ** 2).sum()
        lines.append(f"   {m:10s} rho={rho:+.3f}  R2(size)={r2:.3f}")
    lines.append("== absolute-size confounding in type-A (R^2 vs log n) ==")
    for m in METRICS:
        ss_res = ((A[m] - np.polyval(np.polyfit(logn_A, A[m], 1), logn_A)) ** 2).sum()
        r2 = 1 - ss_res / ((A[m] - A[m].mean()) ** 2).sum()
        lines.append(f"   {m:10s} R2(log n)={r2:.3f}")
    lines.append("")
    lines.append("== verdict failure pattern by size ==")
    lines.append("   type-B: " + str(Bs.groupby("n_Q")["fail"].agg(["sum", "count"]).to_dict("index")))
    lines.append("   type-A: " + str(A.groupby("n_Q")["fail"].agg(["sum", "count"]).to_dict("index")))
    lines.append("")
    lines.append("== type-B AUC headline (the 0.94-0.97 claim) ==")
    bhead = R[R.design.str.startswith("B (")].set_index("metric")
    ahead = R[R.design.str.startswith("A (")].set_index("metric")
    for m in ("ks_mean", "ks_max", "psi_mean", "sw1", "energy", "raw_mmd", "nammd_agg"):
        if m in bhead.index and m in ahead.index:
            b, a = bhead.loc[m], ahead.loc[m]
            lines.append(f"   {m:10s} B={b['AUC']:.3f}  A(equal)={a['AUC']:.3f}  "
                         f"delta(A-B)={a['AUC']-b['AUC']:+.3f}")
    report = "\n".join(lines)
    open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write(report)
    print(report)


if __name__ == "__main__":
    main()
