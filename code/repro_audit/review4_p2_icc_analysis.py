# -*- coding: utf-8 -*-
"""Review4 P2: ICC truncation/saturation sensitivity for e1_real.py.

Reproduce:
  cd <supplement-root>
  python <script>.py

Read-only w.r.t. the paper: does NOT modify main.tex, e1_real.py or e1_real.csv.
"""
import csv
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "icml2027_supplement", "code", "theory_p1p3")
RES_CSV = os.path.join(HERE, "icml2027_supplement", "results", "e1_real.csv")
sys.path.insert(0, CODE)
from _paths import P  # noqa: E402

sys.path.insert(0, P("nammd_exp"))
sys.path.insert(0, P("nammd_exp/w3"))
import w3_typei as W3  # noqa: E402

ALPHA = 0.05


def load_all():
    data = {}
    data["slag"] = W3.load_slag()
    data["iron"] = W3.load_iron()
    for name in ["airfoil", "concrete", "energy", "realestate", "wine_red", "diabetes", "yacht"]:
        data[name] = W3.load_public(name)
    return data


def icc_components(X, g):
    """Return per-dimension (ms_b, ms_w, n0, var_b_raw) exactly as e1_real.py L45-63.

    When G<=1 or N<=G the original icc_per_dim returns zeros directly (no
    variance components computed); we emulate that with all-zero components.
    """
    ug, counts = np.unique(g, return_counts=True)
    G, N = len(ug), len(g)
    if G <= 1 or N <= G:
        z = np.zeros(X.shape[1])
        return z, z, z, z
    grand = X.mean(axis=0)
    ss_between, ss_within = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for u, n_u in zip(ug, counts):
        idx = np.where(g == u)[0]
        mu = X[idx].mean(axis=0)
        ss_between += n_u * (mu - grand) ** 2
        ss_within += ((X[idx] - mu) ** 2).sum(axis=0)
    ms_b = ss_between / (G - 1)
    ms_w = ss_within / (N - G)
    n0 = (N - (counts ** 2).sum() / N) / (G - 1)
    var_b_raw = (ms_b - ms_w) / max(n0, 1e-12)
    return ms_b, ms_w, n0, var_b_raw


def icc_from(ms_w, var_b, truncate):
    if truncate:
        var_b = np.maximum(var_b, 0.0)
    return var_b / (var_b + ms_w + 1e-12)


def predicted_size(G, k_eff, rho, N):
    """Identical to e1_real.py L68-81."""
    deff = 1.0 + (k_eff - 1.0) * rho
    if G <= 2 or N <= G:
        return ALPHA
    crit = stats.t.ppf(1 - ALPHA / 2, N - 2)
    n_arm = 0.5 * N
    c_bias = (n_arm - deff) / (n_arm - 1.0)
    return 2.0 * stats.t.sf(crit / np.sqrt(deff / c_bias), G - 2)


def deff_of(k_eff, rho):
    return 1.0 + (k_eff - 1.0) * rho


def spear(a, b):
    r, p = stats.spearmanr(np.asarray(a, float), np.asarray(b, float))
    return float(r), float(p)


def pear(a, b):
    r, p = stats.pearsonr(np.asarray(a, float), np.asarray(b, float))
    return float(r), float(p)


def main():
    csv_df = pd.read_csv(RES_CSV, encoding="utf-8-sig")
    csv_df = csv_df.set_index("dataset")

    obs = pd.read_csv(P("output_nammd_exp/w3_formal_20261030/w3_typeI_9datasets_R200_mmdagg.csv"))
    name_map = {"slag(F3,proprietary)": "slag", "iron(512d,proprietary)": "iron"}
    obs["dataset_key"] = obs["dataset"].map(lambda s: name_map.get(s, s))
    obs = obs.set_index("dataset_key")

    data = load_all()
    recs = []
    for name, (X, g, label) in data.items():
        X = np.asarray(X, float)
        g = np.asarray(g)
        G, N = len(np.unique(g)), len(X)
        k_eff = N / G
        comp = icc_components(X, g)
        ms_b, ms_w, n0, var_b_raw = comp
        icc_trunc = icc_from(ms_w, var_b_raw, True)
        icc_raw = icc_from(ms_w, var_b_raw, False)

        # dimension-wise diagnostics
        n_neg = int((var_b_raw < 0).sum())
        n_dim = len(var_b_raw)
        icc_raw_mean = float(np.mean(icc_raw))
        icc_raw_med = float(np.median(icc_raw))
        icc_tr_mean = float(np.mean(icc_trunc))
        icc_tr_med = float(np.median(icc_trunc))

        observed = float(obs.loc[name, "b_asym_rate"]) if name in obs.index else np.nan
        recs.append(dict(
            dataset=name, N=N, G=G, k_eff=k_eff, n_dim=n_dim,
            n_neg_varb=n_neg, frac_neg=n_neg / n_dim,
            ms_w_median=float(np.median(ms_w)),
            icc_mean_csv=float(csv_df.loc[name, "icc_mean"]),
            icc_median_csv=float(csv_df.loc[name, "icc_median"]),
            DEFF_csv=float(csv_df.loc[name, "DEFF"]),
            pred_csv=float(csv_df.loc[name, "predicted_size"]),
            icc_tr_mean=icc_tr_mean, icc_tr_med=icc_tr_med,
            icc_raw_mean=icc_raw_mean, icc_raw_med=icc_raw_med,
            observed=observed,
        ))

    df = pd.DataFrame(recs)

    # ---- sanity: reproduced truncated estimates match CSV ----
    print("=" * 100)
    print("SANITY: recomputed (truncated) ICC vs e1_real.csv")
    for _, r in df.iterrows():
        print(f"  {r.dataset:10s} icc_mean {r.icc_tr_mean:.12f} vs csv {r.icc_mean_csv:.12f} "
              f"(diff {abs(r.icc_tr_mean-r.icc_mean_csv):.2e}); "
              f"icc_med {r.icc_tr_med:.12f} vs csv {r.icc_median_csv:.12f} "
              f"(diff {abs(r.icc_tr_med-r.icc_median_csv):.2e})")

    # ---- compute DEFF & predicted size under each estimator ----
    for tag, icc_col in [("mean_trunc", "icc_tr_mean"),
                         ("median_trunc", "icc_tr_med"),
                         ("mean_raw", "icc_raw_mean"),
                         ("median_raw", "icc_raw_med")]:
        df["DEFF_" + tag] = [deff_of(k, rho) for k, rho in zip(df.k_eff, df[icc_col])]
        df["pred_" + tag] = [predicted_size(int(G), k, rho, int(N))
                             for G, k, rho, N in zip(df.G, df.k_eff, df[icc_col], df.N)]

    zero_ctrl = df.dataset.isin(["diabetes", "yacht"])
    df7 = df[~zero_ctrl]

    print("\n" + "=" * 100)
    print("PER-DATASET DIAGNOSTICS (negative raw var_b count / saturation)")
    cols = ["dataset", "n_dim", "n_neg_varb", "frac_neg", "ms_w_median",
            "icc_tr_mean", "icc_tr_med", "icc_raw_mean", "icc_raw_med"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    print("\n" + "=" * 100)
    print("DEFF & PREDICTED SIZE BY ESTIMATOR")
    show = ["dataset", "k_eff", "icc_tr_mean", "icc_tr_med", "icc_raw_mean", "icc_raw_med",
            "DEFF_mean_trunc", "DEFF_median_trunc", "DEFF_mean_raw", "DEFF_median_raw",
            "pred_mean_trunc", "pred_median_trunc", "pred_mean_raw", "pred_median_raw",
            "observed"]
    print(df[show].to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    print("\n" + "=" * 100)
    print("SPEARMAN: baseline prediction vs observed (check headline)")
    for tag in ["mean_trunc", "median_trunc", "mean_raw", "median_raw"]:
        r9, p9 = spear(df["pred_" + tag], df.observed)
        r7, p7 = spear(df7["pred_" + tag], df7.observed)
        print(f"  pred[{tag:13s}] obs: all9 rho={r9:+.4f} p={p9:.4g} | "
              f"7 (no zero-ctrl) rho={r7:+.4f} p={p7:.4g}")

    print("\n" + "=" * 100)
    print("SPEARMAN: DEFF ordering across estimators (all 9 rows)")
    tags = ["mean_trunc", "median_trunc", "mean_raw", "median_raw"]
    for i, a in enumerate(tags):
        for b in tags[i+1:]:
            r, p = spear(df["DEFF_" + a], df["DEFF_" + b])
            print(f"  DEFF[{a:13s}] vs DEFF[{b:13s}]: rho={r:+.4f} p={p:.4g}")

    print("\n" + "=" * 100)
    print("SPEARMAN: predicted_size ordering across estimators (all 9 rows)")
    for i, a in enumerate(tags):
        for b in tags[i+1:]:
            r, p = spear(df["pred_" + a], df["pred_" + b])
            print(f"  pred[{a:13s}] vs pred[{b:13s}]: rho={r:+.4f} p={p:.4g}")

    print("\n" + "=" * 100)
    print("RANK ORDER (DEFF, descending) by estimator")
    for tag in tags:
        sub = df.sort_values("DEFF_" + tag, ascending=False)
        print(f"  {tag:13s}: " + " > ".join(f"{r.dataset}({r['DEFF_'+tag]:.3f})" for _, r in sub.iterrows()))

    print("\n" + "=" * 100)
    print("PEARSON: baseline prediction vs observed")
    for tag in tags:
        r, p = pear(df["pred_" + tag], df.observed)
        print(f"  pred[{tag:13s}] obs: r={r:+.4f} p={p:.4g}")

    out_csv = os.path.join(HERE, "review4_p2_icc_full.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("\nSaved full per-dataset table to", out_csv)


if __name__ == "__main__":
    main()
