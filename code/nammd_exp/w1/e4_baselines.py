# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""E4 (baselines): do OTHER label-free distances predict verdict preservation?

Metrics, all computed on the SAME group-aggregated z-scored points as NAMMD:
  ks_mean / ks_max   per-feature two-sample KS statistic, aggregated
  psi_mean           per-feature Population Stability Index (10 P-quantile bins)
  raw_mmd            UNNORMALIZED unbiased MMD^2 at pooled median bandwidth
  energy             energy distance
  sw1                sliced Wasserstein-1 (50 random projections)
  nammd_agg          (reference; from the E1/E2 pipeline)

Domains and outcomes:
  slag_time / slag_furnace : E1+E2 pairs; outcome dMAE (error inflation) and
                     fail = dMAE > 0.20 (at the protocol tolerance 0.109 the
                     fail rate is 100%, so 0.20 is the informative threshold)
  sweep (airfoil/concrete/diabetes, W1 type-B pairs) : outcome keep_all

The claim under test: (i) on the resolution domain NO distance predicts the
verdict; (ii) on deployment domains only significance-calibrated distances do.
"""
import os
import sys
import zlib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, P("nammd_exp"))
sys.path.insert(0, P("nammd_exp/w3"))
from nammd_core import median_sigma
from mmdagg_core import _mmd_u_from_blocksums, pooled_d2
sys.path.insert(0, P("nammd_exp/w1"))
from e12_slag_domain import load, build_pairs, agg_by_group
import w3_typei as W3

OUT = P("output_nammd_exp/slag_domain_20261030")
MANU = P("external/slag_manuscript")
W1 = P("output_nammd_exp/w1_20261030")
N_PROJ = 50


# ------------------------------------------------------------------ metrics ---
def ks_aggr(P, Q):
    ks = [stats.ks_2samp(P[:, j], Q[:, j]).statistic for j in range(P.shape[1])]
    return float(np.mean(ks)), float(np.max(ks))


def psi(P, Q, bins=10, eps=1e-6):
    vals = []
    for j in range(P.shape[1]):
        edges = np.unique(np.quantile(P[:, j], np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            continue
        pc = np.histogram(P[:, j], edges)[0] / len(P)
        qc = np.histogram(Q[:, j], edges)[0] / len(Q)
        pc = np.clip(pc, eps, None)
        qc = np.clip(qc, eps, None)
        vals.append(float(np.sum((pc - qc) * np.log(pc / qc))))
    return float(np.mean(vals)) if vals else 0.0


def raw_mmd(P, Q):
    pooled = np.vstack([P, Q])
    m = len(P)
    sigma = median_sigma(P, Q)
    K = np.exp(-pooled_d2(pooled) / (2 * sigma * sigma))
    M = np.zeros(len(pooled))
    M[:m] = 1.0
    return float(_mmd_u_from_blocksums(K, M[:, None], m, len(Q))[0])


def energy_dist(P, Q):
    pooled = np.vstack([P, Q])
    D = np.sqrt(pooled_d2(pooled))
    m, n = len(P), len(Q)
    xy = D[:m, m:].mean()
    xx = (D[:m, :m].sum() - m) / (m * (m - 1))
    yy = (D[m:, m:].sum() - n) / (n * (n - 1))
    return float(2 * xy - xx - yy)


def sliced_w(P, Q, n_proj=N_PROJ, seed=0):
    rng = np.random.default_rng(seed)
    d = P.shape[1]
    tot = 0.0
    for _ in range(n_proj):
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        a = np.sort(P @ u)
        b = np.sort(Q @ u)
        m = min(len(a), len(b))
        tot += float(np.abs(a[:m] - b[:m]).mean())
    return tot / n_proj


def all_metrics(P, Q, seed):
    km, kx = ks_aggr(P, Q)
    return dict(ks_mean=km, ks_max=kx, psi_mean=psi(P, Q),
                raw_mmd=raw_mmd(P, Q), energy=energy_dist(P, Q),
                sw1=sliced_w(P, Q, seed=seed))


def agg_points(X, g, rows):
    gp = g[rows]
    return np.vstack([X[rows][gp == u].mean(0) for u in np.unique(gp)])


# -------------------------------------------------------------------- main ----
def slag_pairs():
    df, feats = load()
    X = df[feats].to_numpy(float)
    g = df["group"].to_numpy()
    out = pd.read_csv(os.path.join(OUT, "e12_slag_pairs_summary.csv"))
    det = pd.read_csv(os.path.join(OUT, "e12_slag_pairs.csv"))
    dmae = det.groupby(["exp", "pair"], as_index=False)["dMAE"].mean()
    out = out.merge(dmae, on=["exp", "pair"], how="left")
    rows = []
    for p in build_pairs(df):
        srow = out[out.pair == p["pair"]]
        if not len(srow):
            continue
        rP, rQ = p["rows_P"], p["rows_Q"]
        mu, sd = X[rP].mean(0), X[rP].std(0) + 1e-8
        Xz = (X - mu) / sd
        P = agg_points(Xz, g, rP)
        Q = agg_points(Xz, g, rQ)
        m = all_metrics(P, Q, seed=zlib.crc32(p["pair"].encode()) % 99991)
        rows.append(dict(domain=p["exp"], pair=p["pair"], n_P=len(rP), n_Q=len(rQ),
                         nammd_agg=float(srow["nammd_agg"].iloc[0]),
                         dMAE=float(srow["dMAE"].iloc[0]),
                         **m))
    return pd.DataFrame(rows)


def sweep_pairs():
    w1p = pd.read_csv(os.path.join(W1, "w1_pairs.csv"))
    w1p = w1p[w1p.pair_type == "B"]
    rows = []
    for ds in ("airfoil", "concrete", "diabetes"):
        X, g, _ = W3.load_public(ds)
        n_full = len(X)
        sub = w1p[w1p.dataset == ds]
        for _, r in sub.iterrows():
            nw, s = int(r["n_Q"]), int(r["sub_seed"])
            idx = np.random.RandomState(5000 + s).choice(n_full, nw, replace=False)
            P = agg_points(X, g, np.arange(n_full))
            Q = agg_points(X, g, idx)
            m = all_metrics(P, Q, seed=zlib.crc32(f"{ds}{nw}{s}".encode()) % 99991)
            rows.append(dict(domain=f"sweep_{ds}", pair=f"full→{nw}", n_P=n_full,
                             n_Q=nw, nammd_agg=r["nammd_agg"],
                             dMAE=np.nan, keep=r["keep_all"], **m))
    return pd.DataFrame(rows)


def main():
    sl = slag_pairs()
    sw = sweep_pairs()
    sl.to_csv(os.path.join(OUT, "e4_baselines_slag.csv"), index=False)
    sw.to_csv(os.path.join(OUT, "e4_baselines_sweep.csv"), index=False)

    sl["fail"] = (sl["dMAE"] > 0.20).astype(int)
    metrics = ["nammd_agg", "ks_mean", "ks_max", "psi_mean", "raw_mmd",
               "energy", "sw1"]
    lines = ["== E4 baselines: Spearman rho(metric, outcome) per domain =="]

    def auc(m, oob, score):
        x = np.asarray(score, float)[np.asarray(oob, bool)]
        y = np.asarray(score, float)[~np.asarray(oob, bool)]
        if len(x) == 0 or len(y) == 0:
            return float("nan")
        return ((x[:, None] > y[None, :]).sum()
                + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y))

    for dom, sub, outcome, oob in [
            ("slag_time", sl[sl.domain.isin(["E1_time", "E1_time5"])], "dMAE", sl[sl.domain.isin(["E1_time", "E1_time5"])]["fail"]),
            ("slag_LOFO", sl[sl.domain == "E2_LOFO"], "dMAE", sl[sl.domain == "E2_LOFO"]["fail"]),
            ("slag_3v2", sl[sl.domain == "E2_3v2"], "dMAE", sl[sl.domain == "E2_3v2"]["fail"])]:
        lines.append(f"-- {dom} (outcome=dMAE inflation; AUC detects fail>0.20) --")
        for m in metrics:
            rho = stats.spearmanr(sub[m], sub[outcome])[0]
            a = auc(m, oob, sub[m])
            lines.append(f"   {m:10s} rho={rho:+.3f}  AUC(fail)={a:.3f}")
    lines.append("-- sweep domains (outcome=keep_all; AUC detects keep==False) --")
    for ds, sub in sw.groupby("domain"):
        seg = []
        for m in metrics:
            rho = stats.spearmanr(sub[m], sub["keep"].astype(float))[0]
            a = auc(m, ~sub["keep"].astype(bool), sub[m])
            seg.append(f"{m}:{rho:+.2f}/{a:.2f}")
        lines.append(f"   {ds:16s} n={len(sub)}  rho/AUC: " + "  ".join(seg))
    report = "\n".join(lines)
    open(os.path.join(OUT, "e4_baselines_report.txt"), "w", encoding="utf-8").write(report)
    print(report)


if __name__ == "__main__":
    main()
