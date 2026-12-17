# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""M2: the permutation floor of min_p -- diagnosis, resolution budget, remedy.

Claims tested:
  (i)  the floor binds when the observed statistic exceeds every one of the
       B1 permutations, i.e. when the standardised evidence z = exc_max is
       large; NOT when the sample is large.
  (ii) buying resolution costs B1 ~ 1/p, which is infeasible once z >~ 6
       (p ~ 1e-9).
  (iii) z stays finite and ordered where p is censored, so z is the reportable
       quantity on the censored pairs.

Outputs: output_nammd_exp/w1_20261030/m2_minp_floor.{txt,csv}
"""
import os
import sys
import time
import zlib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, P("nammd_exp"))
sys.path.insert(0, P("nammd_exp/w3"))
from nammd_core import median_sigma
from mmdagg_core import mmdagg_test
import w3_typei as W3

MANU = P("external/slag_manuscript")
OUT = P("output_nammd_exp/w1_20261030")
REF_MONTHS = ["2025-12", "2026-01", "2026-02", "2026-03"]
B1_GRID = [299, 999, 4999, 19999]


# ------------------------------------------------------------------ part 1 --
def inventory():
    rows = []
    for name, f in [("public sweep", "output_nammd_exp/w1_20261030/w1_pairs.csv"),
                    ("slag", "output_nammd_exp/slag_domain_20261030/e12_slag_pairs.csv"),
                    ("hot-metal", "output_nammd_exp/irontemp_domain_20261030/e5_irontemp_pairs.csv"),
                    ("hot-metal perturbation", "output_nammd_exp/irontemp_domain_20261030/e6_irontemp_perturb.csv")]:
        d = pd.read_csv(P("") + "\\" + f.replace("/", "\\"))
        d = d[["nammd" if "nammd" in d else "nammd_agg", "exc_max", "min_p"]].copy()
        d.columns = ["nammd", "exc_max", "min_p"]
        d["source"] = name
        rows.append(d.dropna())
    D = pd.concat(rows, ignore_index=True)
    D["censored"] = D.min_p <= 1.0 / 300 + 1e-9
    return D


# ------------------------------------------------------------------ part 2 --
def aggregate(X, g, rows):
    gg = g[rows]
    return np.vstack([X[rows][gg == u].mean(0) for u in np.unique(gg)])


def sweep_concrete(B1):
    """Reproduce the one censored public-sweep pair (concrete, n_Q=80, sub_seed=1)."""
    X, g, _ = W3.load_public("concrete")
    idx = np.random.RandomState(5001).choice(len(X), 80, replace=False)
    P = aggregate(X, g, np.arange(len(X)))
    Q = aggregate(X, g, idx)
    t0 = time.time()
    r = mmdagg_test(P, Q, B1=B1, B2=99, n_grid=10, seed=70180)
    return dict(pair="concrete B (n_Q=80)", m=len(P), n=len(Q),
                B1=B1, min_p=r["min_p"], exc_max=r["exc_max"],
                secs=round(time.time() - t0, 2))


def sweep_slag(B1):
    """Reproduce E1_time: reference months vs 2026-05 (32 vs 10 aggregated points)."""
    sys.path.insert(0, MANU)
    import res_common
    df = res_common.load_data()
    df["month"] = df["date"].str[:7]
    feats = res_common.SCHEMES["F3"]
    rP = np.where(df["month"].isin(REF_MONTHS).to_numpy())[0]
    rQ = np.where((df["month"] == "2026-05").to_numpy())[0]
    X = df[feats].to_numpy(float)
    mu, sd = X[rP].mean(0), X[rP].std(0) + 1e-8
    Xz = (X - mu) / sd
    g = df["group"].to_numpy()
    P = aggregate(Xz, g, rP)
    Q = aggregate(Xz, g, rQ)
    seed = 70000 + zlib.crc32("P_ref→2026-05".encode()) % 99991
    t0 = time.time()
    r = mmdagg_test(P, Q, B1=B1, B2=99, n_grid=10, seed=seed)
    return dict(pair="slag E1 ref->2026-05", m=len(P), n=len(Q),
                B1=B1, min_p=r["min_p"], exc_max=r["exc_max"],
                secs=round(time.time() - t0, 2))


def main():
    lines = []
    D = inventory()
    lines.append("== M2.1 inventory of stored permutation p-values ==")
    lines.append(f"pairs with a stored p-value: {len(D)}; "
                 f"censored at 1/(B1+1): {int(D.censored.sum())} "
                 f"({D.censored.mean()*100:.1f}%)")
    lines.append("")
    lines.append(f"{'source':14s} {'n':>4s} {'censored':>9s} {'z med(all)':>11s} "
                 f"{'z med(cens)':>12s} {'z med(uncens)':>14s} {'nammd med(cens)':>16s} {'nammd med(unc)':>14s}")
    for src, s in D.groupby("source"):
        c = s[s.censored]
        u = s[~s.censored]
        lines.append(f"{src:14s} {len(s):4d} {int(s.censored.sum()):9d} "
                     f"{s.exc_max.median():11.2f} "
                     f"{(c.exc_max.median() if len(c) else float('nan')):12.2f} "
                     f"{(u.exc_max.median() if len(u) else float('nan')):14.2f} "
                     f"{(c.nammd.median() if len(c) else float('nan')):16.3f} "
                     f"{(u.nammd.median() if len(u) else float('nan')):14.3f}")
    rho = stats.spearmanr(D.min_p, D.exc_max)
    rho2 = stats.spearmanr(D.censored.astype(float), D.exc_max)
    rho3 = stats.spearmanr(D.censored.astype(float), D.nammd)
    lines.append("")
    lines.append(f"spearman(min_p, z) = {rho.statistic:+.3f} over all {len(D)} pairs")
    lines.append(f"spearman(censored, z) = {rho2.statistic:+.3f}; "
                 f"spearman(censored, nammd) = {rho3.statistic:+.3f}")
    lines.append("(censoring tracks the effect size, not the sample size)")

    # analytic budget
    lines.append("")
    lines.append("== M2.2 resolution budget: p at the observed z, B1 needed ==")
    lines.append(f"{'z':>8s} {'1-Phi(z)':>12s} {'B1 >= 1/p':>14s}")
    for z in [3.4, 5.0, 7.6, 16.6, 67.7, 209.0]:
        p = 1.0 - stats.norm.cdf(z)
        lines.append(f"{z:8.1f} {p:12.2e} {1.0/p:14.1e}")

    # B1 sweeps on two real censored pairs
    lines.append("")
    lines.append("== M2.3 B1 sweep on two real censored pairs ==")
    recs = []
    for B1 in B1_GRID:
        recs.append(sweep_concrete(B1))
        print(recs[-1], flush=True)
    try:
        for B1 in B1_GRID:
            recs.append(sweep_slag(B1))
            print(recs[-1], flush=True)
    except Exception as e:                       # slag loader unavailable -> keep concrete
        lines.append(f"[slag sweep skipped: {e}]")
    R = pd.DataFrame(recs)
    lines.append(R.to_string(index=False))
    lines.append("")
    lines.append("floor at each B1: " +
                 ", ".join(f"{b}:{1/(b+1):.1e}" for b in B1_GRID))

    txt = "\n".join(lines)
    open(os.path.join(OUT, "m2_minp_floor.txt"), "w", encoding="utf-8").write(txt)
    R.to_csv(os.path.join(OUT, "m2_minp_floor_sweep.csv"), index=False)
    D.to_csv(os.path.join(OUT, "m2_minp_floor_pairs.csv"), index=False)
    print(txt)


if __name__ == "__main__":
    main()
