# -*- coding: utf-8 -*-
"""Feasibility probe: variance ratio of a two-sample MMD U-statistic under
an equicorrelated group design, relative to the i.i.d. (row-split) case.

Model: G groups, k rows each, z_gi = sqrt(rho)*b_g + sqrt(1-rho)*e_gi,
b_g, e_gi iid N(0,1). Two arms are disjoint halves of the groups (G/2 each).

For a kernel h, the two-sample U-statistic is
    U = mean_{i in A, j in B} h(z_i, z_j)
The null distribution of U is compared between
  (i)  grouped rows (the true design), and
  (ii) iid rows at the same N (the reference used by the row-level SE).
We estimate Var(U_grouped)/Var(U_iid) and check whether it follows
DEFF = 1+(k-1)rho or something kernel-dependent.

This is a *probe*, not a theorem. Output feeds the feasibility decision.
"""
import numpy as np
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nammd_exp.nammd_core import median_sigma

R = 400
RHOS = [0.0, 0.1, 0.3, 0.5, 0.7]
KS = [2, 5, 10]
GS = [12, 40]
rng = np.random.RandomState(20261120)


def h_rbf(A, B, sigma):
    """mean RBF kernel between two row sets (V form; sufficient for a ratio)."""
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2)).mean()


def sample_stat(G, k, rho, sigma, grouped, d=3):
    half = G // 2
    if grouped:
        b = rng.normal(size=(G, d))
        e = rng.normal(size=(G, k, d))
        Z = np.sqrt(rho) * b[:, None, :] + np.sqrt(1 - rho) * e
        order = rng.permutation(G)
        A = Z[order[:half]].reshape(-1, d)
        B = Z[order[half:]].reshape(-1, d)
    else:
        Z = rng.normal(size=(G * k, d))
        A, B = Z[:half * k], Z[half * k:]
    return h_rbf(A, B, sigma)


print("R =", R, " d = 3, RBF sigma = median heuristic on pooled N(0,1) rows")
# median heuristic for d=3 standard normal: median ||X-Y||^2 ~ 2*d
sigma = np.sqrt(2 * 3)
print("sigma =", round(sigma, 3))
print()
print(f"{'G':>3} {'k':>3} {'rho':>4} {'DEFF':>6} {'varRatio':>9} "
      f"{'mean_grp':>9} {'mean_iid':>9} {'sd_grp':>8} {'sd_iid':>8}")
rows = []
for G in GS:
    for k in KS:
        for rho in RHOS:
            vg = np.array([sample_stat(G, k, rho, sigma, True) for _ in range(R)])
            vi = np.array([sample_stat(G, k, rho, sigma, False) for _ in range(R)])
            ratio = vg.var(ddof=1) / vi.var(ddof=1)
            deff = 1 + (k - 1) * rho
            print(f"{G:3d} {k:3d} {rho:4.1f} {deff:6.2f} {ratio:9.3f} "
                  f"{vg.mean():9.4f} {vi.mean():9.4f} {vg.std():8.4f} {vi.std():8.4f}")
            rows.append(dict(G=G, k=k, rho=rho, deff=deff, ratio=ratio,
                             mean_grp=vg.mean(), mean_iid=vi.mean(),
                             sd_grp=vg.std(), sd_iid=vi.std()))
np.save(os.path.join(HERE, "results", "mmd_var_ratio_probe.npy"),
        np.array([[r["G"], r["k"], r["rho"], r["deff"], r["ratio"]] for r in rows]))
print("\nsaved probe")
