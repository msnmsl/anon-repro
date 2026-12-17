# -*- coding: utf-8 -*-
"""Cheap bridge for the ordering claim of Sec. 4.2.

Question: does the *actual* NAMMD size (the same dct_reject statistic used in
cell b of the real benchmark) increase monotonically with DEFF in a controlled
grouped random-effects model?  If yes, the observed ordering on nine datasets
has a mechanism-level justification even though the exact MMD variance ratio
is left open.

Design (mirrors e1_size.py so the two are directly comparable):
  z_gi = sqrt(rho) b_g + sqrt(1-rho) e_gi,  b_g,e_gi ~ N(0,I_d)
  G groups, k rows each; split groups into two arms of G/2; run the row-level
  NAMMD DCT at alpha=0.05 with median-heuristic sigma (exactly the real cell b).
  Repeat R times per (G,k,rho) cell and record the rejection rate.

We report:
  (1) Spearman(DEFF, size) over all cells, and excluding rho=0 zero controls,
      mirroring the real-data 0.899 / 0.847 comparison;
  (2) rank agreement between the simulated ordering and P1's prediction;
  (3) a leave-one-k-out and leave-one-G-out stability check.

Run: python theory_p1p3/e7_mmd_size_ordering.py
Output: theory_p1p3/results/e7_mmd_size_ordering.csv
"""
import os, sys, csv
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
sys.path.insert(0, os.path.dirname(HERE))
from nammd_exp.nammd_core import mmd_nammd_equal, median_sigma, dct_reject

ALPHA = 0.05
D = 3
G_LIST = [12, 20, 40]
K_LIST = [2, 5, 10]
RHO_LIST = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
R = 150                      # splits per cell; enough for a rank study
RNG = np.random.RandomState(20261120)


def one_split(G, k, rho):
    half = G // 2
    b = RNG.normal(size=(G, D))
    e = RNG.normal(size=(G, k, D))
    Z = np.sqrt(rho) * b[:, None, :] + np.sqrt(1 - rho) * e
    idx = RNG.permutation(G)
    A = Z[idx[:half]].reshape(-1, D)
    B = Z[idx[half:]].reshape(-1, D)
    sigma = median_sigma(A, B)
    st = mmd_nammd_equal(A, B, sigma)
    rej, _ = dct_reject(st["nammd"], st["se_nammd"], 0.0, ALPHA)
    return rej


def p1_size(G, k, rho):
    """The mean-difference prediction of Eq. 4 (same as e1_size.predicted_size)."""
    from scipy import stats
    N = G * k
    deff = 1.0 + (k - 1.0) * rho
    crit = stats.t.ppf(1 - ALPHA / 2, N - 2)
    n_arm = 0.5 * N
    c_bias = (n_arm - deff) / (n_arm - 1.0)
    return float(2.0 * stats.t.sf(crit / np.sqrt(deff / c_bias), G - 2))


rows = []
for G in G_LIST:
    for k in K_LIST:
        for rho in RHO_LIST:
            size = np.mean([one_split(G, k, rho) for _ in range(R)])
            deff = 1.0 + (k - 1.0) * rho
            rows.append({"G": G, "k": k, "rho": rho, "DEFF": deff,
                         "size": float(size), "P1": p1_size(G, k, rho),
                         "n_rows": G * k, "R": R})
            print(f"G={G:3d} k={k:2d} rho={rho:.1f} DEFF={deff:5.2f} "
                  f"size={size:.3f} P1={p1_size(G,k,rho):.3f}")

with open(os.path.join(RES, "e7_mmd_size_ordering.csv"), "w", newline="",
          encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

deff = np.array([r["DEFF"] for r in rows])
size = np.array([r["size"] for r in rows])
rho = np.array([r["rho"] for r in rows])
k = np.array([r["k"] for r in rows])
G = np.array([r["G"] for r in rows])

rho_all, p_all = spearmanr(deff, size)
m = rho > 0
rho_nz, p_nz = spearmanr(deff[m], size[m])
print(f"\nSpearman(DEFF, size): all {len(rows)} cells {rho_all:+.3f} (p={p_all:.2e}); "
      f"excluding rho=0 ({m.sum()} cells) {rho_nz:+.3f} (p={p_nz:.2e})")

# stability: drop each k level / each G level in turn
stab = []
for kv in sorted(set(k)):
    s = k != kv
    stab.append((f"drop k={kv}", spearmanr(deff[s], size[s]).statistic))
for gv in sorted(set(G)):
    s = G != gv
    stab.append((f"drop G={gv}", spearmanr(deff[s], size[s]).statistic))
print("leave-one-level-out Spearman:")
for name, v in stab:
    print(f"  {name:10s} {v:+.3f}")

with open(os.path.join(RES, "e7_mmd_size_ordering_summary.txt"), "w",
          encoding="utf-8") as f:
    f.write(f"Spearman all: {rho_all:.4f} p={p_all:.3e}\n")
    f.write(f"Spearman rho>0: {rho_nz:.4f} p={p_nz:.3e}\n")
    f.write("leave-one-level-out:\n")
    for name, v in stab:
        f.write(f"  {name}: {v:.4f}\n")
print("saved", os.path.join(RES, "e7_mmd_size_ordering.csv"))
