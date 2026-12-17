# -*- coding: utf-8 -*-
"""E1: synthetic validation of P1 (size inflation under group split + row-level test).

Run: python theory_p1p3/e1_size.py
Outputs: theory_p1p3/results/e1_size.csv, e1_size.png
"""
import csv
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

ALPHA = 0.05
RHOS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
KS = [2, 3, 6, 10]
GS = [12, 20, 50, 110]
RNG = np.random.RandomState(20261109)


def predicted_size(G, k, rho):
    """Eq. 4 of the paper, including the finite-arm bias correction c_bias.

    The row-level pooled variance is biased downward under equicorrelation, so
    the naive t statistic is t_true * sqrt(DEFF / c_bias), not t_true * sqrt(DEFF).
    """
    N = G * k
    deff = 1.0 + (k - 1) * rho
    df_true = G - 2
    df_naive = N - 2
    crit = stats.t.ppf(1 - ALPHA / 2, df_naive)
    n_arm = 0.5 * N
    c_bias = (n_arm - deff) / (n_arm - 1.0)
    return 2.0 * stats.t.sf(crit / np.sqrt(deff / c_bias), df_true)


def predicted_large(G, k, rho):
    deff = 1.0 + (k - 1) * rho
    return 2.0 * (1.0 - stats.norm.cdf(stats.norm.ppf(1 - ALPHA / 2) / np.sqrt(deff)))


def observed_size(G, k, rho, R):
    n = G * k
    deff = 1.0 + (k - 1) * rho
    # b_g ~ N(0, rho), eps ~ N(0, 1-rho): total variance 1
    sd_b = np.sqrt(rho)
    sd_e = np.sqrt(max(1.0 - rho, 0.0))
    rej = 0
    for _ in range(R):
        b = RNG.normal(0.0, sd_b, size=G)
        e = RNG.normal(0.0, sd_e, size=(G, k))
        X = b[:, None] + e
        order = RNG.permutation(G)
        half = G // 2
        A = X[order[:half]].reshape(-1)
        B = X[order[half:]].reshape(-1)
        _, p = stats.ttest_ind(A, B, equal_var=True)
        if p < ALPHA:
            rej += 1
    return rej / R


rows = []
for G in GS:
    for k in KS:
        for rho in RHOS:
            R = 1000 if G <= 20 else 500
            obs = observed_size(G, k, rho, R)
            pred = predicted_size(G, k, rho)
            approx = predicted_large(G, k, rho)
            rows.append({"G": G, "k": k, "rho": rho,
                         "DEFF": 1 + (k - 1) * rho,
                         "observed": obs, "predicted": pred,
                         "predicted_large": approx, "R": R,
                         "n_rows": G * k})
            print(f"G={G:3d} k={k:2d} rho={rho:.1f} DEFF={1+(k-1)*rho:4.1f} "
                  f"obs={obs:.3f} pred={pred:.3f} approx={approx:.3f}")

with open(os.path.join(RES, "e1_size.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

obs = np.array([r["observed"] for r in rows])
pred = np.array([r["predicted"] for r in rows])
mask = pred > 0.001
r2 = 1 - np.sum((obs[mask] - pred[mask]) ** 2) / np.sum((obs[mask] - obs[mask].mean()) ** 2)
rmse = np.sqrt(np.mean((obs - pred) ** 2))
print(f"\nobserved vs predicted: R2={r2:.3f}, RMSE={rmse:.3f}")

plt.figure(figsize=(5, 5))
plt.scatter(pred, obs, s=18, alpha=0.7)
lim = max(pred.max(), obs.max()) * 1.05
plt.plot([0, lim], [0, lim], "k--", lw=0.8)
plt.xlabel("P1 predicted size")
plt.ylabel("observed size")
plt.title(f"E1: size inflation (R2={r2:.2f})")
plt.tight_layout()
plt.savefig(os.path.join(RES, "e1_size.png"), dpi=170)
plt.close()

# zero controls: k=1 and rho=0
zc = [r for r in rows if r["k"] == 1 or r["rho"] == 0.0]
zc_obs = np.mean([r["observed"] for r in zc])
zc_pred = np.mean([r["predicted"] for r in zc])
print(f"zero controls: observed mean={zc_obs:.3f}, predicted mean={zc_pred:.3f}")
print("saved", os.path.join(RES, "e1_size.csv"))
