# -*- coding: utf-8 -*-
"""E2: synthetic validation of P2 (transfer decomposition bound).

Data: x in R, m_P(x)=0.8x, noise N(0, sigma^2).
Q: x ~ N(shift,1), m_Q(x)=m_P(x)+c*x (concept drift).
f: least-squares linear fit on P; L=|slope|.

Run: python theory_p1p3/e2_transfer.py
Outputs: theory_p1p3/results/e2_transfer.csv, e2_bound.png, e2_distance_vs_delta.png, e2_phase.png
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
RNG = np.random.RandomState(20261109)

SIGMA = 0.3
N = 200_000
SHIFTS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
CONCEPTS = [0.0, 0.1, 0.2, 0.4, 0.6]


def m_P(x):
    # nonlinear conditional mean: linear f is misspecified, so covariate shift
    # changes the residual distribution and hence the MAE.
    return 0.8 * x + 0.5 * np.sin(2.0 * x)


def m_Q(x, c):
    return m_P(x) + c * x


def abs_gauss_mean(r, sigma=SIGMA):
    """E|r - eps| for eps ~ N(0, sigma^2)."""
    z = r / sigma
    return sigma * (2.0 * stats.norm.pdf(z) + z * (2.0 * stats.norm.cdf(z) - 1.0))


def g_D(x, f_pred, m_fn, sigma=SIGMA):
    r = f_pred - m_fn(x)
    return abs_gauss_mean(r, sigma)


# fit f on P
x_p = RNG.normal(0, 1, N)
y_p = m_P(x_p) + RNG.normal(0, SIGMA, N)
a, b = np.polyfit(x_p, y_p, 1)
L = abs(a)
print(f"f(x)={a:.4f}x+{b:.4f}, L={L:.4f}")

rows = []
for shift in SHIFTS:
    for c in CONCEPTS:
        x_q = RNG.normal(shift, 1.0, N)
        y_q = m_Q(x_q, c) + RNG.normal(0, SIGMA, N)
        f_q = a * x_q + b
        f_p = a * x_p + b
        mae_p = np.mean(np.abs(f_p - y_p))
        mae_q = np.mean(np.abs(f_q - y_q))
        delta = abs(mae_q - mae_p)
        w1 = stats.wasserstein_distance(x_p, x_q)
        gp = g_D(x_q, f_q, m_P)  # g_P evaluated at Q's x with the same f
        gq = g_D(x_q, f_q, lambda x: m_Q(x, c))
        concept_term = np.mean(np.abs(gq - gp))
        bound = L * w1 + concept_term
        rows.append({"shift": shift, "concept": c, "mae_p": mae_p, "mae_q": mae_q,
                     "delta_mae": delta, "w1": w1, "L": L,
                     "concept_term": concept_term, "bound": bound,
                     "holds": bool(delta <= bound + 2e-3)})
        print(f"shift={shift:.2f} c={c:.1f} | dMAE={delta:.4f} W1={w1:.3f} "
              f"concept={concept_term:.4f} bound={bound:.4f} holds={delta <= bound + 2e-3}")

with open(os.path.join(RES, "e2_transfer.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

d = np.array([r["delta_mae"] for r in rows])
bnd = np.array([r["bound"] for r in rows])
w1s = np.array([r["w1"] for r in rows])
cs = np.array([r["concept"] for r in rows])
holds = sum(r["holds"] for r in rows)
print(f"\nbound holds in {holds}/{len(rows)} scenarios")

plt.figure(figsize=(5, 5))
plt.scatter(bnd, d, s=28, c=cs, cmap="viridis")
lim = max(bnd.max(), d.max()) * 1.08
plt.plot([0, lim], [0, lim], "k--", lw=0.8)
plt.xlabel("P2 bound  L*W1 + concept term")
plt.ylabel("observed |ΔMAE|")
plt.title("E2: decomposition bound")
plt.colorbar(label="concept drift c")
plt.tight_layout()
plt.savefig(os.path.join(RES, "e2_bound.png"), dpi=170)
plt.close()

plt.figure(figsize=(5.5, 4.2))
sc = plt.scatter(w1s, d, s=30, c=cs, cmap="viridis")
plt.xlabel("W1(P_X, Q_X)")
plt.ylabel("|ΔMAE|")
plt.title("E2: distance predicts only when concept drift is small")
plt.colorbar(sc, label="concept drift c")
plt.tight_layout()
plt.savefig(os.path.join(RES, "e2_distance_vs_delta.png"), dpi=170)
plt.close()

# phase heatmap
mat_d = np.zeros((len(SHIFTS), len(CONCEPTS)))
mat_w = np.zeros_like(mat_d)
for r in rows:
    i = SHIFTS.index(r["shift"])
    j = CONCEPTS.index(r["concept"])
    mat_d[i, j] = r["delta_mae"]
    mat_w[i, j] = r["w1"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, mat, title in zip(axes, [mat_d, mat_w], ["|ΔMAE|", "W1"]):
    im = ax.imshow(mat, aspect="auto", origin="lower")
    ax.set_xticks(range(len(CONCEPTS)))
    ax.set_xticklabels([str(c) for c in CONCEPTS])
    ax.set_yticks(range(len(SHIFTS)))
    ax.set_yticklabels([str(s) for s in SHIFTS])
    ax.set_xlabel("concept drift c")
    ax.set_ylabel("covariate shift")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(os.path.join(RES, "e2_phase.png"), dpi=170)
plt.close()

# correlations
cov = [r for r in rows if r["concept"] == 0.0]
con = [r for r in rows if r["shift"] == 0.0]
if len(cov) > 2:
    r_cov = np.corrcoef([r["w1"] for r in cov], [r["delta_mae"] for r in cov])[0, 1]
    print(f"covariate-only: corr(W1, dMAE)={r_cov:.3f}")
if len(con) > 2:
    print("concept-only: W1=0, dMAE =", [round(r["delta_mae"], 4) for r in con])
print("saved", os.path.join(RES, "e2_transfer.csv"))
