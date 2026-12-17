# -*- coding: utf-8 -*-
"""E3: synthetic validation of P3 (conformal gate for verdict reuse).

Reference P: x~N(0,1), y=m_P(x)+N(0,0.3^2), m_P(x)=0.8x+0.5 sin(2x).
Target Q(shift,c): x~N(shift,1), y=m_P(x)+c*x+noise.
Score S = (MAE_Q(f) - MAE_P(f))/delta - 1 (signed; S<=0 means safe reuse).
Features z (label-free): W1, MMD, mean shift, variance ratio.

Settings:
  exchangeable  : fit/cal/test domains i.i.d. from the same (shift,c) distribution
  non-exchange  : fit/cal mild, test strong (exchangeability broken)
  uninformative : z replaced by noise (gate should abstain)

Run: python theory_p1p3/e3_gate.py
Outputs: theory_p1p3/results/e3_gate.csv, e3_coverage.png, e3_tradeoff.png
"""
import csv
import os
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
RNG = np.random.RandomState(20261109)

SIGMA = 0.3
DELTA = 0.02
N_DOMAIN = 2000
N_MMD = 300
B_DOMAINS = 600
ALPHAS = [0.05, 0.10, 0.20]
N_REPEATS = 20


def m_P(x):
    return 0.8 * x + 0.5 * np.sin(2.0 * x)


def fit_f():
    x = RNG.normal(0, 1, 50000)
    y = m_P(x) + RNG.normal(0, SIGMA, x.size)
    a, b = np.polyfit(x, y, 1)
    return a, b


A_F, B_F = fit_f()
print(f"f(x)={A_F:.4f}x+{B_F:.4f}")

# fixed reference sample for W1/MMD and MAE_P
X_P = RNG.normal(0, 1, 20000)
Y_P = m_P(X_P) + RNG.normal(0, SIGMA, X_P.size)
MAE_P = float(np.mean(np.abs(A_F * X_P + B_F - Y_P)))
X_P_MMD = X_P[:N_MMD]


def rbf_mmd2(x, y, sigma=None):
    if sigma is None:
        z = np.concatenate([x, y])
        d = np.abs(z[:, None] - z[None, :])
        sigma = np.median(d[d > 0]) if np.any(d > 0) else 1.0
    xx = np.exp(-((x[:, None] - x[None, :]) ** 2) / (2 * sigma ** 2))
    yy = np.exp(-((y[:, None] - y[None, :]) ** 2) / (2 * sigma ** 2))
    xy = np.exp(-((x[:, None] - y[None, :]) ** 2) / (2 * sigma ** 2))
    return float(xx.mean() + yy.mean() - 2 * xy.mean())


def make_domain(shift, c):
    x = RNG.normal(shift, 1.0, N_DOMAIN)
    y = m_P(x) + c * x + RNG.normal(0, SIGMA, x.size)
    pred = A_F * x + B_F
    mae = float(np.mean(np.abs(pred - y)))
    s = (mae - MAE_P - DELTA)/DELTA  # signed normalized transfer score; S<=0 means safe reuse
    xq = x[:N_MMD]
    z = np.array([
        stats.wasserstein_distance(X_P, x),
        rbf_mmd2(X_P_MMD, xq),
        abs(np.mean(x) - np.mean(X_P)),
        abs(np.std(x) / np.std(X_P) - 1.0),
    ])
    return z, s


def gen_domains(n, shift_lo, shift_hi, c_lo, c_hi):
    zs, ss, params = [], [], []
    for _ in range(n):
        shift = RNG.uniform(shift_lo, shift_hi)
        c = RNG.uniform(c_lo, c_hi)
        z, s = make_domain(shift, c)
        zs.append(z)
        ss.append(s)
        params.append((shift, c))
    return np.asarray(zs), np.asarray(ss), np.asarray(params)


def conformal_gate(z_fit, s_fit, z_cal, s_cal, z_test, s_test, alpha,
                   reject_z_fit=None, reject_threshold=None):
    """Split-conformal gate. Returns coverage, false-reuse, retention, abstain."""
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(z_fit, s_fit)
    pred_cal = model.predict(z_cal)
    # one-sided conformal: upper bound on S, so use signed residuals
    resid = s_cal - pred_cal
    k = int(np.ceil((len(resid) + 1) * (1 - alpha)))
    k = min(max(k, 1), len(resid))
    q = float(np.sort(resid)[k - 1])
    pred_test = model.predict(z_test)
    upper = pred_test + q
    passes = upper <= 0.0
    if reject_threshold is not None:
        # diagnostic: abstain if the W1 feature exceeds the fit-domain 95th pct
        passes = passes & (z_test[:, 0] <= reject_threshold)
    coverage = float(np.mean(s_test <= upper))
    false_reuse = float(np.mean((s_test > 0) & passes))
    retention = float(np.mean(passes))
    abstain = 1.0 - retention
    return coverage, false_reuse, retention, abstain, q


def summarize(rows):
    out = {}
    for key in ("coverage", "false_reuse", "retention", "abstain"):
        vals = np.array([r[key] for r in rows])
        out[key + "_mean"] = float(vals.mean())
        out[key + "_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


results = []

# Build domain banks once (reused across alphas).
z_cov, s_cov, _ = gen_domains(B_DOMAINS, 0.0, 1.5, 0.0, 0.0)
z_con, s_con, _ = gen_domains(B_DOMAINS, 0.0, 0.0, 0.0, 0.6)
z_mix, s_mix, _ = gen_domains(B_DOMAINS, 0.0, 1.5, 0.0, 0.4)
z_mild, s_mild, _ = gen_domains(300, 0.0, 0.5, 0.0, 0.0)
z_strong, s_strong, _ = gen_domains(150, 1.0, 2.0, 0.0, 0.0)
z_rand = RNG.normal(size=z_cov.shape)


def run_exchangeable(name, z, s, alpha):
    rows = []
    for _ in range(N_REPEATS):
        idx = RNG.permutation(len(z))
        fit, cal, test = idx[:300], idx[300:450], idx[450:600]
        cov, fr, ret, ab, q = conformal_gate(z[fit], s[fit], z[cal], s[cal],
                                             z[test], s[test], alpha)
        rows.append({"coverage": cov, "false_reuse": fr, "retention": ret, "abstain": ab})
    agg = summarize(rows)
    agg.update({"setting": name, "alpha": alpha, "q_median": q})
    print(f"[{name} alpha={alpha}] coverage={agg['coverage_mean']:.3f}"
          f"±{agg['coverage_sd']:.3f} false_reuse={agg['false_reuse_mean']:.3f}"
          f" retention={agg['retention_mean']:.3f}")
    return agg


for alpha in ALPHAS:
    results.append(run_exchangeable("covariate", z_cov, s_cov, alpha))
    results.append(run_exchangeable("concept", z_con, s_con, alpha))
    results.append(run_exchangeable("mixed", z_mix, s_mix, alpha))
    results.append(run_exchangeable("uninformative", z_rand, s_cov, alpha))

    # non-exchangeable: fit/cal mild, test strong
    rows = []
    for _ in range(N_REPEATS):
        idx = RNG.permutation(300)
        fit, cal = idx[:150], idx[150:]
        thr = float(np.percentile(z_mild[fit, 0], 95))
        cov, fr, ret, ab, q = conformal_gate(z_mild[fit], s_mild[fit],
                                             z_mild[cal], s_mild[cal],
                                             z_strong, s_strong, alpha,
                                             reject_threshold=thr)
        rows.append({"coverage": cov, "false_reuse": fr, "retention": ret, "abstain": ab})
    agg = summarize(rows)
    agg.update({"setting": "non_exchangeable", "alpha": alpha, "q_median": q})
    results.append(agg)
    print(f"[non-exchange alpha={alpha}] coverage={agg['coverage_mean']:.3f}"
          f"±{agg['coverage_sd']:.3f} false_reuse={agg['false_reuse_mean']:.3f}"
          f" retention={agg['retention_mean']:.3f}")

with open(os.path.join(RES, "e3_gate.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    w.writeheader()
    w.writerows(results)

# plot coverage vs alpha
plt.figure(figsize=(5.2, 4.0))
for setting in ("covariate", "concept", "mixed", "non_exchangeable", "uninformative"):
    g = [r for r in results if r["setting"] == setting]
    if not g:
        continue
    plt.errorbar([r["alpha"] for r in g], [r["coverage_mean"] for r in g],
                 yerr=[r["coverage_sd"] for r in g], marker="o", capsize=3, label=setting)
plt.plot([0, 0.22], [0, 0.22], "k--", lw=0.8, label="ideal 1-alpha")
plt.xlabel("alpha")
plt.ylabel("coverage")
plt.title("E3: conformal coverage")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(RES, "e3_coverage.png"), dpi=170)
plt.close()

# tradeoff bar
labels = [f"{r['setting']}\nα={r['alpha']}" for r in results]
plt.figure(figsize=(9, 3.8))
x = np.arange(len(results))
plt.bar(x - 0.2, [r["retention_mean"] for r in results], width=0.4, label="retention")
plt.bar(x + 0.2, [r["false_reuse_mean"] for r in results], width=0.4, label="false reuse")
plt.xticks(x, labels, fontsize=7)
plt.legend(fontsize=8)
plt.title("E3: gate trade-off")
plt.tight_layout()
plt.savefig(os.path.join(RES, "e3_tradeoff.png"), dpi=170)
plt.close()

print("saved", os.path.join(RES, "e3_gate.csv"))
