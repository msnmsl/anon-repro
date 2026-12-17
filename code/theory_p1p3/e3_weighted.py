# -*- coding: utf-8 -*-
"""E3 weighted: does weighted split conformal buy anything at the pair level?

The paper claims that under covariate shift with a bounded density ratio the
gate keeps false reuse <= alpha if the calibration residuals are reweighted by
dQ/dP. That claim was never tested. This script tests it on the same 146-pair
table and the same leave-one-source-out splits as e3_real.py, so the only
difference between the two arms is the quantile rule.

Weighted conformal (Tibshirani et al. 2019, one-sided upper bound):
  ratio  w(z) = dQ/dP(z), estimated by logistic regression on the six label-free
         features, fitted on {calibration pairs: 0, target-source pairs: 1},
         with the Bayes-rule constant pi/(1-pi) kept, then clipped at WMAX.
  quantile q_w = inf{ t : sum_{i: R_i <= t} w_i / (sum_i w_i + 1) >= 1 - alpha }
         the trailing +1 is the target point's own weight, i.e. the +inf atom
         that makes the bound conservative.
  gate    upper = h(z_Q) + q_w.

Outputs: results/e3_weighted.csv, results/e3_weighted_repeats.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

FEATS = ["nammd", "min_p", "exc_max", "log_nP", "log_nQ", "min_p_missing"]
ALPHAS = [0.05, 0.10, 0.20]
N_REPEATS = 20
WMAX = 20.0          # bounded-density-ratio assumption, stated in the paper
RNG = np.random.RandomState(20261118)

df = pd.read_csv(os.path.join(RES, "e3_real_table.csv"), encoding="utf-8-sig")
print(df.groupby("source").size().to_string())
print("total pairs:", len(df))


def fit_h(train, alpha):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          GradientBoostingRegressor(loss="quantile", alpha=1 - alpha,
                                                    n_estimators=300, max_depth=2,
                                                    learning_rate=0.03, random_state=0))
    model.fit(train[FEATS], train["S"])
    return model


def rank_quantile(resid, alpha):
    k = int(np.ceil((len(resid) + 1) * (1 - alpha)))
    k = min(max(k, 1), len(resid))
    return float(np.sort(resid)[k - 1])


def density_ratio(cal, target, C=1.0, lo=1.0 / WMAX, hi=WMAX):
    """w_i = dQ/dP(z_i) up to the Bayes constant, clipped to [lo, hi]."""
    X = np.vstack([cal[FEATS].to_numpy(), target[FEATS].to_numpy()])
    y = np.r_[np.zeros(len(cal)), np.ones(len(target))]
    clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        LogisticRegression(max_iter=2000, C=C))
    clf.fit(X, y)
    p1 = clf.predict_proba(cal[FEATS].to_numpy())[:, 1]
    p1 = np.clip(p1, 1e-6, 1 - 1e-6)
    pi = len(target) / len(y)
    w = (pi / (1 - pi)) * (p1 / (1 - p1))
    return np.clip(w, lo, hi)


def weighted_quantile(resid, w, alpha):
    """One-sided weighted quantile with the +inf atom weighted 1."""
    order = np.argsort(resid)
    r, ww = np.asarray(resid)[order], np.asarray(w)[order]
    cum = np.cumsum(ww) / (ww.sum() + 1.0)
    hit = np.nonzero(cum >= 1 - alpha)[0]
    if len(hit) == 0:
        return np.inf
    return float(r[hit[0]])


def score(test, upper, alpha):
    s = test["S"].to_numpy()
    passes = upper <= 0.0
    return {
        "coverage": float(np.mean(s <= upper)),
        "false_reuse": float(np.mean((s > 0) & passes)),
        "retention": float(np.mean(passes)),
        "safe_frac": float(np.mean(s <= 0)),
        "q": float(np.mean(upper - upper)),  # placeholder, overwritten below
    }


rows, reps = [], []
sources = sorted(df["source"].unique())
ARMS = [("plain", None),
        ("w_base", dict(C=1.0, lo=1.0 / WMAX, hi=WMAX)),
        ("w_reg", dict(C=0.01, lo=1.0 / WMAX, hi=WMAX)),
        ("w_mild", dict(C=1.0, lo=0.2, hi=5.0))]

for alpha in ALPHAS:
    for src in sources:
        test = df[df["source"] == src]
        pool = df[df["source"] != src]
        if len(test) < 3 or len(pool) < 10:
            continue
        for rep in range(N_REPEATS):
            idx = RNG.permutation(len(pool))
            n_fit = int(0.7 * len(pool))
            train, cal = pool.iloc[idx[:n_fit]], pool.iloc[idx[n_fit:]]
            model = fit_h(train, alpha)
            resid = (cal["S"] - model.predict(cal[FEATS])).to_numpy()
            pred = model.predict(test[FEATS])
            s = test["S"].to_numpy()

            for arm, kw in ARMS:
                if arm == "plain":
                    q, ess, wmed, wmx = rank_quantile(resid, alpha), np.nan, np.nan, np.nan
                else:
                    w = density_ratio(cal, test, **kw)
                    q = weighted_quantile(resid, w, alpha)
                    ess = float(w.sum() ** 2 / (w ** 2).sum())
                    wmed, wmx = float(np.median(w)), float(w.max())
                upper = pred + q
                passes = upper <= 0.0
                reps.append({"alpha": alpha, "source": src, "rep": rep, "arm": arm,
                             "q": q, "q_inf": bool(np.isinf(q)),
                             "coverage": float(np.mean(s <= upper)),
                             "false_reuse": float(np.mean((s > 0) & passes)),
                             "retention": float(np.mean(passes)),
                             "safe_frac": float(np.mean(s <= 0)),
                             "ess": ess, "w_med": wmed, "w_max": wmx})

rp = pd.DataFrame(reps)
rp.to_csv(os.path.join(RES, "e3_weighted_repeats.csv"), index=False, encoding="utf-8-sig")

for alpha in ALPHAS:
    for src in sources:
        g = rp[(rp.alpha == alpha) & (rp.source == src)]
        if g.empty:
            continue
        row = {"alpha": alpha, "source": src, "n_test": int((df["source"] == src).sum())}
        for arm, _kw in ARMS:
            a = g[g.arm == arm]
            for k in ("coverage", "false_reuse", "retention", "q"):
                row[f"{k}_{arm}"] = float(a[k].mean())
            row[f"qinf_{arm}"] = float(a["q_inf"].mean())
        row["ess_w_base"] = float(g[g.arm == "w_base"]["ess"].mean())
        row["w_max_w_base"] = float(g[g.arm == "w_base"]["w_max"].mean())
        rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "e3_weighted.csv"), index=False, encoding="utf-8-sig")

print("\n=== per source, alpha=0.10 ===")
v = out[out.alpha == 0.10]
cols = ["source", "n_test", "coverage_plain", "coverage_w_base", "coverage_w_reg",
        "coverage_w_mild", "retention_plain", "retention_w_base", "retention_w_reg",
        "retention_w_mild", "qinf_w_base"]
print(v[cols].round(3).to_string(index=False))

print("\n=== mean over sources ===")
for alpha in ALPHAS:
    g = out[out.alpha == alpha]
    line = f"alpha={alpha:.2f}"
    for arm, _kw in ARMS:
        line += (f" | {arm}: cov {g['coverage_' + arm].mean():.3f} "
                 f"FR {g['false_reuse_' + arm].mean():.3f} "
                 f"ret {g['retention_' + arm].mean():.3f}")
    print(line)
print("\nq=+inf share (w_base): ", round(float(rp[rp.arm == 'w_base']['q_inf'].mean()), 3))
print("mean ESS (w_base):", round(float(rp[rp.arm == 'w_base']['ess'].mean()), 1),
      "of", int(len(df) * 0.3), "calibration pairs")
print("saved", os.path.join(RES, "e3_weighted.csv"))
