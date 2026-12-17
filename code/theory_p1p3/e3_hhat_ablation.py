# -*- coding: utf-8 -*-
"""Does h-hat mostly learn sample size?

Audit question: Sec. 7 shows cheap unlabeled statistics track n rather than drift.
h-hat is fed log n_P and log n_Q among its six features, so the same worry applies.
This script ablates the feature set with everything else fixed:

  full      : nammd, min_p, exc_max, log_nP, log_nQ, min_p_missing
  no_nammd  : min_p, exc_max, log_nP, log_nQ, min_p_missing
  no_size   : nammd, min_p, exc_max, min_p_missing
  size_only : log_nP, log_nQ
  nammd_only: nammd

Every arm sees exactly the same train/cal/test splits (one RNG stream per cell),
the same quantile-GBM, and the same conformal rank rule. Differences are therefore
attributable to the features alone.

Run: python theory_p1p3/e3_hhat_ablation.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

ALPHAS = [0.05, 0.10, 0.20]
N_REPEATS = 20
N_RANDOM = 50
SEED = 20261109

ARMS = {
    "full": ["nammd", "min_p", "exc_max", "log_nP", "log_nQ", "min_p_missing"],
    "no_nammd": ["min_p", "exc_max", "log_nP", "log_nQ", "min_p_missing"],
    "no_size": ["nammd", "min_p", "exc_max", "min_p_missing"],
    "size_only": ["log_nP", "log_nQ"],
    "nammd_only": ["nammd"],
}


def model(alpha):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        GradientBoostingRegressor(loss="quantile", alpha=1 - alpha,
                                  n_estimators=300, max_depth=2,
                                  learning_rate=0.03, random_state=0))


def gate(train, cal, test, alpha, feats, want_importance=False):
    m = model(alpha)
    m.fit(train[feats], train["S"])
    resid = cal["S"].to_numpy() - m.predict(cal[feats])
    k = int(np.ceil((len(resid) + 1) * (1 - alpha)))
    k = min(max(k, 1), len(resid))
    q = float(np.sort(resid)[k - 1])
    upper = m.predict(test[feats]) + q
    passes = upper <= 0.0
    s = test["S"].to_numpy()
    out = {
        "coverage": float(np.mean(s <= upper)),
        "false_reuse": float(np.mean((s > 0) & passes)),
        "retention": float(np.mean(passes)),
        "q": q,
    }
    if want_importance:
        gbr = m.named_steps["gradientboostingregressor"]
        out["imp"] = dict(zip(feats, gbr.feature_importances_.tolist()))
    return out


def summarise(vals):
    d = {}
    for k in ("coverage", "false_reuse", "retention", "q"):
        arr = np.array([v[k] for v in vals])
        d[k + "_mean"] = float(arr.mean())
        d[k + "_sd"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return d


df = pd.read_csv(os.path.join(RES, "e3_real_table.csv"), encoding="utf-8-sig")
sources = sorted(df["source"].unique())
print("table:", df.shape, "sources:", len(sources))
print(df.groupby("source").agg(n=("S", "size")).T.to_string())

rows, imps = [], []

# ---------------- leave-one-source-out ----------------
for alpha in ALPHAS:
    for src in sources:
        test = df[df["source"] == src]
        pool = df[df["source"] != src].reset_index(drop=True)
        if len(test) < 3 or len(pool) < 10:
            continue
        rng = np.random.RandomState(SEED)          # one stream, all arms
        splits = []
        for _ in range(N_REPEATS):
            idx = rng.permutation(len(pool))
            n_fit = int(0.7 * len(pool))
            splits.append((idx[:n_fit], idx[n_fit:]))
        for arm, feats in ARMS.items():
            vals = []
            for i_fit, i_cal in splits:
                vals.append(gate(pool.iloc[i_fit], pool.iloc[i_cal], test, alpha, feats,
                                 want_importance=(arm == "full")))
            row = {"setting": "loso", "alpha": alpha, "source": src,
                   "arm": arm, "n_feats": len(feats), "n_test": len(test)}
            row.update(summarise(vals))
            rows.append(row)
            if arm == "full":
                acc = {}
                for v in vals:
                    for f, x in v["imp"].items():
                        acc.setdefault(f, []).append(x)
                imps.append({"setting": "loso", "alpha": alpha, "source": src,
                             **{f: float(np.mean(a)) for f, a in acc.items()}})

# ---------------- random split (exchangeable reference) ----------------
for alpha in ALPHAS:
    rng = np.random.RandomState(SEED + 1)
    splits = []
    for _ in range(N_RANDOM):
        idx = rng.permutation(len(df))
        n_fit, n_cal = int(0.6 * len(df)), int(0.2 * len(df))
        splits.append((idx[:n_fit], idx[n_fit:n_fit + n_cal], idx[n_fit + n_cal:]))
    for arm, feats in ARMS.items():
        vals = []
        for i_fit, i_cal, i_te in splits:
            vals.append(gate(df.iloc[i_fit], df.iloc[i_cal], df.iloc[i_te], alpha, feats,
                             want_importance=(arm == "full")))
        row = {"setting": "random", "alpha": alpha, "source": "all",
               "arm": arm, "n_feats": len(feats), "n_test": len(splits[0][2])}
        row.update(summarise(vals))
        rows.append(row)
        if arm == "full":
            acc = {}
            for v in vals:
                for f, x in v["imp"].items():
                    acc.setdefault(f, []).append(x)
            imps.append({"setting": "random", "alpha": alpha, "source": "all",
                         **{f: float(np.mean(a)) for f, a in acc.items()}})

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "e3_hhat_ablation.csv"), index=False, encoding="utf-8-sig")
imp = pd.DataFrame(imps)
imp.to_csv(os.path.join(RES, "e3_hhat_importance.csv"), index=False, encoding="utf-8-sig")

# ---------------- report ----------------
print("\n=== random split, mean over %d repeats ===" % N_REPEATS)
for alpha in ALPHAS:
    g = out[(out.setting == "random") & (out.alpha == alpha)]
    print(f"alpha={alpha:.2f}")
    for _, r in g.iterrows():
        print(f"   {r.arm:11s} cov {r.coverage_mean:.3f} (sd {r.coverage_sd:.3f})  "
              f"FR {r.false_reuse_mean:.3f}  ret {r.retention_mean:.3f} (sd {r.retention_sd:.3f})")

print("\n=== LOSO, mean over sources (alpha=0.10) ===")
for arm in ARMS:
    g = out[(out.setting == "loso") & (out.alpha == 0.10) & (out.arm == arm)]
    print(f"   {arm:11s} cov {g.coverage_mean.mean():.3f}  FR {g.false_reuse_mean.mean():.3f}  "
          f"ret {g.retention_mean.mean():.3f}")

print("\n=== per-source LOSO retention, alpha=0.10 ===")
p = out[(out.setting == "loso") & (out.alpha == 0.10)].pivot_table(
    index="source", columns="arm", values="retention_mean")
print(p.round(3).to_string())

print("\n=== per-source LOSO coverage, alpha=0.10 ===")
p2 = out[(out.setting == "loso") & (out.alpha == 0.10)].pivot_table(
    index="source", columns="arm", values="coverage_mean")
print(p2.round(3).to_string())

print("\n=== impurity importance of the full model (mean over cells) ===")
cols = [c for c in imp.columns if c not in ("setting", "alpha", "source")]
print(imp.groupby("setting")[cols].mean().round(3).T.to_string())
print("\nsaved:", os.path.join(RES, "e3_hhat_ablation.csv"))
