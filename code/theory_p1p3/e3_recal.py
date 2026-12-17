# -*- coding: utf-8 -*-
"""Per-source recalibration for the conformal reuse gate.

Question: if a new site provides k labeled anchor pairs, does calibration recover
coverage that leave-one-source-out (LOSO) loses?

Settings per held-out source:
  no_recal   : q from a random 30% of the other sources (LOSO baseline)
  anchor_q   : q from k anchors of the held-out source
  anchor_bq  : per-source bias b + q from k anchors (b = median residual)

Run: python theory_p1p3/e3_recal.py
Outputs: theory_p1p3/results/e3_recal.csv, e3_recal.png
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TABLE = os.path.join(RES, "e3_real_table.csv")

FEATS = ["nammd", "min_p", "exc_max", "log_nP", "log_nQ", "min_p_missing"]
ALPHAS = [0.05, 0.10, 0.20]
KS = [3, 5, 10]
N_REPEATS = 100
RNG = np.random.RandomState(20261109)

df = pd.read_csv(TABLE, encoding="utf-8-sig")
sources = sorted(df["source"].unique())
print(df.groupby("source").size().to_string())


def fit_model(train, alpha):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          GradientBoostingRegressor(loss="quantile", alpha=1 - alpha,
                                                    n_estimators=300, max_depth=2,
                                                    learning_rate=0.03, random_state=0))
    model.fit(train[FEATS], train["S"])
    return model


def quantile_q(resid, alpha):
    k = int(np.ceil((len(resid) + 1) * (1 - alpha)))
    k = min(max(k, 1), len(resid))
    return float(np.sort(resid)[k - 1])


def score(test, pred, b, q):
    upper = pred + b + q
    s = test["S"].to_numpy()
    return {
        "coverage": float(np.mean(s <= upper)),
        "false_reuse": float(np.mean((s > 0) & (upper <= 0))),
        "retention": float(np.mean(upper <= 0)),
        "safe_frac": float(np.mean(s <= 0)),
        "n_test": int(len(s)),
    }


results = []
for alpha in ALPHAS:
    for src in sources:
        test_all = df[df["source"] == src]
        pool = df[df["source"] != src]
        if len(test_all) < 4 or len(pool) < 10:
            continue
        model = fit_model(pool, alpha)
        pred_pool = model.predict(pool[FEATS])
        resid_pool = pool["S"].to_numpy() - pred_pool

        # no_recal: 30% of the other sources as calibration
        vals = []
        n_cal = max(3, int(0.3 * len(pool)))
        for _ in range(N_REPEATS):
            idx = RNG.permutation(len(pool))
            cal = pool.iloc[idx[:n_cal]]
            pred_cal = model.predict(cal[FEATS])
            q = quantile_q(cal["S"].to_numpy() - pred_cal, alpha)
            pred_test = model.predict(test_all[FEATS])
            vals.append(score(test_all, pred_test, 0.0, q))
        row = {"alpha": alpha, "source": src, "k": 0, "setting": "no_recal",
               "n_source": len(test_all)}
        for key in ("coverage", "false_reuse", "retention", "safe_frac"):
            arr = np.array([v[key] for v in vals])
            row[key + "_mean"] = float(arr.mean())
            row[key + "_sd"] = float(arr.std(ddof=1))
        results.append(row)
        print(f"[alpha={alpha} {src:22s} no_recal] cov={row['coverage_mean']:.3f} "
              f"fr={row['false_reuse_mean']:.3f} ret={row['retention_mean']:.3f}")

        # anchor recalibration
        for k in KS:
            if len(test_all) < k + 2:
                continue
            for setting in ("anchor_q", "anchor_bq"):
                vals = []
                for _ in range(N_REPEATS):
                    idx = RNG.permutation(len(test_all))
                    anc = test_all.iloc[idx[:k]]
                    test = test_all.iloc[idx[k:]]
                    pred_anc = model.predict(anc[FEATS])
                    resid_anc = anc["S"].to_numpy() - pred_anc
                    if setting == "anchor_bq":
                        b = float(np.median(resid_anc))
                        q = quantile_q(anc["S"].to_numpy() - (pred_anc + b), alpha)
                    else:
                        b = 0.0
                        q = quantile_q(resid_anc, alpha)
                    pred_test = model.predict(test[FEATS])
                    vals.append(score(test, pred_test, b, q))
                row = {"alpha": alpha, "source": src, "k": k, "setting": setting,
                       "n_source": len(test_all)}
                for key in ("coverage", "false_reuse", "retention", "safe_frac"):
                    arr = np.array([v[key] for v in vals])
                    row[key + "_mean"] = float(arr.mean())
                    row[key + "_sd"] = float(arr.std(ddof=1))
                results.append(row)
                print(f"[alpha={alpha} {src:22s} k={k:2d} {setting}] "
                      f"cov={row['coverage_mean']:.3f} fr={row['false_reuse_mean']:.3f} "
                      f"ret={row['retention_mean']:.3f}")

out = pd.DataFrame(results)
out.to_csv(os.path.join(RES, "e3_recal.csv"), index=False, encoding="utf-8-sig")

# summary: mean coverage across sources, weighted by n_source
summary = []
for alpha in ALPHAS:
    for setting in ("no_recal", "anchor_q", "anchor_bq"):
        for k in ([0] if setting == "no_recal" else KS):
            g = out[(out.alpha == alpha) & (out.setting == setting) & (out.k == k)]
            if g.empty:
                continue
            w = g["n_source"].to_numpy(float)
            summary.append({
                "alpha": alpha, "setting": setting, "k": k,
                "coverage": float(np.average(g["coverage_mean"], weights=w)),
                "false_reuse": float(np.average(g["false_reuse_mean"], weights=w)),
                "retention": float(np.average(g["retention_mean"], weights=w)),
                "n_sources": int(len(g)),
            })
summ = pd.DataFrame(summary)
summ.to_csv(os.path.join(RES, "e3_recal_summary.csv"), index=False, encoding="utf-8-sig")
print("\n=== weighted summary ===")
print(summ.round(3).to_string(index=False))

# plot at alpha=0.10
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, setting in zip(axes, ("anchor_q", "anchor_bq")):
    g = out[(out.alpha == 0.10) & (out.setting == setting)]
    for src, gg in g.groupby("source"):
        gg = gg.sort_values("k")
        ax.plot([0] + gg["k"].tolist(),
                [out[(out.alpha == 0.10) & (out.setting == "no_recal") &
                     (out.source == src)]["coverage_mean"].iloc[0]] + gg["coverage_mean"].tolist(),
                marker="o", ms=3, lw=1, label=src)
    ax.axhline(0.9, color="k", ls="--", lw=0.8)
    ax.set_title(f"{setting} (alpha=0.10)")
    ax.set_xlabel("anchor pairs k")
    ax.set_ylabel("coverage")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=6, ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(RES, "e3_recal.png"), dpi=170)
plt.close()
print("saved", os.path.join(RES, "e3_recal.csv"))
