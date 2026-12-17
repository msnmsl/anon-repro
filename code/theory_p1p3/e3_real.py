# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""E3 real: conformal gate calibration on real domain pairs.

Sources:
  public  : w1_pairs.csv (9 benchmarks, d_tau / keep_tau, tolerance 0.10)
  slag    : e12_slag_pairs.csv (time/furnace pairs, dMAE, keep_0.109)
  iron_temp: e5_irontemp_pairs.csv (dMAE, keep5)
  iron_vision: x4_domain_error.csv (35 perturbations, delta MAE, tolerance 0.03)

Target S = normalized margin above tolerance:
  public     : |d_tau| / 0.10 - 1   (ranking-stability margin, keep at |d_tau| <= 0.10)
  slag       : dMAE  / 0.109 - 1   (error margin, GUM tolerance of Eq. 2)
  iron_temp  : dMAE  / 5.0   - 1   (error margin, 5 degC)
  iron_vision: delta / 0.03  - 1   (error margin, iron-vision tolerance delta = 0.03)

The public sweeps carry no MAE, so their margin is the ranking-stability margin
|d_tau|; its normalizer is the same 0.10 that the keep_tau verdict uses, so that
S <= 0 and keep_tau=True coincide up to the boundary tie at |d_tau| = 0.10.

Run: python theory_p1p3/e3_real.py
Outputs: theory_p1p3/results/e3_real.csv, e3_real.png
"""
import os
import sys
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
os.makedirs(RES, exist_ok=True)

W1 = P("output_nammd_exp/w1_20261030/w1_pairs.csv")
SLAG = P("output_nammd_exp/slag_domain_20261030/e12_slag_pairs.csv")
ITEMP = P("output_nammd_exp/irontemp_domain_20261030/e5_irontemp_pairs.csv")
X4 = P("output_nammd_exp/x4_domain_error.csv")

ALPHAS = [0.05, 0.10, 0.20]
N_REPEATS = 20
N_GROUPED = 200
RNG = np.random.RandomState(20261109)
RNG_G = np.random.RandomState(20261119)   # separate stream: the grouped arm must not
                                          # perturb the pair-level draws above


def build_table():
    rows = []
    # public benchmarks
    w = pd.read_csv(W1, encoding="utf-8-sig")
    w = w.dropna(subset=["d_tau", "keep_tau"])
    for _, r in w.iterrows():
        rows.append({
            "source": "public_" + str(r["dataset"]),
            "nammd": float(r["nammd_agg"]),
            "min_p": float(r["min_p"]) if pd.notna(r["min_p"]) else np.nan,
            "exc_max": float(r["exc_max"]) if pd.notna(r["exc_max"]) else np.nan,
            "n_P": float(r["n_P"]), "n_Q": float(r["n_Q"]),
            "S": float(r["d_tau"]) / 0.10 - 1.0,
            "keep": bool(r["keep_tau"]),
        })
    # slag
    s = pd.read_csv(SLAG, encoding="utf-8-sig")
    s = s.dropna(subset=["nammd_agg", "dMAE", "keep_0.109"])
    for _, r in s.iterrows():
        rows.append({
            "source": "slag_" + str(r["exp"]),
            "nammd": float(r["nammd_agg"]),
            "min_p": float(r["min_p"]) if pd.notna(r["min_p"]) else np.nan,
            "exc_max": float(r["exc_max"]) if pd.notna(r["exc_max"]) else np.nan,
            "n_P": float(r["n_P"]), "n_Q": float(r["n_Q"]),
            "S": float(r["dMAE"]) / 0.109 - 1.0,
            "keep": bool(int(r["keep_0.109"])),
        })
    # iron_temp
    t = pd.read_csv(ITEMP, encoding="utf-8-sig")
    t = t.dropna(subset=["dMAE", "keep5"])
    for _, r in t.iterrows():
        rows.append({
            "source": "iron_temp",
            "nammd": float(r["nammd"]),
            "min_p": float(r["min_p"]) if pd.notna(r["min_p"]) else np.nan,
            "exc_max": float(r["exc_max"]) if pd.notna(r["exc_max"]) else np.nan,
            "n_P": float(r["nP"]), "n_Q": float(r["nQ"]),
            "S": float(r["dMAE"]) / 5.0 - 1.0,
            "keep": bool(int(r["keep5"])),
        })
    # iron vision perturbations
    x = pd.read_csv(X4, encoding="utf-8-sig")
    x = x[x["condition"] != "baseline"]
    for _, r in x.iterrows():
        rows.append({
            "source": "iron_vision",
            "nammd": float(r["nammd_mean"]),
            "min_p": np.nan,
            "exc_max": np.nan,
            "n_P": 66.0, "n_Q": 66.0,
            "S": float(r["delta_sample_mae"]) / 0.03 - 1.0,
            "keep": bool(float(r["delta_sample_mae"]) <= 0.03),
        })
    df = pd.DataFrame(rows)
    df["min_p_missing"] = df["min_p"].isna().astype(float)
    df["log_nP"] = np.log1p(df["n_P"])
    df["log_nQ"] = np.log1p(df["n_Q"])
    df["min_p"] = df["min_p"].fillna(1.0)
    df["exc_max"] = df["exc_max"].fillna(0.0)
    return df


FEATS = ["nammd", "min_p", "exc_max", "log_nP", "log_nQ", "min_p_missing"]


def fit_gate(train, cal, test, alpha):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          GradientBoostingRegressor(loss="quantile", alpha=1 - alpha,
                                                    n_estimators=300, max_depth=2,
                                                    learning_rate=0.03, random_state=0))
    model.fit(train[FEATS], train["S"])
    pred_cal = model.predict(cal[FEATS])
    resid = cal["S"].to_numpy() - pred_cal
    k = int(np.ceil((len(resid) + 1) * (1 - alpha)))
    k = min(max(k, 1), len(resid))
    q = float(np.sort(resid)[k - 1])
    pred_test = model.predict(test[FEATS])
    upper = pred_test + q
    passes = upper <= 0.0
    s = test["S"].to_numpy()
    return {
        "coverage": float(np.mean(s <= upper)),
        "false_reuse": float(np.mean((s > 0) & passes)),
        "retention": float(np.mean(passes)),
        "safe_frac": float(np.mean(s <= 0)),
        "n_test": int(len(s)),
        "q": q,
    }


df = build_table()
print(df.groupby("source").agg(n=("S", "size"), safe=("keep", "mean"),
                               mean_S=("S", "mean")).round(3).to_string())
df.to_csv(os.path.join(RES, "e3_real_table.csv"), index=False, encoding="utf-8-sig")

results = []
sources = sorted(df["source"].unique())

for alpha in ALPHAS:
    # leave-one-source-out
    for src in sources:
        test = df[df["source"] == src]
        pool = df[df["source"] != src]
        if len(test) < 3 or len(pool) < 10:
            continue
        vals = []
        for _ in range(N_REPEATS):
            idx = RNG.permutation(len(pool))
            n_fit = int(0.7 * len(pool))
            train, cal = pool.iloc[idx[:n_fit]], pool.iloc[idx[n_fit:]]
            vals.append(fit_gate(train, cal, test, alpha))
        row = {"setting": "leave_one_source_out", "source": src, "alpha": alpha,
               "n_test": len(test)}
        for k in ("coverage", "false_reuse", "retention", "safe_frac"):
            arr = np.array([v[k] for v in vals])
            row[k + "_mean"] = float(arr.mean())
            row[k + "_sd"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        results.append(row)
        print(f"[LOSO alpha={alpha} {src:22s}] n={len(test):3d} "
              f"cov={row['coverage_mean']:.3f} fr={row['false_reuse_mean']:.3f} "
              f"ret={row['retention_mean']:.3f} safe={row['safe_frac_mean']:.3f}")

    # random split at the pair level. Pairs from one source can land in fit, cal,
    # and test at once, so the calibration law shares source identity with the
    # test rows; this is an upper bound, not an exchangeable reference.
    vals = []
    for _ in range(50):
        idx = RNG.permutation(len(df))
        n_fit, n_cal = int(0.6 * len(df)), int(0.2 * len(df))
        train = df.iloc[idx[:n_fit]]
        cal = df.iloc[idx[n_fit:n_fit + n_cal]]
        test = df.iloc[idx[n_fit + n_cal:]]
        vals.append(fit_gate(train, cal, test, alpha))
    row = {"setting": "random", "source": "all", "alpha": alpha, "n_test": len(test)}
    for k in ("coverage", "false_reuse", "retention", "safe_frac"):
        arr = np.array([v[k] for v in vals])
        row[k + "_mean"] = float(arr.mean())
        row[k + "_sd"] = float(arr.std(ddof=1))
    results.append(row)
    print(f"[random alpha={alpha}] cov={row['coverage_mean']:.3f} "
          f"fr={row['false_reuse_mean']:.3f} ret={row['retention_mean']:.3f}")

    # random split at the source level: whole sources go to one side only, so no
    # test pair shares a source with any fit or calibration pair.
    grp = df.groupby("source")
    sizes = grp.size().to_dict()
    vals, n_cal_g, n_test_g = [], [], []
    for _ in range(N_GROUPED):
        order = RNG_G.permutation(len(sizes))
        names = [list(sizes)[i] for i in order]
        n_tot = len(df)
        cal_s, test_s, fit_s = [], [], []
        for nm in names:
            if sum(sizes[x] for x in cal_s) < 0.2 * n_tot:
                cal_s.append(nm)
            elif sum(sizes[x] for x in test_s) < 0.2 * n_tot:
                test_s.append(nm)
            else:
                fit_s.append(nm)
        train = df[df["source"].isin(fit_s)]
        cal = df[df["source"].isin(cal_s)]
        test = df[df["source"].isin(test_s)]
        if len(cal) < 5 or len(test) < 5 or len(train) < 10:
            continue
        vals.append(fit_gate(train, cal, test, alpha))
        n_cal_g.append(len(cal))
        n_test_g.append(len(test))
    row = {"setting": "random_grouped", "source": "all", "alpha": alpha,
           "n_test": int(np.mean(n_test_g)) if n_test_g else 0,
           "n_cal": int(np.mean(n_cal_g)) if n_cal_g else 0}
    for k in ("coverage", "false_reuse", "retention", "safe_frac"):
        arr = np.array([v[k] for v in vals])
        row[k + "_mean"] = float(arr.mean())
        row[k + "_sd"] = float(arr.std(ddof=1))
    results.append(row)
    print(f"[grouped  alpha={alpha}] cov={row['coverage_mean']:.3f} "
          f"fr={row['false_reuse_mean']:.3f} ret={row['retention_mean']:.3f} "
          f"(n_cal={row['n_cal']}, n_test={row['n_test']}, {len(vals)} reps)")

out = pd.DataFrame(results)
out.to_csv(os.path.join(RES, "e3_real.csv"), index=False, encoding="utf-8-sig")

# plot per-source coverage at alpha=0.1
plt.figure(figsize=(8, 4))
g = out[(out.alpha == 0.10) & (out.setting == "leave_one_source_out")]
plt.bar(g["source"], g["coverage_mean"])
plt.axhline(0.9, color="k", ls="--", lw=0.8, label="1-alpha=0.90")
plt.xticks(rotation=45, ha="right", fontsize=7)
plt.ylabel("coverage")
plt.title("E3 real: leave-one-source-out conformal coverage (alpha=0.10)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(RES, "e3_real.png"), dpi=170)
plt.close()
print("saved", os.path.join(RES, "e3_real.csv"))
