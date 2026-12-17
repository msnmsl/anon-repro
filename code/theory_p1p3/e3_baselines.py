# -*- coding: utf-8 -*-
"""E3 baselines: compare the conformal gate with always/never, distance, and min_p gates.

Uses the same unified real-domain table and the same random/LOSO protocols as e3_real.py.
Metrics are conditional: safe_reuse = P(pass | S<=0), false_reuse = P(pass | S>0),
retention = P(pass).

Outputs: theory_p1p3/results/e3_baselines.csv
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
TABLE = os.path.join(RES, "e3_real_table.csv")
OUT = os.path.join(RES, "e3_baselines.csv")

ALPHAS = [0.05, 0.10, 0.20]
N_REPEATS = 20
N_GROUPED = 200
RNG = np.random.RandomState(20261109)
RNG_G = np.random.RandomState(20261119)   # same stream and same draw order as e3_real.py,
                                          # so the grouped partitions are identical
FEATS = ["nammd", "min_p", "exc_max", "log_nP", "log_nQ", "min_p_missing"]


def conformal_pass(train, cal, test, alpha):
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        GradientBoostingRegressor(loss="quantile", alpha=1 - alpha,
                                  n_estimators=300, max_depth=2,
                                  learning_rate=0.03, random_state=0),
    )
    model.fit(train[FEATS], train["S"])
    pred_cal = model.predict(cal[FEATS])
    resid = cal["S"].to_numpy() - pred_cal
    k = int(np.ceil((len(resid) + 1) * (1 - alpha)))
    k = min(max(k, 1), len(resid))
    q = float(np.sort(resid)[k - 1])
    upper = model.predict(test[FEATS]) + q
    return upper <= 0.0


def distance_pass(train, cal, test):
    """Threshold on NAMMD; tau chosen on calibration to maximize F1 for safe pairs."""
    x = cal["nammd"].to_numpy()
    y = (cal["S"].to_numpy() <= 0).astype(int)
    if y.sum() == 0:
        tau = np.quantile(x, 0.2)
    elif y.sum() == len(y):
        tau = np.quantile(x, 0.8)
    else:
        order = np.argsort(x)
        xs, ys = x[order], y[order]
        best_tau, best_f1 = np.median(x), -1.0
        for i in range(len(xs) - 1):
            tau = 0.5 * (xs[i] + xs[i + 1])
            pred = x <= tau
            tp = np.sum(pred & (y == 1))
            fp = np.sum(pred & (y == 0))
            fn = np.sum(~pred & (y == 1))
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best_f1:
                best_f1, best_tau = f1, tau
        tau = best_tau
    return test["nammd"].to_numpy() <= tau


def minp_pass(test, alpha):
    # missing min_p is treated as pass: without a test, the gate cannot reject.
    return test["min_p"].fillna(1.0).to_numpy() >= alpha


def metrics(passes, s):
    passes = np.asarray(passes, dtype=bool)
    safe = s <= 0
    return {
        "safe_reuse": float(passes[safe].mean()) if safe.any() else np.nan,
        "false_reuse": float(passes[~safe].mean()) if (~safe).any() else np.nan,
        "retention": float(passes.mean()),
        "n_safe": int(safe.sum()),
        "n_unsafe": int((~safe).sum()),
    }


def add_row(rows, alpha, setting, source, passes, s):
    m = metrics(passes, s)
    rows.append({"alpha": alpha, "setting": setting, "source": source,
                 **m, "n_test": len(s)})


df = pd.read_csv(TABLE, encoding="utf-8-sig")
rows = []
sources = sorted(df["source"].unique())

for alpha in ALPHAS:
    # random split
    vals = {k: [] for k in ["conformal", "always", "never", "distance", "min_p"]}
    for _ in range(50):
        idx = RNG.permutation(len(df))
        n_fit, n_cal = int(0.6 * len(df)), int(0.2 * len(df))
        train = df.iloc[idx[:n_fit]]
        cal = df.iloc[idx[n_fit:n_fit + n_cal]]
        test = df.iloc[idx[n_fit + n_cal:]]
        s = test["S"].to_numpy()
        vals["conformal"].append(metrics(conformal_pass(train, cal, test, alpha), s))
        vals["always"].append(metrics(np.ones(len(test), bool), s))
        vals["never"].append(metrics(np.zeros(len(test), bool), s))
        vals["distance"].append(metrics(distance_pass(train, cal, test), s))
        vals["min_p"].append(metrics(minp_pass(test, alpha), s))
    for gate, arr in vals.items():
        row = {"alpha": alpha, "setting": "random", "source": "all", "gate": gate,
               "n_test": len(test)}
        for k in ("safe_reuse", "false_reuse", "retention"):
            a = np.array([v[k] for v in arr], dtype=float)
            row[k] = float(np.nanmean(a))
        rows.append(row)
        print(f"random a={alpha:.2f} {gate:10s} safe={row['safe_reuse']:.3f} "
              f"fr={row['false_reuse']:.3f} ret={row['retention']:.3f}")

    # random split at the source level: whole sources go to one side only
    grp = df.groupby("source")
    sizes = grp.size().to_dict()
    vals = {k: [] for k in ["conformal", "always", "never", "distance", "min_p"]}
    n_used, n_ts = 0, []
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
        n_used += 1
        n_ts.append(len(test))
        s = test["S"].to_numpy()
        vals["conformal"].append(metrics(conformal_pass(train, cal, test, alpha), s))
        vals["always"].append(metrics(np.ones(len(test), bool), s))
        vals["never"].append(metrics(np.zeros(len(test), bool), s))
        vals["distance"].append(metrics(distance_pass(train, cal, test), s))
        vals["min_p"].append(metrics(minp_pass(test, alpha), s))
    for gate, arr in vals.items():
        row = {"alpha": alpha, "setting": "random_grouped", "source": "all",
               "gate": gate, "n_test": int(np.mean(n_ts))}
        for k in ("safe_reuse", "false_reuse", "retention"):
            a = np.array([v[k] for v in arr], dtype=float)
            row[k] = float(np.nanmean(a))
        rows.append(row)
        print(f"grouped  a={alpha:.2f} {gate:10s} safe={row['safe_reuse']:.3f} "
              f"fr={row['false_reuse']:.3f} ret={row['retention']:.3f} (reps={n_used})")

    # leave-one-source-out
    for src in sources:
        test = df[df["source"] == src]
        pool = df[df["source"] != src]
        if len(test) < 3 or len(pool) < 10:
            continue
        vals = {k: [] for k in ["conformal", "always", "never", "distance", "min_p"]}
        for _ in range(N_REPEATS):
            idx = RNG.permutation(len(pool))
            n_fit = int(0.7 * len(pool))
            train, cal = pool.iloc[idx[:n_fit]], pool.iloc[idx[n_fit:]]
            s = test["S"].to_numpy()
            vals["conformal"].append(metrics(conformal_pass(train, cal, test, alpha), s))
            vals["always"].append(metrics(np.ones(len(test), bool), s))
            vals["never"].append(metrics(np.zeros(len(test), bool), s))
            vals["distance"].append(metrics(distance_pass(train, cal, test), s))
            vals["min_p"].append(metrics(minp_pass(test, alpha), s))
        for gate, arr in vals.items():
            row = {"alpha": alpha, "setting": "loso", "source": src, "gate": gate,
                   "n_test": len(test)}
            for k in ("safe_reuse", "false_reuse", "retention"):
                a = np.array([v[k] for v in arr], dtype=float)
                row[k] = float(np.nanmean(a))
            rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False, encoding="utf-8-sig")
print("saved", OUT, out.shape)
print(out[out.setting == "random"].to_string(index=False))
