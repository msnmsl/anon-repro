# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""E3 (slag size sweep): the resolution-domain industrial data point.

Extends the W1 sweep gradient (airfoil/concrete/diabetes) with the real
blast-furnace slag dataset.  Design mirrors run_sweep.py exactly:
  subsample  RandomState(5000 + sub_seed).choice(n, n_want, replace=False)
  protocol   9 models x 5 splits x 5 folds, MAE in units of the subsample
             target sd; tau = mean Kendall tau across fold rankings
  sizes      300/600/900/1500 (+full industrial set as reference), sub_seeds 0-2

Verdict per (n, sub_seed) recomputed from the percell table exactly as
_sweep_paired.py (fold means averaged over splits; band = paired t rule
|t| <= t_.975,4; Delta* = T(4df)*med_sd/sqrt(5)).  Distance: group-aggregated
NAMMD + MMDAgg between the full set and each subsample (z-scored on the full
set, per W1 type-B pairs).  Expected outcome per W1: distance ~ 0 while the
verdict flips with n -> the noise-floor / missing-term mechanism on
industrial data.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

sys.path.insert(0, P("nammd_exp"))
from nammd_core import mmd_nammd_equal, median_sigma
from mmdagg_core import mmdagg_test

sys.path.insert(0, P("external/slag_manuscript"))
import res_common

OUT = P("output_nammd_exp/slag_domain_20261030")
os.makedirs(OUT, exist_ok=True)
SIZES = [300, 600, 900, 1500]
SUB_SEEDS = (0, 1, 2)
T_SUM = stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4)
N_SPLITS, N_FOLDS = 5, 5


def make_models(seed):
    from sklearn.linear_model import Ridge
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR
    from sklearn.neural_network import MLPRegressor
    from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                                  HistGradientBoostingRegressor)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "PLS": make_pipeline(StandardScaler(),
                             PLSRegression(n_components=min(5, 6))),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=7)),
        "SVR": make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.05)),
        "MLP": make_pipeline(StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=(64, 32),
                                          max_iter=800, early_stopping=True,
                                          random_state=seed)),
        "RF": RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=300, random_state=seed, n_jobs=-1),
        "HistGB": HistGradientBoostingRegressor(max_depth=6, random_state=seed),
    }
    try:
        from xgboost import XGBRegressor
        out["XGBoost"] = XGBRegressor(n_estimators=400, max_depth=6,
                                      subsample=0.8, colsample_bytree=0.8,
                                      random_state=seed, n_jobs=-1, verbosity=0)
    except Exception:
        pass
    return out


def run_cell(X, y, n_want, sub_seed):
    rng = np.random.RandomState(5000 + sub_seed)
    if n_want and n_want < len(y):
        idx = rng.choice(len(y), n_want, replace=False)
    else:
        idx = np.arange(len(y))
    Xs, ys = X[idx], y[idx]
    sd = float(np.std(ys, ddof=1))
    rows = []
    for ss in range(N_SPLITS):
        kf = __import__("sklearn.model_selection", fromlist=["KFold"]) \
            .KFold(n_splits=N_FOLDS, shuffle=True, random_state=1000 + ss)
        for fold, (tr, te) in enumerate(kf.split(Xs)):
            for mn, ctor in make_models(1000 + ss).items():
                try:
                    m = ctor
                    m.fit(Xs[tr], ys[tr])
                    mae = float(np.abs(ys[te] - np.asarray(m.predict(Xs[te])).ravel()).mean())
                except Exception:
                    continue
                rows.append(dict(model=mn, split=ss, fold=fold,
                                 mae_sd=mae / sd))
    out = pd.DataFrame(rows)
    out.insert(0, "sub_seed", sub_seed)
    out.insert(0, "n", len(ys))
    out.insert(0, "dataset", "slag")
    return out


def verdict_from_percell(sub):
    piv = (sub.pivot_table(index=["split", "fold"], columns="model",
                           values="mae_sd", aggfunc="mean")
              .groupby(level="fold").mean())
    assert piv.notna().all().all() and len(piv) == N_FOLDS
    m = piv.mean()
    best = m.idxmin()
    base = piv[best]
    tc = stats.t.ppf(0.975, len(piv) - 1)
    band, sds = 1, []
    for c in piv.columns:
        if c == best:
            continue
        diff = piv[c] - base
        sd = diff.std(ddof=1)
        sds.append(sd)
        t = 0.0 if sd == 0 else diff.mean() / (sd / np.sqrt(len(piv)))
        if abs(t) <= tc:
            band += 1
    delta = T_SUM * float(np.median(sds)) / np.sqrt(len(piv))
    ranks = piv.rank(axis=1)
    taus = [stats.kendalltau(ranks.loc[f1], ranks.loc[f2]).statistic
            for i, f1 in enumerate(ranks.index) for f2 in ranks.index[i + 1:]]
    return dict(best=str(best), band=int(band), delta_star=float(delta),
                tau=float(np.mean(taus)))


def agg_distance(X, g, rows_Q, seed):
    gp = g                       # P = full set
    P = np.vstack([X[gp == u].mean(0) for u in np.unique(gp)])
    gq = g[rows_Q]
    Q = np.vstack([X[rows_Q][gq == u].mean(0) for u in np.unique(gq)])
    sigma_agg = median_sigma(P, Q)
    rng = np.random.default_rng(seed)
    m = min(len(P), len(Q))
    Pi = rng.choice(len(P), m, replace=False) if len(P) > m else np.arange(len(P))
    Qi = rng.choice(len(Q), m, replace=False) if len(Q) > m else np.arange(len(Q))
    rr = mmd_nammd_equal(P[Pi], Q[Qi], sigma_agg)
    ra = mmdagg_test(P, Q, B1=299, B2=99, n_grid=10, seed=seed)
    return rr["nammd"], ra["exc_max"], ra["min_p"]


def main():
    df = res_common.load_data()
    df["month"] = df["date"].str[:7]
    feats = res_common.SCHEMES["F3"]
    X = df[feats].to_numpy(float)
    y = df["ln_eta"].to_numpy(float)
    g = df["group"].to_numpy()
    n_full = len(y)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xz = (X - mu) / sd

    cells = []
    print("running protocol cells ...", flush=True)
    for n_want in SIZES + [0]:
        for s in SUB_SEEDS:
            t = run_cell(X, y, n_want, s)
            cells.append(t)
            print(f"  n={n_want or n_full} seed={s}: {len(t)} rows", flush=True)
    pc = pd.concat(cells, ignore_index=True)
    pc.to_csv(os.path.join(OUT, "slag_percell.csv"), index=False)

    VT = {}
    for (n, s), sub in pc.groupby(["n", "sub_seed"]):
        VT[(int(n), int(s))] = verdict_from_percell(sub)
    vP = VT[(n_full, 0)]

    rows = []
    for n_want in SIZES:
        for s in SUB_SEEDS:
            rs = np.random.RandomState(5000 + s)
            idx = rs.choice(n_full, n_want, replace=False)
            vQ = VT[(n_want, s)]
            nam, exc, mp = agg_distance(Xz, g, idx, seed=90000 + s * 100 + n_want)
            rows.append(dict(dataset="slag", pair_type="B", n_P=n_full, n_Q=n_want,
                             sub_seed=s, nammd_agg=nam, exc_max=exc, min_p=mp,
                             best_match=vQ["best"] == vP["best"],
                             band_P=vP["band"], band_Q=vQ["band"],
                             d_tau=abs(vQ["tau"] - vP["tau"]),
                             ds_ratio=vQ["delta_star"] / vP["delta_star"],
                             keep_best=vQ["best"] == vP["best"],
                             keep_band=abs(vQ["band"] - vP["band"]) <= 1,
                             keep_tau=abs(vQ["tau"] - vP["tau"]) <= 0.10))
    dfout = pd.DataFrame(rows)
    dfout["keep_all"] = dfout[["keep_best", "keep_band", "keep_tau"]].all(axis=1)
    dfout.to_csv(os.path.join(OUT, "e3_slag_sweep_pairs.csv"), index=False)

    lines = ["== E3 slag size sweep (resolution domain, industrial) ==",
             f"full-set verdict: best={vP['best']} band={vP['band']} "
             f"tau={vP['tau']:.3f} delta*={vP['delta_star']:.4f}",
             dfout[["n_Q", "sub_seed", "nammd_agg", "exc_max", "min_p", "band_P",
                    "band_Q", "best_match", "d_tau", "keep_all"]]
             .round(4).to_string(index=False),
             "",
             f"keep_best={dfout['keep_best'].mean():.3f}  "
             f"keep_band={dfout['keep_band'].mean():.3f}  "
             f"keep_tau={dfout['keep_tau'].mean():.3f}  "
             f"keep_all={dfout['keep_all'].mean():.3f}",
             f"nammd_agg max={dfout['nammd_agg'].max():.5f}"]
    report = "\n".join(lines)
    open(os.path.join(OUT, "e3_slag_sweep_report.txt"), "w", encoding="utf-8").write(report)
    print(report)


if __name__ == "__main__":
    main()
