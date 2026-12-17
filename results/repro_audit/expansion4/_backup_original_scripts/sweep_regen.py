# -*- coding: utf-8 -*-
"""Regenerate the sample-size sweep per-cell table from the PUBLIC raw CSVs.

Downstream consumers (w1_pairs.csv, the 0.455 / 0.303 floors) read
`_data/crossdomain_out/sweep_percell.csv`, whose generator script is not part
of any shipped package. This module reconstructs it from the seven public
UCI/OpenML CSVs so that the chain raw CSV -> per-cell MAE -> verdict -> floor
is closed without any private artifact.

Protocol recovered by matching one reference row exactly
(concrete, n=80, sub_seed=0, split=0, fold=0, Ridge => 0.695428673283316):

  subsample   np.random.RandomState(5000 + sub_seed).choice(n_full, n, replace=False)
  folds       sklearn KFold(n_splits=5, shuffle=True, random_state=1000 + split)
  models      the nine-candidate field of run_grouped_public.py::make_models
  score       mae_sd = MAE(y_test, y_pred) / y_sub.std(ddof=1)

Sizes are the 14 cells of the paper's Table 4 (3 datasets x sizes, full cell
included). No private data is touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    import xgboost as xgb
except ImportError:                                    # pragma: no cover
    xgb = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _repro_paths as R                                      # noqa: E402

DATA = os.environ.get("PUBLIC_DATA_DIR", R.public_csv_dir())
OUT = R.OUT

N_SPLIT = 5
N_SEED = 3
SIZES = {"concrete": [80, 150, 300, 600, 1030],
         "airfoil": [80, 150, 300, 600, 1503],
         "diabetes": [80, 150, 300, 442]}


def make_models(seed: int) -> dict:
    ms = {
        "Ridge": Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "PLS": Pipeline([("s", StandardScaler()),
                         ("m", PLSRegression(n_components=4))]),
        "KNN": Pipeline([("s", StandardScaler()),
                         ("m", KNeighborsRegressor(n_neighbors=8,
                                                   weights="distance"))]),
        "SVR": Pipeline([("s", StandardScaler()), ("m", SVR(C=3.0, epsilon=0.1))]),
        "MLP": Pipeline([("s", StandardScaler()),
                         ("m", MLPRegressor(hidden_layer_sizes=(64, 32),
                                            max_iter=600, early_stopping=True,
                                            random_state=seed))]),
        "RF": RandomForestRegressor(n_estimators=200, max_features=0.5,
                                    random_state=seed, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=200, max_features=0.5,
                                          random_state=seed, n_jobs=-1),
        "HistGB": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                                max_depth=6, random_state=seed),
    }
    if xgb is not None:
        ms["XGBoost"] = xgb.XGBRegressor(n_estimators=300, learning_rate=0.08,
                                         max_depth=6, subsample=0.8,
                                         colsample_bytree=0.8, random_state=seed,
                                         n_jobs=-1, verbosity=0)
    return ms


def load(name: str):
    df = pd.read_csv(os.path.join(DATA, name + ".csv"))
    y = df["target"].to_numpy(float)
    X = df.drop(columns=["target"]).to_numpy(float)
    return X, y


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sweep():
    rows, meta = [], {}
    for ds, sizes in SIZES.items():
        X_all, y_all = load(ds)
        n_full = len(X_all)
        meta[ds] = {"n_full": n_full, "sha256": sha256(os.path.join(DATA, ds + ".csv")),
                    "sizes": [s for s in sizes]}
        for nw in sizes:
            if nw == n_full:
                # the archived table repeats the full cell under all three
                # sub_seeds (no draw to vary), so do the same for a 1:1 merge
                draws = [np.arange(n_full)] * N_SEED
                seeds = list(range(N_SEED))
            else:
                draws, seeds = [], []
                for s in range(N_SEED):
                    rs = np.random.RandomState(5000 + s)
                    draws.append(rs.choice(n_full, nw, replace=False))
                    seeds.append(s)
            for idx, s in zip(draws, seeds):
                X, y = X_all[idx], y_all[idx]
                sd = y.std(ddof=1)
                for split in range(N_SPLIT):
                    kf = KFold(n_splits=N_SPLIT, shuffle=True,
                               random_state=1000 + split)
                    for fold, (tr, te) in enumerate(kf.split(X)):
                        ms = make_models(1000 + split)
                        for mn, m in ms.items():
                            m.fit(X[tr], y[tr])
                            p = np.asarray(m.predict(X[te])).ravel()
                            rows.append({"dataset": ds, "n": nw, "sub_seed": s,
                                         "model": mn, "split": split, "fold": fold,
                                         "mae_sd": mean_absolute_error(y[te], p) / sd})
        print(f"[{ds}] cells done, rows={len(rows)}", flush=True)
    return pd.DataFrame(rows), meta


def main():
    out = OUT
    os.makedirs(out, exist_ok=True)
    df, meta = sweep()
    df.to_csv(os.path.join(out, "sweep_percell_regen.csv"), index=False)
    json.dump(meta, open(os.path.join(out, "sweep_regen_meta.json"), "w",
                         encoding="utf-8"), indent=2)
    print("wrote", os.path.join(out, "sweep_percell_regen.csv"), df.shape)


if __name__ == "__main__":
    main()
