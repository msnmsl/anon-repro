# -*- coding: utf-8 -*-
"""Fast protocol check: one full cell (concrete n=80) against the shipped table."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _repro_paths as R
from sweep_regen import make_models, load, DATA
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

REF = os.path.join(R.ROOT, "results", "nammd_exp", "w1_20261030",
                   "sweep_percell.csv")
X_all, y_all = load("concrete")
n_full = len(X_all)
rs = np.random.RandomState(5000)
idx = rs.choice(n_full, 80, replace=False)
X, y = X_all[idx], y_all[idx]
sd = y.std(ddof=1)
ref = pd.read_csv(REF)
sub = ref[(ref.dataset == "concrete") & (ref.n == 80) & (ref.sub_seed == 0)]
rows = []
for split in range(5):
    kf = KFold(n_splits=5, shuffle=True, random_state=1000 + split)
    for fold, (tr, te) in enumerate(kf.split(X)):
        for mn, m in make_models(1000 + split).items():
            m.fit(X[tr], y[tr])
            p = np.asarray(m.predict(X[te])).ravel()
            rows.append(dict(model=mn, split=split, fold=fold,
                             mae_sd=mean_absolute_error(y[te], p) / sd))
mine = pd.DataFrame(rows)
mg = mine.merge(sub[["model", "split", "fold", "mae_sd"]], on=["model", "split", "fold"],
                suffixes=("_new", "_ref"))
mg["d"] = (mg.mae_sd_new - mg.mae_sd_ref).abs()
print(mg.groupby("model")["d"].agg(["max", "mean"]).to_string())
print("rows", len(mg), "max abs diff", mg.d.max())
print("exact (<1e-12):", int((mg.d < 1e-12).sum()), "/", len(mg))
