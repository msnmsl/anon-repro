# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""C2ST pilot on domains with raw features: iron-vision feature bank and iron-temp east/west."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

# iron vision feature bank
z = np.load(P("output_nammd_exp/x1_feature_bank.npz"), allow_pickle=True)
base = z["baseline"]
keys = [k for k in z.files if k not in ("baseline", "sample")]
e2 = pd.read_csv(P("theory_p1p3/results/e2_real.csv"), encoding="utf-8-sig")
e2 = e2.set_index("condition")
rows = []
for k in keys:
    X = np.vstack([base, z[k]])
    y = np.r_[np.zeros(len(base)), np.ones(len(z[k]))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, prob)
    dmae = float(e2.loc[k, "delta_sample_mae"]) if k in e2.index else np.nan
    rows.append({"condition": k, "c2st_auc": auc, "delta_mae": dmae})
    print(f"{k:22s} AUC={auc:.3f} dMAE={dmae:+.4f}")

# iron temp east vs west
e = np.load(P("output_nammd_exp/irontemp_domain_20261030/features_east.npz"), allow_pickle=True)["feat"]
w = np.load(P("output_nammd_exp/irontemp_domain_20261030/features_west.npz"), allow_pickle=True)["feat"]
X = np.vstack([e, w]); y = np.r_[np.zeros(len(e)), np.ones(len(w))]
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
auc = roc_auc_score(y, prob)
print(f"iron_temp east vs west AUC={auc:.3f} (n={len(e)} vs {len(w)})")

pd.DataFrame(rows).to_csv(P("theory_p1p3/results/e3_c2st_pilot.csv"), index=False, encoding="utf-8-sig")
