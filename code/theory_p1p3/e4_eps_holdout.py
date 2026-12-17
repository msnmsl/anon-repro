# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""E4: held-out calibration of the iron-vision distance threshold epsilon*.

The rule epsilon* = smallest NAMMD among conditions whose deployment verdict
violates the 0.03 tolerance uses labels, so its in-sample value is an oracle.
This script reports the in-sample value next to a five-fold cross-fitted one:
epsilon* is estimated on four folds and evaluated on the held-out fold,
repeated 200 times with fixed seeds.

Run: python theory_p1p3/e4_eps_holdout.py
Output: theory_p1p3/results/e4_eps_holdout.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

X4 = P("output_nammd_exp/x4_domain_error.csv")
TOL = 0.03          # weight-percent deployment tolerance
N_REPEATS = 200
RNG = np.random.RandomState(20261110)


def main():
    x = pd.read_csv(X4, encoding="utf-8-sig")
    x = x[x["condition"] != "baseline"].reset_index(drop=True)
    d = x["nammd_mean"].to_numpy()
    keep = (x["delta_sample_mae"].to_numpy() <= TOL)
    viol = ~keep

    eps_in = float(d[viol].min())
    sel = d <= eps_in
    row = {
        "n_conditions": int(len(d)),
        "n_keep": int(keep.sum()),
        "n_violate": int(viol.sum()),
        "eps_in_sample": eps_in,
        "n_at_or_below": int(sel.sum()),
        "kept_at_or_below": int(keep[sel].sum()),
        "retention_in_sample": float(keep[sel].mean()),
    }

    # five-fold cross-fitting: estimate on four folds, evaluate on one
    tp = fp = fn = tn = 0
    eps_list = []
    for _ in range(N_REPEATS):
        idx = RNG.permutation(len(d))
        for fold in np.array_split(idx, 5):
            mask = np.ones(len(d), dtype=bool)
            mask[fold] = False
            eps = float(d[mask][viol[mask]].min())
            eps_list.append(eps)
            passed = d[fold] <= eps
            kept = keep[fold]
            tp += int(np.sum(passed & kept))
            fp += int(np.sum(passed & ~kept))
            fn += int(np.sum(~passed & kept))
            tn += int(np.sum(~passed & ~kept))

    row.update({
        "cf_eps_mean": float(np.mean(eps_list)),
        "cf_eps_p05": float(np.percentile(eps_list, 5)),
        "cf_eps_p95": float(np.percentile(eps_list, 95)),
        "cf_retention": float(tp / (tp + fn)),
        "cf_false_pass": float(fp / (fp + tn)),
    })
    out = pd.DataFrame([row])
    out.to_csv(os.path.join(RES, "e4_eps_holdout.csv"), index=False)
    for k, v in row.items():
        print(f"{k:20s} {v}")
    print("saved:", os.path.join(RES, "e4_eps_holdout.csv"))


if __name__ == "__main__":
    main()
