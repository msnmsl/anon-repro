# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""W2: single-split pre-screen vs the full-protocol band (slag, 44 candidates).

Gold standard: the published protocol band (31/44), recomputed here from
perfold_A.csv exactly as the shipped implementation does: pool the 10 fold-
level paired differences (2 partition seeds x 5 folds), and keep the candidate
if |mean(d)| <= t_{.975,9} * sd(d) / sqrt(5)  (df = 9, effective k = 5 because
the two seeds share the data).  The recomputed count must equal 31.

Screens (rep 0 only, i.e. ONE split instead of 5x2):
  s1  single-split paired t           -> separable if p < .05
  s2  TOST equivalence vs Delta*_ln   -> in-band if 90% CI of mean(d) inside
  s3  NAMMD(pred_A, pred_B) <= eps    -> in-band if not rejected (eps = Delta*,
      sensitivity at band edge 0.0815)
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, P("nammd_exp"))
from nammd_core import mmd_nammd_equal, median_sigma, dct_reject

MANU = P("external/slag_manuscript")
OUT = P("output_nammd_exp")
import os
os.makedirs(OUT, exist_ok=True)

DELTA_LN = 0.10913867259294728   # Delta* in ln eta (bands_paired.csv)
EDGE_LN = 0.4730 + 0.0815        # informative band edge for sensitivity

oof = pd.read_csv(MANU + r"\_data\resolution_out\oof_A.csv")
pf = pd.read_csv(MANU + r"\_data\resolution_out\perfold_A.csv")
oof["ptkey"] = oof["group"] + "|" + oof["T_C"].astype(str)

cands = sorted(pf.groupby(["scheme", "model"]).size().index.tolist())
BEST = ("F4", "ExtraTrees")
assert BEST in cands and len(cands) == 44, (len(cands), BEST)

def fold_rmse(sch, mod, rep):
    g = pf[(pf.scheme == sch) & (pf.model == mod) & (pf.rep == rep)].sort_values("fold")
    return g["rmse_ln"].to_numpy()

def pred_vec(sch, mod, rep):
    g = oof[(oof.scheme == sch) & (oof.model == mod) & (oof.rep == rep)]
    return g.set_index("ptkey")["y_pred"]

# ---- gold standard: recompute the band, must equal 31 ------------------------
best_r0, best_r1 = fold_rmse(*BEST, 0), fold_rmse(*BEST, 1)
T9 = stats.t.ppf(0.975, 9)
band_gold = {}
for sch, mod in cands:
    d10 = np.concatenate([fold_rmse(sch, mod, 0) - best_r0,
                          fold_rmse(sch, mod, 1) - best_r1])
    band_gold[(sch, mod)] = bool(abs(d10.mean()) <= T9 * d10.std(ddof=1) / np.sqrt(5))
n_band = sum(band_gold.values())
print(f"gold band = {n_band}/44 (must be 31)")
assert n_band == 31

# ---- screens on rep 0 --------------------------------------------------------
rows = []
pred_cache = {}
for sch, mod in cands:
    pv = pred_vec(sch, mod, 0)
    pred_cache[(sch, mod)] = pv
best_pv = pred_cache[BEST]
# per-point truth aligned with the oof keys
true_map = oof.drop_duplicates("ptkey").set_index("ptkey")["y_true"]
true_all = true_map
best_err = true_map - best_pv

sig_pool = None
for sch, mod in cands:
    d = fold_rmse(sch, mod, 0) - best_r0
    tstat, p = stats.ttest_1samp(d, 0.0)
    ci = stats.t.interval(0.90, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    s1_sep = p < 0.05
    s2_inband = (ci[0] > -DELTA_LN) and (ci[1] < DELTA_LN)
    common = pred_cache[(sch, mod)].index.intersection(best_pv.index)
    XA = pred_cache[(sch, mod)].loc[common].to_numpy()
    XB = best_pv.loc[common].to_numpy()
    sg = median_sigma(XA.reshape(-1, 1), XB.reshape(-1, 1))
    r = mmd_nammd_equal(XA.reshape(-1, 1), XB.reshape(-1, 1), sg)
    s3_inband = not dct_reject(r["nammd"], r["se_nammd"], DELTA_LN, 0.05)[0]
    s3b_inband = not dct_reject(r["nammd"], r["se_nammd"], 0.0815, 0.05)[0]
    # s4: error-distribution NAMMD (e_A vs e_B), semantically closer to the
    # comparison the protocol makes
    true_c = best_pv.index.intersection(pred_cache[(sch, mod)].index)
    eA = (true_all.loc[true_c] - pred_cache[(sch, mod)].loc[true_c]).to_numpy()
    eB = (true_all.loc[true_c] - best_pv.loc[true_c]).to_numpy()
    sg4 = median_sigma(eA.reshape(-1, 1), eB.reshape(-1, 1))
    r4 = mmd_nammd_equal(eA.reshape(-1, 1), eB.reshape(-1, 1), sg4)
    s4_inband = not dct_reject(r4["nammd"], r4["se_nammd"], DELTA_LN, 0.05)[0]
    s4b_inband = not dct_reject(r4["nammd"], r4["se_nammd"], 0.0815, 0.05)[0]
    rows.append(dict(scheme=sch, model=mod,
                     mean_rmse=float(np.mean(np.concatenate([fold_rmse(sch, mod, 0), fold_rmse(sch, mod, 1)]))),
                     gold_in_band=band_gold[(sch, mod)],
                     s1_t_sep=s1_sep, s2_tost_inband=s2_inband,
                     s3_nammd_inband=s3_inband, s3_edge_inband=s3b_inband,
                     nammd=r["nammd"], nammd_se=r["se_nammd"],
                     nammd_err=r4["nammd"], nammd_err_se=r4["se_nammd"],
                     s4_err_inband=s4_inband, s4_edge_inband=s4b_inband,
                     d_mean=float(d.mean()), d_sd=float(d.std(ddof=1)),
                     single_t_p=float(p)))
res = pd.DataFrame(rows)
res["gold_in_band"] = res["gold_in_band"].astype(bool)
res.to_csv(OUT + r"\w2_screen_detail.csv", index=False)

def confuse(col, inband):
    tp = int(((res[col] == inband) & (res.gold_in_band)).sum())
    fp = int(((res[col] == inband) & (~res.gold_in_band)).sum())
    fn = int(((res[col] != inband) & (res.gold_in_band)).sum())
    tn = int(((res[col] != inband) & (~res.gold_in_band)).sum())
    return tp, fp, fn, tn

lines = []
for col, inb, name in [("s1_t_sep", False, "s1 single-t (in-band = not sep)"),
                       ("s2_tost_inband", True, "s2 TOST (eps=Delta*)"),
                       ("s3_nammd_inband", True, "s3 NAMMD pred-dist (eps=Delta*)"),
                       ("s4_err_inband", True, "s4 NAMMD err-dist (eps=Delta*)"),
                       ("s4_edge_inband", True, "s4 NAMMD err-dist (eps=edge 0.0815)")]:
    tp, fp, fn, tn = confuse(col, inb)
    acc = (tp + tn) / 44
    lines.append(f"{name}: TP={tp} FP={fp} FN={fn} TN={tn}  acc={acc:.3f}")
report = "\n".join(lines)

# ---- far-point anatomy -------------------------------------------------------
fp_row = res[(res.gold_in_band)].sort_values("mean_rmse").iloc[-1]
lines.append("")
lines.append(f"far point inside band: {fp_row.scheme}/{fp_row.model} "
             f"mean_rmse={fp_row.mean_rmse:.4f} d_mean={fp_row.d_mean:.4f} "
             f"d_sd={fp_row.d_sd:.4f} t_p={fp_row.single_t_p:.4f} "
             f"nammd={fp_row.nammd:.4f}+-{fp_row.nammd_se:.4f}")
report += "\n" + lines[-1]
open(OUT + r"\w2_screen_report.txt", "w", encoding="utf-8").write(report)
print(report)
