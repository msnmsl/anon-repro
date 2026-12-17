# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""W2 v2 (handover B1): MMDAgg multi-bandwidth screening vs the protocol band.

Pilot finding (w2_screen.py): single median-bandwidth NAMMD had NO capacity to
discriminate the 44 slag candidates (all judged in-band, AUC ~0.5) because the
normalized NAMMD statistic eats the mean shift of two highly-overlapping 1-D
distributions.  This v2 asks whether (i) the unnormalized MMD^2 at MULTIPLE
bandwidths (MMDAgg machinery, permutation-calibrated) recovers discrimination,
and (ii) how bandwidth-sensitive the single-bandwidth answer is.

Per candidate c vs best (error distributions e_A = y - yhat_c, e_B = y - yhat_best
on the rep-0 point-key intersection; prediction distributions likewise):
  - mmd_obs[j]  unbiased MMD^2 at each of the 10 Section-5.2 bandwidths
  - exc_max     max_j (mmd_j - perm_mean_j)/perm_sd_j  (MMDAgg evidence score)
  - min_p       min_j permutation p-value (H0: same distribution)
  - reject      MMDAgg decision at alpha=.05
Scores are evaluated against the gold band (31/44) by AUC (higher score =
more separable = out-of-band) and by a swept-threshold ROC.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, P("nammd_exp"))
from nammd_core import mmd_nammd_equal, median_sigma
from mmdagg_core import mmdagg_test, adaptive_bandwidths, pooled_d2

MANU = P("external/slag_manuscript")
OUT = P("output_nammd_exp/w2_mmdagg_20261030")
os.makedirs(OUT, exist_ok=True)
DELTA_LN = 0.10913867259294728

oof = pd.read_csv(MANU + r"\_data\resolution_out\oof_A.csv")
pf = pd.read_csv(MANU + r"\_data\resolution_out\perfold_A.csv")
oof["ptkey"] = oof["group"] + "|" + oof["T_C"].astype(str)
cands = sorted(pf.groupby(["scheme", "model"]).size().index.tolist())
BEST = ("F4", "ExtraTrees")


def fold_rmse(sch, mod, rep):
    g = pf[(pf.scheme == sch) & (pf.model == mod) & (pf.rep == rep)].sort_values("fold")
    return g["rmse_ln"].to_numpy()


def pred_vec(sch, mod, rep):
    return oof[(oof.scheme == sch) & (oof.model == mod) & (oof.rep == rep)] \
        .set_index("ptkey")["y_pred"]


# ---- gold band (must be 31) --------------------------------------------------
best_r0, best_r1 = fold_rmse(*BEST, 0), fold_rmse(*BEST, 1)
T9 = stats.t.ppf(0.975, 9)
band_gold = {}
for sch, mod in cands:
    d10 = np.concatenate([fold_rmse(sch, mod, 0) - best_r0,
                          fold_rmse(sch, mod, 1) - best_r1])
    band_gold[(sch, mod)] = bool(abs(d10.mean()) <= T9 * d10.std(ddof=1) / np.sqrt(5))
assert sum(band_gold.values()) == 31

true_map = oof.drop_duplicates("ptkey").set_index("ptkey")["y_true"]
cache = {(s, m): pred_vec(s, m, 0) for s, m in cands}
best_pv = cache[BEST]


def auc(score, out_of_band):
    """Mann-Whitney AUC for detecting out-of-band candidates (higher score)."""
    x = np.asarray(score, float)[out_of_band]
    y = np.asarray(score, float)[~np.asarray(out_of_band)]
    gt = (x[:, None] > y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()
    return gt / (len(x) * len(y))


rows = []
for sch, mod in cands:
    pv = cache[(sch, mod)]
    common = pv.index.intersection(best_pv.index)
    XA = pv.loc[common].to_numpy().reshape(-1, 1)
    XB = best_pv.loc[common].to_numpy().reshape(-1, 1)
    eA = (true_map.loc[common] - pv.loc[common]).to_numpy().reshape(-1, 1)
    eB = (true_map.loc[common] - best_pv.loc[common]).to_numpy().reshape(-1, 1)
    row = dict(scheme=sch, model=mod, gold_in_band=band_gold[(sch, mod)],
               n_pts=len(common))
    for tag, A, B in [("err", eA, eB), ("pred", XA, XB)]:
        rng = np.random.default_rng(20261030)
        bws, _, _ = adaptive_bandwidths(A, B, n_grid=10, rng=rng)
        sg = median_sigma(A, B)
        r_asym = mmd_nammd_equal(A, B, sg)                 # legacy single-bw NAMMD
        r_agg = mmdagg_test(A, B, B1=299, B2=99, n_grid=10, seed=20261030)
        row[f"{tag}_nammd"] = r_asym["nammd"]              # pilot's s3/s4 statistic
        row[f"{tag}_mmd_med"] = r_agg["mmd_obs"][np.argmin(np.abs(bws - sg))]  # nearest-bw MMD^2
        row[f"{tag}_exc_max"] = r_agg["exc_max"]
        row[f"{tag}_min_p"] = r_agg["min_p"]
        row[f"{tag}_reject"] = r_agg["reject"]
        for j, s in enumerate(bws):
            row[f"{tag}_mmd_bw{j}"] = r_agg["mmd_obs"][j]
    d = fold_rmse(sch, mod, 0) - best_r0
    row["d_mean"], row["d_sd"] = float(d.mean()), float(d.std(ddof=1))
    rows.append(row)
    print(f"{sch}/{mod}: gold={band_gold[(sch,mod)]} "
          f"err_exc={row['err_exc_max']:.2f} err_minp={row['err_min_p']:.3f}",
          flush=True)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "w2_mmdagg_detail.csv"), index=False)

gold = res["gold_in_band"].to_numpy()
lines = []
acc_rej = float((res["err_reject"].to_numpy() != gold).mean())
lines.append(f"[decision] MMDAgg H0:same-dist reject at .05 -> acc vs band: {acc_rej:.3f}")
for tag in ("err", "pred", ):
    a_exc = auc(res[f"{tag}_exc_max"], ~gold)
    a_p = 1 - auc(res[f"{tag}_min_p"], ~gold)     # lower p = more separable
    a_nammd = auc(res[f"{tag}_nammd"], ~gold)
    lines.append(f"[AUC out-of-band] {tag}: exc_max={a_exc:.3f}  min_p={a_p:.3f}  "
                 f"NAMMD(median bw)={a_nammd:.3f}")
    bw_cols = [c for c in res.columns if c.startswith(f"{tag}_mmd_bw")]
    prof = [auc(res[c], ~gold) for c in bw_cols]
    lines.append(f"[AUC per bandwidth] {tag}: " +
                 " ".join(f"{v:.2f}" for v in prof))
lines.append("")
lines.append("Bandwidth sensitivity: single-bandwidth AUC profile above shows "
             "which scales carry the separability signal; the aggregated "
             "exc_max/max combines them without choosing a bandwidth.")
report = "\n".join(lines)
open(os.path.join(OUT, "w2_mmdagg_report.txt"), "w", encoding="utf-8").write(report)
print(report)
