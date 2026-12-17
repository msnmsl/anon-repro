# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""E1+E2 (slag deployment domains): time-drift and furnace-transfer pairs.

Third/fourth deployment domains for the W1 verdict-transfer analysis, on real
blast-furnace slag data (res_common.load_data, proprietary plant dataset with grouped furnace-time structure; 5 anonymized furnaces F1-F5).

Pair types:
  E1 time    P = reference months, Q = one later month (rolling origin)
  E2 furnace P = all-but-one furnace (or 3), Q = held-out furnace(s)

Deployment verdict: ExtraTrees on F3 features trained on P (z-scored by P
stats), point-level MAE in ln eta on Q rows; keep = MAE_Q <= delta_tol
(delta in {0.05, 0.109, 0.20}; 0.109 = the protocol Delta*_ln).  MAE_P via
5-fold CV on P is recorded for relative analyses.  3 model seeds per pair.

Distances (label-free, group-aggregated per W3 calibration):
  nammd_agg  asymptotic NAMMD at sigma_agg (equalized sizes)
  exc_max / min_p  MMDAgg (B1=299, B2=99, 10 adaptive bandwidths)
"""
import os
import sys
import zlib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold

sys.path.insert(0, P("nammd_exp"))
from nammd_core import mmd_nammd_equal, median_sigma
from mmdagg_core import mmdagg_test

sys.path.insert(0, P("external/slag_manuscript"))
import res_common

OUT = P("output_nammd_exp/slag_domain_20261030")
os.makedirs(OUT, exist_ok=True)
DELTAS = (0.05, 0.109, 0.20)
MODEL_SEEDS = (101, 202, 303)
REF_MONTHS = ["2025-12", "2026-01", "2026-02", "2026-03"]      # E1 reference
LATE_MONTHS = ["2026-05", "2026-06", "2026-07", "2026-08", "2026-09"]
FURNACES = ["F1", "F2", "F3", "F4", "F5"]


def load():
    df = res_common.load_data()
    df["month"] = df["date"].str[:7]
    feats = res_common.SCHEMES["F3"]
    return df, feats


def agg_by_group(X, g):
    ug = np.unique(g)
    return np.vstack([X[g == u].mean(0) for u in ug]), ug


def distance(X, g, rows_P, rows_Q, seed):
    """Group-aggregated NAMMD + MMDAgg between the row sets rows_P and rows_Q."""
    gp, gq = g[rows_P], g[rows_Q]
    Pa, _ = agg_by_group(X[rows_P], gp)
    Qa, _ = agg_by_group(X[rows_Q], gq)
    sigma_agg = median_sigma(Pa, Qa)
    rng = np.random.default_rng(seed)
    m = min(len(Pa), len(Qa))
    Pi = rng.choice(len(Pa), m, replace=False) if len(Pa) > m else np.arange(len(Pa))
    Qi = rng.choice(len(Qa), m, replace=False) if len(Qa) > m else np.arange(len(Qa))
    rr = mmd_nammd_equal(Pa[Pi], Qa[Qi], sigma_agg)
    ra = mmdagg_test(Pa, Qa, B1=299, B2=99, n_grid=10, seed=seed)
    return dict(nammd_agg=rr["nammd"], exc_max=ra["exc_max"], min_p=ra["min_p"],
                n_P_agg=len(Pa), n_Q_agg=len(Qa))


def deploy_verdict(df, feats, rows_P, rows_Q, seed):
    """Train ET on P, evaluate MAE on Q; CV MAE on P for reference."""
    Xp = df[feats].to_numpy(float)[rows_P]
    yp = df["ln_eta"].to_numpy(float)[rows_P]
    Xq = df[feats].to_numpy(float)[rows_Q]
    yq = df["ln_eta"].to_numpy(float)[rows_Q]
    mu, sd = Xp.mean(0), Xp.std(0) + 1e-8
    Xp_z, Xq_z = (Xp - mu) / sd, (Xq - mu) / sd
    m = ExtraTreesRegressor(n_estimators=400, random_state=seed, n_jobs=-1)
    m.fit(Xp_z, yp)
    mae_q = float(np.abs(yq - m.predict(Xq_z)).mean())
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    cv = []
    for tr, te in kf.split(Xp_z):
        mm = ExtraTreesRegressor(n_estimators=400, random_state=seed, n_jobs=-1)
        mm.fit(Xp_z[tr], yp[tr])
        cv.append(np.abs(yp[te] - mm.predict(Xp_z[te])).mean())
    return mae_q, float(np.mean(cv))


def build_pairs(df):
    pairs = []
    # ---- E1: time drift (rolling origin) ------------------------------------
    refP = df["month"].isin(REF_MONTHS)
    for i, qm in enumerate(LATE_MONTHS):
        pairs.append(dict(exp="E1_time", pair=f"P_ref→{qm}",
                          rows_P=np.where(refP.to_numpy())[0],
                          rows_Q=np.where((df["month"] == qm).to_numpy())[0],
                          desc=f"ref {len(REF_MONTHS)}mo -> {qm}"))
    ref5 = df["month"].isin(REF_MONTHS + ["2026-05"])
    for qm in LATE_MONTHS[1:]:
        pairs.append(dict(exp="E1_time5", pair=f"P_ref5→{qm}",
                          rows_P=np.where(ref5.to_numpy())[0],
                          rows_Q=np.where((df["month"] == qm).to_numpy())[0],
                          desc="ref 5mo -> later month"))
    # ---- E2: furnace transfer ----------------------------------------------
    for f in FURNACES:                                   # LOFO
        pairs.append(dict(exp="E2_LOFO", pair=f"P_4furn→{f}",
                          rows_P=np.where((df["furnace"] != f).to_numpy())[0],
                          rows_Q=np.where((df["furnace"] == f).to_numpy())[0],
                          desc="leave-one-furnace-out"))
    import itertools
    for hold in itertools.combinations(FURNACES, 2):     # 3 vs 2 furnaces
        pairs.append(dict(exp="E2_3v2", pair=f"P_3furn→{'+'.join(hold)}",
                          rows_P=np.where(df["furnace"].isin(set(FURNACES) - set(hold)).to_numpy())[0],
                          rows_Q=np.where(df["furnace"].isin(hold).to_numpy())[0],
                          desc="3-furnace -> 2-furnace"))
    return pairs


def main():
    df, feats = load()
    rows = []
    for p in build_pairs(df):
        rP, rQ = p["rows_P"], p["rows_Q"]
        for si, seed in enumerate(MODEL_SEEDS):
            mae_q, mae_p = deploy_verdict(df, feats, rP, rQ, seed)
            row = dict(exp=p["exp"], pair=p["pair"], desc=p["desc"],
                       n_P=len(rP), n_Q=len(rQ), model_seed=seed,
                       mae_Q=round(mae_q, 4), mae_P_cv=round(mae_p, 4),
                       dMAE=round(mae_q - mae_p, 4))
            for d in DELTAS:                       # relative inflation verdict
                row[f"keep_{d:.3f}"] = int((mae_q - mae_p) <= d)
            row["keep_abs20"] = int(mae_q <= 0.20)   # absolute (unreachable, kept for record)
            if si == 0:                      # distance is model-independent
                X = df[feats].to_numpy(float)
                mu, sd = X[rP].mean(0), X[rP].std(0) + 1e-8
                Xz = (X - mu) / sd
                dseed = 70000 + zlib.crc32(p["pair"].encode()) % 99991
                row.update(distance(Xz, df["group"].to_numpy(), rP, rQ, seed=dseed))
            rows.append(row)
        print(f"[{p['exp']}] {p['pair']} n_P={len(rP)} n_Q={len(rQ)} "
              f"MAE_Q={mae_q:.3f} CV_P={mae_p:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "e12_slag_pairs.csv"), index=False)

    # per-pair summary (averaged over model seeds)
    g = res.groupby(["exp", "pair", "desc", "n_P", "n_Q"], as_index=False).agg(
        mae_Q_mean=("mae_Q", "mean"), mae_Q_sd=("mae_Q", "std"),
        nammd_agg=("nammd_agg", "first"), exc_max=("exc_max", "first"),
        min_p=("min_p", "first"),
        **{f"keep_{d:.3f}": (f"keep_{d:.3f}", "mean") for d in DELTAS})
    g.to_csv(os.path.join(OUT, "e12_slag_pairs_summary.csv"), index=False)

    lines = ["== E1/E2 slag deployment domains ==",
             "verdict: keep = MAE_Q - CV(P) <= delta  (error-inflation tolerance, iron-style)",
             f"delta candidates: {DELTAS} (ln eta; 0.109 = protocol Delta*)",
             f"pairs: {len(g)}  (model seeds per pair: {len(MODEL_SEEDS)})"]
    for exp, sub in g.groupby("exp"):
        for d in DELTAS:
            kr = sub[f"keep_{d:.3f}"].mean()
            lines.append(f"  {exp:9s} delta={d:.3f}: keep-rate={kr:.3f}")
        r = np.corrcoef(sub["nammd_agg"], sub["mae_Q_mean"])[0, 1]
        r2 = np.corrcoef(sub["nammd_agg"], sub["mae_Q_mean"] - sub["mae_Q_mean"].mean())[0, 1]
        lines.append(f"  {exp:9s} corr(nammd_agg, MAE_Q)={r:+.3f}")
    lines.append("")
    lines.append(g.sort_values(["exp", "nammd_agg"])[
        ["exp", "pair", "n_P", "n_Q", "mae_Q_mean", "mae_Q_sd", "nammd_agg",
         "exc_max", "min_p", "keep_0.050", "keep_0.109", "keep_0.200"]
        ].round(4).to_string(index=False))
    report = "\n".join(lines)
    open(os.path.join(OUT, "e12_slag_report.txt"), "w", encoding="utf-8").write(report)
    print(report)


if __name__ == "__main__":
    main()
