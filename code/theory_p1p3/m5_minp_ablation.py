# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""M5: does the min_p censoring cost the gate anything?

e3_real.py carries six features, two of which (min_p, exc_max) both measure
distributional distance.  min_p is censored at 1/300 on 51 of 135 pairs;
exc_max is continuous everywhere.  This ablation repeats the source-level
(grouped) arm with the same splits for three feature sets:

  full     : nammd, min_p, exc_max, log nP, log nQ, min_p_missing
  no_minp  : drop min_p
  no_excmax: drop exc_max

If no_minp matches full, the censoring costs nothing because exc_max carries
the same ordering (Spearman -0.977).

Outputs: theory_p1p3/results/m5_minp_ablation.csv + .txt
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
W1 = P("output_nammd_exp/w1_20261030/w1_pairs.csv")
SLAG = P("output_nammd_exp/slag_domain_20261030/e12_slag_pairs.csv")
ITEMP = P("output_nammd_exp/irontemp_domain_20261030/e5_irontemp_pairs.csv")
X4 = P("output_nammd_exp/x4_domain_error.csv")
ALPHA = 0.10
N_GROUPED = 200

FULL = ["nammd", "min_p", "exc_max", "log_nP", "log_nQ", "min_p_missing"]
SETS = {"full": FULL,
        "no_minp": [f for f in FULL if f != "min_p"],
        "no_excmax": [f for f in FULL if f != "exc_max"]}


def build_table():
    rows = []
    w = pd.read_csv(W1, encoding="utf-8-sig").dropna(subset=["d_tau", "keep_tau"])
    for _, r in w.iterrows():
        rows.append(dict(source="public_" + str(r["dataset"]), nammd=float(r["nammd_agg"]),
                         min_p=float(r["min_p"]) if pd.notna(r["min_p"]) else np.nan,
                         exc_max=float(r["exc_max"]) if pd.notna(r["exc_max"]) else np.nan,
                         n_P=float(r["n_P"]), n_Q=float(r["n_Q"]),
                         S=float(r["d_tau"]) / 0.10 - 1.0, keep=bool(r["keep_tau"])))
    s = pd.read_csv(SLAG, encoding="utf-8-sig").dropna(subset=["nammd_agg", "dMAE", "keep_0.109"])
    for _, r in s.iterrows():
        rows.append(dict(source="slag_" + str(r["exp"]), nammd=float(r["nammd_agg"]),
                         min_p=float(r["min_p"]) if pd.notna(r["min_p"]) else np.nan,
                         exc_max=float(r["exc_max"]) if pd.notna(r["exc_max"]) else np.nan,
                         n_P=float(r["n_P"]), n_Q=float(r["n_Q"]),
                         S=float(r["dMAE"]) / 0.109 - 1.0, keep=bool(int(r["keep_0.109"]))))
    t = pd.read_csv(ITEMP, encoding="utf-8-sig").dropna(subset=["dMAE", "keep5"])
    for _, r in t.iterrows():
        rows.append(dict(source="iron_temp", nammd=float(r["nammd"]),
                         min_p=float(r["min_p"]) if pd.notna(r["min_p"]) else np.nan,
                         exc_max=float(r["exc_max"]) if pd.notna(r["exc_max"]) else np.nan,
                         n_P=float(r["nP"]), n_Q=float(r["nQ"]),
                         S=float(r["dMAE"]) / 5.0 - 1.0, keep=bool(int(r["keep5"]))))
    x = pd.read_csv(X4, encoding="utf-8-sig")
    x = x[x["condition"] != "baseline"]
    for _, r in x.iterrows():
        rows.append(dict(source="iron_vision", nammd=float(r["nammd_mean"]),
                         min_p=np.nan, exc_max=np.nan, n_P=66.0, n_Q=66.0,
                         S=float(r["delta_sample_mae"]) / 0.03 - 1.0,
                         keep=bool(float(r["delta_sample_mae"]) <= 0.03)))
    df = pd.DataFrame(rows)
    df["min_p_missing"] = df["min_p"].isna().astype(float)
    df["log_nP"] = np.log1p(df["n_P"])
    df["log_nQ"] = np.log1p(df["n_Q"])
    df["min_p"] = df["min_p"].fillna(1.0)
    df["exc_max"] = df["exc_max"].fillna(0.0)
    return df


def fit_gate(train, cal, test, feats, alpha=ALPHA):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          GradientBoostingRegressor(loss="quantile", alpha=1 - alpha,
                                                    n_estimators=300, max_depth=2,
                                                    learning_rate=0.03, random_state=0))
    model.fit(train[feats], train["S"])
    resid = cal["S"].to_numpy() - model.predict(cal[feats])
    k = int(np.ceil((len(resid) + 1) * (1 - alpha)))
    k = min(max(k, 1), len(resid))
    q = float(np.sort(resid)[k - 1])
    upper = model.predict(test[feats]) + q
    s = test["S"].to_numpy()
    passes = upper <= 0.0
    return dict(coverage=float(np.mean(s <= upper)),
                false_reuse=float(np.mean((s > 0) & passes)),
                retention=float(np.mean(passes)))


def run(df, feats):
    # e3_real.py consumes the RNG_G stream once per alpha (200 grouped draws at
    # alpha=0.05 before alpha=0.10), so a fair replay of its alpha=0.10 arm
    # starts 200 draws into the stream.
    rng = np.random.RandomState(20261119)
    sizes = df.groupby("source").size().to_dict()
    names_all = list(sizes)
    for _ in range(200):
        rng.permutation(len(names_all))
    vals = []
    for _ in range(N_GROUPED):
        names = [names_all[i] for i in rng.permutation(len(names_all))]
        cal_s, test_s, fit_s = [], [], []
        for nm in names:
            if sum(sizes[x] for x in cal_s) < 0.2 * len(df):
                cal_s.append(nm)
            elif sum(sizes[x] for x in test_s) < 0.2 * len(df):
                test_s.append(nm)
            else:
                fit_s.append(nm)
        train = df[df["source"].isin(fit_s)]
        cal = df[df["source"].isin(cal_s)]
        test = df[df["source"].isin(test_s)]
        if len(cal) < 5 or len(test) < 5 or len(train) < 10:
            continue
        vals.append(fit_gate(train, cal, test, feats))
    return {k: (float(np.mean([v[k] for v in vals])),
                float(np.std([v[k] for v in vals], ddof=1))) for k in vals[0]}, len(vals)


def main():
    df = build_table()
    print(df.groupby("source").size().to_string(), flush=True)
    out = []
    for name, feats in SETS.items():
        r, nrep = run(df, feats)
        out.append(dict(arm=name, n_features=len(feats), reps=nrep,
                        coverage=r["coverage"][0], coverage_sd=r["coverage"][1],
                        retention=r["retention"][0], retention_sd=r["retention"][1],
                        false_reuse=r["false_reuse"][0], false_reuse_sd=r["false_reuse"][1]))
        print(out[-1], flush=True)
    R = pd.DataFrame(out)
    lines = ["== M5: gate ablation at alpha=0.10, source-level splits, 200 reps ==",
             R.round(4).to_string(index=False)]
    txt = "\n".join(lines)
    open(os.path.join(RES, "m5_minp_ablation.txt"), "w", encoding="utf-8").write(txt)
    R.to_csv(os.path.join(RES, "m5_minp_ablation.csv"), index=False)
    print(txt)


if __name__ == "__main__":
    main()
