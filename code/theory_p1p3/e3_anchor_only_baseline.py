# -*- coding: utf-8 -*-
"""Paired anchor-only baseline vs. anchor_q (the reviewer's decisive control).

Question: the anchor lemma (main.tex app:anchor) gives coverage r/(k+1) for
q_k = R_(r) with R_i = S_i - hhat(z_i). But the k anchor S_i are themselves
exchangeable with S_Q. Hence the trivial rule "reuse iff the k-th-largest-order
statistic of anchor S is <= 0" (no hhat at all) should enjoy the SAME coverage
ceiling. Does the learned score hhat buy anything?

DESIGN -- fair pairing, exact RNG replay
----------------------------------------
e3_recal.py uses ONE global np.random.RandomState(20261109). Its consumption
order, per (alpha, held-out source), is:

    no_recal : N_REPEATS x RNG.permutation(len(pool))
    for k in KS:
        anchor_q  : N_REPEATS x RNG.permutation(len(test_all))
        anchor_bq : N_REPEATS x RNG.permutation(len(test_all))

To reproduce anchor_q EXACTLY we replay that stream verbatim: we consume the
no_recal draws and the anchor_bq draws even though we do not report them.
For each anchor_q draw we keep the *same* permutation idx and evaluate three
methods on the identical (anchor subset, test subset):

    anchor_q    : q = quantile(S_anc - hhat(z_anc), alpha); upper_i = hhat(z_i)+q
    anchor_only : q = quantile(S_anc, alpha);             upper_i = q  (scalar, no hhat)
    anchor_mean : upper = mean(S_anc) + z_{1-alpha}*sd(S_anc) (scalar, parametric)

Because model.predict() is deterministic (random_state=0, no global RNG),
replaying permutations is sufficient to align the stream bit-for-bit.

Run:  <py310> theory_p1p3/e3_anchor_only_baseline.py
Outputs in theory_p1p3/results/:
    e3_anchor_only_baseline.csv        per (alpha, source, k, setting) mean/sd
    e3_anchor_only_summary.csv         n_source-weighted summary
    e3_anchor_only_paired.csv          per (alpha, source, k) paired differences
    e3_anchor_only_paired_repeats.csv  per-repeat paired values (full traceability)
    e3_anchor_only_k19_supplementary.csv  optional k=19 pass (separate RNG stream)
"""
import os
import math
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TABLE = os.path.join(RES, "e3_real_table.csv")
RECAL_CSV = os.path.join(RES, "e3_recal_summary.csv")

FEATS = ["nammd", "min_p", "exc_max", "log_nP", "log_nQ", "min_p_missing"]
ALPHAS = [0.05, 0.10, 0.20]
KS = [3, 5, 10]
N_REPEATS = 100
SEED = 20261109
SETTINGS = ("anchor_q", "anchor_only", "anchor_mean")

# Sanity-check targets read from the current e3_recal_summary.csv (alpha=.10, k=10).
# The values are read rather than hard-coded: any change in the upstream gate table
# (a tolerance change, a new label) moves both scripts together, and a stale constant
# would report a spurious failure.
def _sanity_targets():
    s = pd.read_csv(RECAL_CSV, encoding="utf-8-sig")
    r = s[(s.alpha == 0.10) & (s.setting == "anchor_q") & (s.k == 10)].iloc[0]
    return {"coverage": float(r["coverage"]),
            "false_reuse": float(r["false_reuse"]),
            "retention": float(r["retention"])}


SANITY = _sanity_targets()


def fit_model(train, alpha):
    """Identical to e3_recal.py -- deterministic, does not touch global RNG."""
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        GradientBoostingRegressor(loss="quantile", alpha=1 - alpha,
                                  n_estimators=300, max_depth=2,
                                  learning_rate=0.03, random_state=0))
    model.fit(train[FEATS], train["S"])
    return model


def quantile_q(resid, alpha):
    """Identical to e3_recal.py: rank r = min(max(ceil((n+1)(1-a)),1), n)."""
    r = int(np.ceil((len(resid) + 1) * (1 - alpha)))
    r = min(max(r, 1), len(resid))
    return float(np.sort(resid)[r - 1])


def lemma_ceiling(n_anchor, alpha):
    r = min(max(int(math.ceil((n_anchor + 1) * (1 - alpha))), 1), n_anchor)
    return r / (n_anchor + 1)


def score_array(s, upper_arr):
    """Score with a per-test-point upper bound (anchor_q)."""
    return {"coverage": float(np.mean(s <= upper_arr)),
            "false_reuse": float(np.mean((s > 0) & (upper_arr <= 0))),
            "retention": float(np.mean(upper_arr <= 0)),
            "safe_frac": float(np.mean(s <= 0)),
            "n_test": int(len(s))}


def score_scalar(s, upper):
    """Score with a constant upper bound (anchor_only / anchor_mean)."""
    return score_array(s, np.full(len(s), upper))


def aggregate(vals):
    row = {}
    for key in ("coverage", "false_reuse", "retention", "safe_frac"):
        arr = np.array([v[key] for v in vals], dtype=float)
        row[key + "_mean"] = float(arr.mean())
        row[key + "_sd"] = float(arr.std(ddof=1))
    row["n_test_mean"] = float(np.mean([v["n_test"] for v in vals]))
    return row


def run_pass(df, sources, alphas, ks, rng, n_repeats):
    """Replay the e3_recal.py RNG stream; evaluate all paired settings."""
    baseline_rows, paired_rows, repeat_rows = [], [], []
    for alpha in alphas:
        z_norm = NormalDist().inv_cdf(1 - alpha)
        for src in sources:
            test_all = df[df["source"] == src]
            pool = df[df["source"] != src]
            if len(test_all) < 4 or len(pool) < 10:
                continue

            model = fit_model(pool, alpha)  # deterministic

            # ---- replay no_recal draws (consume only) ----
            for _ in range(n_repeats):
                rng.permutation(len(pool))

            for k in ks:
                if len(test_all) < k + 2:
                    continue  # original script also consumes no draws here

                per_setting = {s: [] for s in SETTINGS}
                for rep in range(n_repeats):
                    idx = rng.permutation(len(test_all))
                    anc = test_all.iloc[idx[:k]]
                    test = test_all.iloc[idx[k:]]
                    s_anc = anc["S"].to_numpy(dtype=float)
                    s_test = test["S"].to_numpy(dtype=float)

                    # (1) anchor_q -- exact same computation as e3_recal.py
                    pred_anc = model.predict(anc[FEATS])
                    resid_anc = s_anc - pred_anc
                    q_q = quantile_q(resid_anc, alpha)
                    pred_test = model.predict(test[FEATS])
                    per_setting["anchor_q"].append(
                        score_array(s_test, pred_test + q_q))

                    # (2) anchor_only -- NO hhat, constant upper = quantile(S_anc)
                    q_only = quantile_q(s_anc, alpha)
                    per_setting["anchor_only"].append(score_scalar(s_test, q_only))

                    # (3) anchor_mean -- parametric Gaussian upper bound
                    upper_mean = float(s_anc.mean() + z_norm * s_anc.std(ddof=1)) \
                        if k >= 2 else float(s_anc.mean())
                    per_setting["anchor_mean"].append(
                        score_scalar(s_test, upper_mean))

                    repeat_rows.append({
                        "alpha": alpha, "source": src, "k": k, "rep": rep,
                        "setting": "anchor_q", **per_setting["anchor_q"][-1]})
                    repeat_rows.append({
                        "alpha": alpha, "source": src, "k": k, "rep": rep,
                        "setting": "anchor_only", **per_setting["anchor_only"][-1]})
                    repeat_rows.append({
                        "alpha": alpha, "source": src, "k": k, "rep": rep,
                        "setting": "anchor_mean", **per_setting["anchor_mean"][-1]})

                # ---- replay anchor_bq draws (consume only) to align next k ----
                for _ in range(n_repeats):
                    rng.permutation(len(test_all))

                for setting in SETTINGS:
                    row = {"alpha": alpha, "source": src, "k": k,
                           "setting": setting, "n_source": len(test_all),
                           "lemma_ceiling": lemma_ceiling(k, alpha),
                           "n_repeats": n_repeats}
                    row.update(aggregate(per_setting[setting]))
                    baseline_rows.append(row)

                aq = per_setting["anchor_q"]
                ao = per_setting["anchor_only"]
                am = per_setting["anchor_mean"]
                prow = {"alpha": alpha, "source": src, "k": k,
                        "n_source": len(test_all), "n_repeats": n_repeats,
                        "lemma_ceiling": lemma_ceiling(k, alpha)}
                for key in ("coverage", "false_reuse", "retention", "safe_frac"):
                    d = np.array([a[key] for a in aq]) - np.array([a[key] for a in ao])
                    prow[key + "_diff_mean"] = float(d.mean())
                    prow[key + "_diff_sd"] = float(d.std(ddof=1))
                    d2 = np.array([a[key] for a in aq]) - np.array([a[key] for a in am])
                    prow[key + "_diffmean_mean"] = float(d2.mean())
                    prow[key + "_diffmean_sd"] = float(d2.std(ddof=1))
                paired_rows.append(prow)
    return baseline_rows, paired_rows, repeat_rows


def weighted_summary(baseline_rows):
    out = pd.DataFrame(baseline_rows)
    rows = []
    for (alpha, setting, k), g in out.groupby(["alpha", "setting", "k"], sort=True):
        w = g["n_source"].to_numpy(float)
        rows.append({
            "alpha": alpha, "setting": setting, "k": k,
            "coverage": float(np.average(g["coverage_mean"], weights=w)),
            "false_reuse": float(np.average(g["false_reuse_mean"], weights=w)),
            "retention": float(np.average(g["retention_mean"], weights=w)),
            "lemma_ceiling": lemma_ceiling(k, alpha),
            "n_sources": int(len(g)),
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(TABLE, encoding="utf-8-sig")
    sources = sorted(df["source"].unique())

    # ---------- main pass: exact e3_recal.py replay ----------
    rng = np.random.RandomState(SEED)
    base, paired, repeats = run_pass(df, sources, ALPHAS, KS, rng, N_REPEATS)
    base_df = pd.DataFrame(base)
    paired_df = pd.DataFrame(paired)
    repeats_df = pd.DataFrame(repeats)
    summ_df = weighted_summary(base)

    base_df.to_csv(os.path.join(RES, "e3_anchor_only_baseline.csv"),
                   index=False, encoding="utf-8-sig")
    summ_df.to_csv(os.path.join(RES, "e3_anchor_only_summary.csv"),
                   index=False, encoding="utf-8-sig")
    paired_df.to_csv(os.path.join(RES, "e3_anchor_only_paired.csv"),
                     index=False, encoding="utf-8-sig")
    repeats_df.to_csv(os.path.join(RES, "e3_anchor_only_paired_repeats.csv"),
                      index=False, encoding="utf-8-sig")

    # ---------- sanity check against e3_recal_summary.csv ----------
    chk = summ_df[(summ_df.alpha == 0.10) & (summ_df.setting == "anchor_q")
                  & (summ_df.k == 10)]
    print("=== SANITY CHECK: replayed anchor_q vs e3_recal_summary.csv ===")
    ok = True
    if chk.empty:
        print("  FAIL: cell (alpha=.10, anchor_q, k=10) missing")
        ok = False
    else:
        r = chk.iloc[0]
        for key, target in SANITY.items():
            diff = float(r[key]) - target
            status = "PASS" if abs(diff) < 1e-10 else "FAIL"
            ok &= (status == "PASS")
            print(f"  {key:12s} replay={float(r[key]):.12f} "
                  f"target={target:.12f} diff={diff:+.3e} [{status}]")
        print(f"  n_sources={int(r['n_sources'])} (expect 5)")
        ok &= (int(r["n_sources"]) == 5)
    print(f"  OVERALL: {'PASS (exact RNG replay verified)' if ok else 'FAIL -- do NOT report'}")

    # ---------- supplementary k=19 pass (separate, documented RNG stream) ----------
    k19_df = None
    eligible19 = df.groupby("source").size()
    eligible19 = eligible19[eligible19 >= 21].index.tolist()
    if eligible19:
        rng19 = np.random.RandomState(SEED)
        b19, p19, r19 = run_pass(df, sources, ALPHAS, [19], rng19, N_REPEATS)
        k19_df = pd.DataFrame(b19)
        k19_df.to_csv(os.path.join(RES, "e3_anchor_only_k19_supplementary.csv"),
                      index=False, encoding="utf-8-sig")
        print(f"\nSaved k=19 supplementary pass ({len(eligible19)} eligible sources): "
              f"{len(k19_df)} rows")

    print("\n=== weighted summary (main pass) ===")
    print(summ_df.round(4).to_string(index=False))
    print("\n=== paired differences: anchor_q - anchor_only (alpha=0.10) ===")
    print(paired_df[paired_df.alpha == 0.10].round(4).to_string(index=False))
    print("\nSaved:", ", ".join([
        "e3_anchor_only_baseline.csv", "e3_anchor_only_summary.csv",
        "e3_anchor_only_paired.csv", "e3_anchor_only_paired_repeats.csv"]))

    if not ok:
        raise SystemExit("SANITY CHECK FAILED -- inspect RNG order before reporting.")


if __name__ == "__main__":
    main()
