# -*- coding: utf-8 -*-
"""Source-level rerun of the h-hat feature ablation (Table 6).

Reviewer point (review 12, comment 7.4): the feature ablation of
Table~\ref{tab:hhat-ablation} is run under a *pair-level* split, and the
`min_p_missing` flag identifies one source exactly (the 35 iron_vision pairs
are the only ones with a missing permutation p), so source identity can leak
across the train/test boundary. The ablation is therefore rerun under the
paper's own *source-level* (grouped) protocol.

What this script does, all on the shipped 146-pair table
(`results/e3_real_table.csv`):

  mode = pair      : the original ablation protocol, 50 random pair-level
                     draws, RNG seed SEED+1 = 20261110 (Table 6).
  mode = grouped   : whole sources assigned to fit/cal/test, 200 draws,
                     RNG stream seed 20261119 (the paper's source-level arm).
  mode = loso      : leave-one-source-out, 20 resamples per source, seed
                     20261109 (the paper's LOSO arm).

Arms: the five from the original script (full, no_nammd, no_size,
size_only, nammd_only) plus three diagnostics aimed at the flag itself
(full_no_flag, no_size_no_flag, size_flag_only), plus a placebo in which the
flag is permuted across pairs (flag_perm), which keeps its prevalence but
destroys its link to iron_vision.

Every arm inside a mode/alpha sees identical splits, the same quantile-GBM,
and the same conformal rank rule.

Run: python code/repro_audit/hhat_ablation_sourcelevel.py [--draws N]
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _paths  # noqa: E402

RES = _paths.P("results", "repro_audit")
TABLE = _paths.P("results", "e3_real_table.csv")
if not os.path.exists(TABLE):
    TABLE = _paths.P("code", "theory_p1p3", "results", "e3_real_table.csv")

ALPHAS = [0.05, 0.10, 0.20]
N_RANDOM = 50            # pair-level draws (Table 6 protocol)
N_GROUPED = 200          # source-level draws (paper protocol)
N_LOSO = 20              # resamples per source in the LOSO arm
SEED = 20261109          # pair-level / LOSO seed of the original script
SEED_T6 = SEED + 1       # Table 6 pair-level stream
SEED_G = 20261119        # source-level stream of e3_real.py
N_PERM_FLAG = 35         # iron_vision pairs, all with min_p_missing == 1

ARMS = {
    # --- original five (Table 6) ---
    "full":             ["nammd", "min_p", "exc_max", "log_nP", "log_nQ", "min_p_missing"],
    "no_nammd":         ["min_p", "exc_max", "log_nP", "log_nQ", "min_p_missing"],
    "no_size":          ["nammd", "min_p", "exc_max", "min_p_missing"],
    "size_only":        ["log_nP", "log_nQ"],
    "nammd_only":       ["nammd"],
    # --- diagnostics added for the leakage audit ---
    "full_no_flag":     ["nammd", "min_p", "exc_max", "log_nP", "log_nQ"],
    "no_size_no_flag":  ["nammd", "min_p", "exc_max"],
    "size_flag_only":   ["log_nP", "log_nQ", "min_p_missing"],
    "full_no_exc":      ["nammd", "min_p", "log_nP", "log_nQ", "min_p_missing"],
}
PLACEBO_ARM = "flag_perm"   # full features, min_p_missing permuted across pairs
NO_ID_ARM = "full_no_id"    # full features, but on the median re-imputation frame

_DF = {}


def _init(df):
    _DF["df"] = df
    # Median re-imputation frame: e3_real.py fills min_p with 1.0 and exc_max
    # with 0.0 for the 35 iron_vision pairs. Both constants are unique to that
    # source, so each one is by itself a perfect source indicator. Replacing
    # them with the non-iron_vision median removes the indicator without
    # removing the feature, which separates "source identity" from "signal".
    med = df.copy()
    iv = med["source"] == "iron_vision"
    for col in ("min_p", "exc_max"):
        med.loc[iv, col] = float(med.loc[~iv, col].median())
    _DF["df_med"] = med


def model(alpha):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        GradientBoostingRegressor(loss="quantile", alpha=1 - alpha,
                                  n_estimators=300, max_depth=2,
                                  learning_rate=0.03, random_state=0))


def gate(train, cal, test, alpha, feats, want_importance=False):
    """Identical to e3_hhat_ablation.py / e3_real.py::fit_gate."""
    m = model(alpha)
    m.fit(train[feats], train["S"])
    resid = cal["S"].to_numpy() - m.predict(cal[feats])
    k = int(np.ceil((len(resid) + 1) * (1 - alpha)))
    k = min(max(k, 1), len(resid))
    q = float(np.sort(resid)[k - 1])
    upper = m.predict(test[feats]) + q
    passes = upper <= 0.0
    s = test["S"].to_numpy()
    out = {
        "coverage": float(np.mean(s <= upper)),
        "false_reuse": float(np.mean((s > 0) & passes)),
        "retention": float(np.mean(passes)),
        "safe_frac": float(np.mean(s <= 0)),
        "q": q,
    }
    if want_importance:
        gbr = m.named_steps["gradientboostingregressor"]
        out["imp"] = dict(zip(feats, gbr.feature_importances_.tolist()))
    return out


def _run_arms(train, cal, test, alpha, flag_perm_idx=None):
    """Run every arm on one split. Optional permuted-flag placebo."""
    out = {}
    for arm, feats in ARMS.items():
        out[arm] = gate(train, cal, test, alpha, feats,
                        want_importance=(arm == "full"))
    # same splits, median re-imputation frame: no feature is a source constant
    med = _DF["df_med"]
    out[NO_ID_ARM] = gate(med.iloc[list(train.index)], med.iloc[list(cal.index)],
                          med.iloc[list(test.index)], alpha, ARMS["full"])
    if flag_perm_idx is not None:
        flag = _DF["df"]["min_p_missing"].to_numpy()[flag_perm_idx]
        out[PLACEBO_ARM] = gate(train.assign(min_p_missing=flag[np.asarray(train.index)]),
                                cal.assign(min_p_missing=flag[np.asarray(cal.index)]),
                                test.assign(min_p_missing=flag[np.asarray(test.index)]),
                                alpha, ARMS["full"])
    return out


def task_grouped(args):
    alpha, draw, tr, ca, te = args
    df = _DF["df"]
    train, cal, test = df.iloc[tr], df.iloc[ca], df.iloc[te]
    rng = np.random.RandomState(600000 + 89 * draw + int(round(100 * alpha)))
    fpi = rng.permutation(len(df))
    res = _run_arms(train, cal, test, alpha, flag_perm_idx=fpi)
    rows = []
    src_te = sorted(df.iloc[te]["source"].unique())
    for arm, v in res.items():
        rows.append({"mode": "grouped", "alpha": alpha, "draw": draw, "grp": "all",
                     "arm": arm, "n_feats": len(ARMS.get(arm, ARMS["full"])),
                     "n_test": int(len(te)), "test_sources": "|".join(src_te),
                     **{k: v[k] for k in ("coverage", "false_reuse", "retention", "safe_frac", "q")}})
    return rows


def task_pair(args):
    alpha, draw, tr, ca, te = args
    df = _DF["df"]
    rng = np.random.RandomState(700000 + 97 * draw + int(round(100 * alpha)))
    fpi = rng.permutation(len(df))
    test = df.iloc[te]
    res = _run_arms(df.iloc[tr], df.iloc[ca], test, alpha, flag_perm_idx=fpi)
    rows = []
    for arm, v in res.items():
        feats = ARMS.get(arm, ARMS["full"])
        rows.append({"mode": "pair", "alpha": alpha, "draw": draw, "grp": "all",
                     "arm": arm, "n_feats": len(feats),
                     "n_test": int(len(te)), "test_sources": "mixed",
                     **{k: v[k] for k in ("coverage", "false_reuse", "retention", "safe_frac", "q")}})
    return rows


def task_loso(args):
    alpha, src, splits = args
    df = _DF["df"]
    test = df[df["source"] == src]
    rows = []
    acc = {arm: [] for arm in list(ARMS) + [NO_ID_ARM, PLACEBO_ARM]}
    for j, (i_fit, i_cal) in enumerate(splits):
        rng = np.random.RandomState(900000 + 131 * j + int(round(100 * alpha)))
        fpi = rng.permutation(len(df))
        res = _run_arms(df.iloc[i_fit], df.iloc[i_cal], test, alpha, flag_perm_idx=fpi)
        for arm, v in res.items():
            acc[arm].append(v)
    for arm, vals in acc.items():
        feats = ARMS.get(arm, ARMS["full"])
        d = {"mode": "loso", "alpha": alpha, "draw": -1, "grp": src, "arm": arm,
             "n_feats": len(feats), "n_test": int(len(test)), "test_sources": src}
        for k in ("coverage", "false_reuse", "retention", "safe_frac", "q"):
            arr = np.array([v[k] for v in vals])
            d[k] = float(arr.mean())
            d[k + "_sd"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        rows.append(d)
    return rows


def grouped_splits(df, rng, n):
    """Exactly as e3_real.py: whole sources to one side only."""
    sizes = df.groupby("source").size().to_dict()
    names = list(sizes)
    n_tot = len(df)
    out = []
    for _ in range(n):
        order = rng.permutation(len(names))
        nm = [names[i] for i in order]
        cal_s, test_s, fit_s = [], [], []
        for x in nm:
            if sum(sizes[y] for y in cal_s) < 0.2 * n_tot:
                cal_s.append(x)
            elif sum(sizes[y] for y in test_s) < 0.2 * n_tot:
                test_s.append(x)
            else:
                fit_s.append(x)
        tr = np.where(df["source"].isin(fit_s))[0]
        ca = np.where(df["source"].isin(cal_s))[0]
        te = np.where(df["source"].isin(test_s))[0]
        if len(ca) < 5 or len(te) < 5 or len(tr) < 10:
            continue
        out.append((tr, ca, te))
    return out


def pair_splits(df, rng, n):
    """Exactly as e3_hhat_ablation.py random arm: pairs, 60/20/20."""
    out = []
    for _ in range(n):
        idx = rng.permutation(len(df))
        n_fit, n_cal = int(0.6 * len(df)), int(0.2 * len(df))
        out.append((idx[:n_fit], idx[n_fit:n_fit + n_cal], idx[n_fit + n_cal:]))
    return out


def aggregate(long):
    """Mean/sd across draws, per (mode, alpha, grp, arm)."""
    rows = []
    keys = ["coverage", "false_reuse", "retention", "safe_frac"]
    for (mode, alpha, grp, arm), g in long.groupby(["mode", "alpha", "grp", "arm"]):
        d = {"mode": mode, "alpha": float(alpha), "grp": grp, "arm": arm,
             "n_feats": int(g["n_feats"].iloc[0]), "n_draws": int(len(g)),
             "n_test": float(g["n_test"].mean())}
        for k in keys:
            d[k + "_mean"] = float(g[k].mean())
            d[k + "_sd"] = float(g[k].std(ddof=1)) if len(g) > 1 else 0.0
            d[k + "_se"] = d[k + "_sd"] / np.sqrt(len(g)) if len(g) > 0 else 0.0
        rows.append(d)
    return pd.DataFrame(rows)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def paired(long, mode, alpha, arm, base="full", metric="retention"):
    """Paired within-draw contrast: arms share splits, so pair on draw id."""
    d = long[(long["mode"] == mode) & (np.isclose(long["alpha"], alpha)) & (long["draw"] >= 0)]
    p = d.pivot_table(index="draw", columns="arm", values=metric)
    if arm not in p.columns or base not in p.columns:
        return None
    diff = (p[arm] - p[base]).dropna()
    n = len(diff)
    if n < 2:
        return None
    m = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n))
    return {"arm": arm, "base": base, "metric": metric, "n_draws": int(n),
            "mean_diff": round(m, 4), "se": round(se, 4),
            "t": round(m / se, 2) if se > 0 else None,
            "ci95": [round(m - 1.96 * se, 4), round(m + 1.96 * se, 4)],
            "share_positive": round(float((diff > 0).mean()), 3)}


def emit_tex(summary, path):
    """Supplement-ready table fragment (no main.tex edit)."""
    sg = summary["source_level_grouped"]
    pg = summary["pair_level_table6"]
    pc = summary["paired_contrasts"]
    rows = []
    label = {
        "full": "full (6)",
        "no_nammd": "no NAMMD (5)",
        "no_size": "no size (4)",
        "size_only": "size only (2)",
        "nammd_only": "NAMMD only (1)",
        "full_no_flag": "full, no flag (5)",
        "no_size_no_flag": "no size, no flag (3)",
        "size_flag_only": "size + flag (3)",
        "full_no_id": "full, median-fill (6)",
    }
    order = ["full", "no_nammd", "no_size", "size_only", "nammd_only",
             "full_no_flag", "no_size_no_flag", "size_flag_only", "full_no_id"]
    lines = [
        "% Generated by code/repro_audit/hhat_ablation_sourcelevel.py "
        "--analyze-only",
        "% Fragment only: drop into the supplement if a source-level ablation "
        "table is wanted.",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "$\\alpha$ & features & coverage & FR & retention & "
        "$\\Delta$ret (paired) \\\\",
        "\\midrule",
    ]
    for alpha in ("a0.1", "a0.2"):
        for i, arm in enumerate(order):
            if arm not in sg[alpha]:
                continue
            r = sg[alpha][arm]
            k = f"grouped_{alpha}_{arm}"
            d = pc.get(k)
            dstr = "--" if (d is None or arm == "full") else \
                f"${d['mean_diff']:+.3f}$ ({d['se']:.3f})"
            lab = label[arm].replace("_", "\\_")
            lines.append(f"{alpha.replace('a', '')} & {lab} & "
                         f"{r['coverage']:.3f} & {r['false_reuse']:.3f} & "
                         f"{r['retention']:.3f} & {dstr} \\\\")
        if alpha == "a0.1":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=0, help="override draw counts (smoke test)")
    ap.add_argument("--analyze-only", action="store_true",
                    help="reuse the saved long CSV instead of recomputing")
    ap.add_argument("--procs", type=int, default=min(16, os.cpu_count() or 4))
    args = ap.parse_args()
    n_pair = args.draws or N_RANDOM
    n_group = args.draws or N_GROUPED
    n_loso = min(N_LOSO, args.draws) if args.draws else N_LOSO

    os.makedirs(RES, exist_ok=True)
    df = pd.read_csv(TABLE, encoding="utf-8-sig")
    print("table:", df.shape, "sources:", df["source"].nunique())
    flag = df["min_p_missing"].to_numpy()
    vsrc = df.loc[flag > 0, "source"].unique()
    print(f"min_p_missing==1 : {int(flag.sum())} pairs, sources={list(vsrc)}")
    assert int(flag.sum()) == N_PERM_FLAG and len(vsrc) == 1, "flag is not a pure source id"

    t0 = time.time()
    long_path = os.path.join(RES, "hhat_ablation_sourcelevel.csv")
    if args.analyze_only and os.path.exists(long_path):
        long = pd.read_csv(long_path, encoding="utf-8-sig")
        print("analyze-only: loaded", long.shape, "from", os.path.basename(long_path))
    else:
        long_rows = []
        with Pool(args.procs, initializer=_init, initargs=(df,)) as pool:
            # ---- pair-level (Table 6 protocol) ----
            tasks = []
            for alpha in ALPHAS:
                rng = np.random.RandomState(SEED_T6)
                for d, (tr, ca, te) in enumerate(pair_splits(df, rng, n_pair)):
                    tasks.append((alpha, d, tr, ca, te))
            for rows in pool.imap_unordered(task_pair, tasks, chunksize=2):
                long_rows.extend(rows)
            print(f"[pair]    {len(tasks)} draws done  {time.time()-t0:.0f}s")

            # ---- source-level (paper protocol) ----
            tasks = []
            rng_g = np.random.RandomState(SEED_G)   # one stream, as in e3_real.py
            by_alpha = {}
            for alpha in ALPHAS:
                sp = grouped_splits(df, rng_g, n_group)
                by_alpha[alpha] = sp
                for d, (tr, ca, te) in enumerate(sp):
                    tasks.append((alpha, d, tr, ca, te))
            for rows in pool.imap_unordered(task_grouped, tasks, chunksize=2):
                long_rows.extend(rows)
            print(f"[grouped] {len(tasks)} draws done  {time.time()-t0:.0f}s")

            # ---- leave-one-source-out ----
            tasks = []
            for alpha in ALPHAS:
                for src in sorted(df["source"].unique()):
                    test = df[df["source"] == src]
                    pool_df = df[df["source"] != src].reset_index(drop=True)
                    if len(test) < 3 or len(pool_df) < 10:
                        continue
                    rng = np.random.RandomState(SEED)
                    splits = []
                    for _ in range(n_loso):
                        idx = rng.permutation(len(pool_df))
                        n_fit = int(0.7 * len(pool_df))
                        splits.append((idx[:n_fit], idx[n_fit:]))
                    # map back to global positions in df
                    keep = np.where(df["source"] != src)[0]
                    splits = [(keep[a], keep[b]) for a, b in splits]
                    tasks.append((alpha, src, splits))
            for rows in pool.imap_unordered(task_loso, tasks, chunksize=1):
                long_rows.extend(rows)
            print(f"[loso]    {len(tasks)} cells done  {time.time()-t0:.0f}s")

        long = pd.DataFrame(long_rows)
        long.to_csv(long_path, index=False, encoding="utf-8-sig")
    agg = aggregate(long)
    agg.to_csv(os.path.join(RES, "hhat_ablation_sourcelevel_summary.csv"),
               index=False, encoding="utf-8-sig")

    # ---------------- report ----------------
    summary = {"meta": {"table": os.path.relpath(TABLE, _paths.ROOT),
                        "n_pairs": int(len(df)), "n_sources": int(df["source"].nunique()),
                        "n_pair_draws": int(n_pair), "n_grouped_draws": int(n_group),
                        "n_loso_repeats": int(n_loso),
                        "seed_pair_table6": int(SEED_T6), "seed_grouped": int(SEED_G),
                        "arms": {k: v for k, v in ARMS.items()},
                        "placebo_arm": PLACEBO_ARM,
                        "flag_purity": {"n_flagged": int(flag.sum()),
                                        "flagged_sources": [str(s) for s in vsrc]}}}
    print("\n=== reproduction checks (full arm) ===")
    ref = {0.05: (0.954540, 0.002664, 0.012209),
           0.10: (0.874202, 0.015303, 0.052929),
           0.20: (0.782967, 0.027651, 0.153165)}
    checks = {}
    for alpha in ALPHAS:
        g = agg[(agg["mode"] == "grouped") & (agg["alpha"] == alpha) & (agg["arm"] == "full")].iloc[0]
        checks[f"grouped_full_a{alpha}"] = {
            "coverage": round(g["coverage_mean"], 6), "false_reuse": round(g["false_reuse_mean"], 6),
            "retention": round(g["retention_mean"], 6),
            "ref_coverage": ref[alpha][0], "ref_false_reuse": ref[alpha][1],
            "ref_retention": ref[alpha][2],
            "d_coverage": round(g["coverage_mean"] - ref[alpha][0], 6),
            "d_retention": round(g["retention_mean"] - ref[alpha][2], 6)}
        print(f"  a={alpha:.2f} grouped full: cov {g['coverage_mean']:.4f} "
              f"(ref {ref[alpha][0]:.4f})  FR {g['false_reuse_mean']:.4f} "
              f"(ref {ref[alpha][1]:.4f})  ret {g['retention_mean']:.4f} (ref {ref[alpha][2]:.4f})")
    summary["reproduction"] = checks

    print("\n=== pair-level, Table 6 protocol (50 draws, seed 20261110) ===")
    t6 = {}
    for alpha in (0.10, 0.20):
        g = agg[(agg["mode"] == "pair") & (agg["alpha"] == alpha)]
        for _, r in g.set_index("arm").loc[list(ARMS) + [NO_ID_ARM, PLACEBO_ARM]].iterrows():
            print(f"  a={alpha:.2f} {r.name:16s} n={r.n_feats:<2d} cov {r.coverage_mean:.3f} "
                  f"(sd {r.coverage_sd:.3f})  FR {r.false_reuse_mean:.3f}  "
                  f"ret {r.retention_mean:.3f} (sd {r.retention_sd:.3f}, se {r.retention_se:.3f})")
            t6.setdefault(f"a{alpha}", {})[str(r.name)] = {
                "n_feats": int(r.n_feats), "coverage": round(r.coverage_mean, 4),
                "false_reuse": round(r.false_reuse_mean, 4),
                "retention": round(r.retention_mean, 4),
                "retention_sd": round(r.retention_sd, 4)}
    summary["pair_level_table6"] = t6

    print("\n=== source-level (grouped), 200 draws, seed 20261119 ===")
    sg = {}
    for alpha in ALPHAS:
        g = agg[(agg["mode"] == "grouped") & (agg["alpha"] == alpha)].set_index("arm")
        for arm in list(ARMS) + [NO_ID_ARM, PLACEBO_ARM]:
            r = g.loc[arm]
            print(f"  a={alpha:.2f} {arm:16s} n={int(r.n_feats):<2d} cov {r.coverage_mean:.3f} "
                  f"(sd {r.coverage_sd:.3f})  FR {r.false_reuse_mean:.3f}  "
                  f"ret {r.retention_mean:.3f} (sd {r.retention_sd:.3f}, se {r.retention_se:.3f})")
            sg.setdefault(f"a{alpha}", {})[arm] = {
                "n_feats": int(r.n_feats), "coverage": round(r.coverage_mean, 4),
                "coverage_sd": round(r.coverage_sd, 4),
                "false_reuse": round(r.false_reuse_mean, 4),
                "retention": round(r.retention_mean, 4),
                "retention_sd": round(r.retention_sd, 4),
                "retention_se": round(r.retention_se, 4),
                "n_test": round(r.n_test, 1)}
    summary["source_level_grouped"] = sg

    print("\n=== LOSO (20 resamples per source) ===")
    ls = {}
    for alpha in (0.10, 0.20):
        g = agg[(agg["mode"] == "loso") & (agg["alpha"] == alpha)]
        m = g.groupby("arm")[["coverage_mean", "false_reuse_mean", "retention_mean"]].mean()
        for arm in list(ARMS) + [NO_ID_ARM, PLACEBO_ARM]:
            r = m.loc[arm]
            print(f"  a={alpha:.2f} {arm:16s} cov {r.coverage_mean:.3f}  "
                  f"FR {r.false_reuse_mean:.3f}  ret {r.retention_mean:.3f}  "
                  f"(source-mean)")
            ls.setdefault(f"a{alpha}", {})[arm] = {
                "coverage": round(r.coverage_mean, 4),
                "false_reuse": round(r.false_reuse_mean, 4),
                "retention": round(r.retention_mean, 4)}
    summary["loso_source_mean"] = ls

    # ---- ordering comparisons at alpha=0.10 over the shared five arms ----
    core = ["full", "no_nammd", "no_size", "size_only", "nammd_only"]
    order = {}
    for alpha in (0.10, 0.20):
        pv = agg[(agg["mode"] == "pair") & (agg["alpha"] == alpha)].set_index("arm")["retention_mean"]
        gv = agg[(agg["mode"] == "grouped") & (agg["alpha"] == alpha)].set_index("arm")["retention_mean"]
        lv = (agg[(agg["mode"] == "loso") & (agg["alpha"] == alpha)]
              .groupby("arm")["retention_mean"].mean())
        order[f"a{alpha}"] = {
            "pair_ranking": list(pv.loc[core].sort_values(ascending=False).index),
            "grouped_ranking": list(gv.loc[core].sort_values(ascending=False).index),
            "loso_ranking": list(lv.loc[core].sort_values(ascending=False).index),
            "spearman_pair_grouped": spearman(pv.loc[core].to_numpy(), gv.loc[core].to_numpy()),
            "spearman_pair_loso": spearman(pv.loc[core].to_numpy(), lv.loc[core].to_numpy()),
            "spearman_grouped_loso": spearman(gv.loc[core].to_numpy(), lv.loc[core].to_numpy()),
        }
        print(f"\n--- ordering a={alpha} ---")
        print("  pair   :", order[f"a{alpha}"]["pair_ranking"])
        print("  grouped:", order[f"a{alpha}"]["grouped_ranking"])
        print("  loso   :", order[f"a{alpha}"]["loso_ranking"])
        print(f"  spearman pair~grouped {order[f'a{alpha}']['spearman_pair_grouped']:.2f} | "
              f"pair~loso {order[f'a{alpha}']['spearman_pair_loso']:.2f} | "
              f"grouped~loso {order[f'a{alpha}']['spearman_grouped_loso']:.2f}")
    summary["ordering"] = order

    # ---- the flag's own contribution, both protocols ----
    print("\n=== flag contribution (full minus full_no_flag) ===")
    flagc = {}
    for mode in ("pair", "grouped"):
        for alpha in ALPHAS:
            g = agg[(agg["mode"] == mode) & (agg["alpha"] == alpha)].set_index("arm")
            d = {k: round(g.loc["full", k] - g.loc["full_no_flag", k], 4)
                 for k in ("coverage_mean", "false_reuse_mean", "retention_mean")}
            d["retention_rel"] = (round(g.loc["full", "retention_mean"]
                                        / max(g.loc["full_no_flag", "retention_mean"], 1e-9), 3))
            flagc[f"{mode}_a{alpha}"] = d
            print(f"  {mode:8s} a={alpha:.2f} d_cov {d['coverage_mean']:+.3f} "
                  f"d_FR {d['false_reuse_mean']:+.3f} d_ret {d['retention_mean']:+.3f} "
                  f"(ratio {d['retention_rel']}x)")
    summary["flag_contribution"] = flagc

    # ---- paired within-draw contrasts (arms share splits) ----
    print("\n=== paired retention contrasts vs full (per-draw differences) ===")
    pc = {}
    contrasts = ["full_no_flag", "full_no_exc", NO_ID_ARM, PLACEBO_ARM,
                 "no_size", "no_size_no_flag", "no_nammd", "size_only",
                 "nammd_only", "size_flag_only"]
    for mode in ("pair", "grouped"):
        for alpha in (0.10, 0.20):
            for arm in contrasts:
                r = paired(long, mode, alpha, arm, base="full")
                if r is None:
                    continue
                pc[f"{mode}_a{alpha}_{arm}"] = r
                print(f"  {mode:8s} a={alpha:.2f} {arm:16s} - full: "
                      f"{r['mean_diff']:+.3f} (se {r['se']:.3f}, t {r['t']}, "
                      f"pos {r['share_positive']:.2f})")
    summary["paired_contrasts"] = pc

    # ---- placebo: permuted flag ----
    print("\n=== placebo: permuted flag (same prevalence, source link destroyed) ===")
    pl = {}
    for mode in ("pair", "grouped"):
        for alpha in (0.10, 0.20):
            g = agg[(agg["mode"] == mode) & (agg["alpha"] == alpha)].set_index("arm")
            d = {"full": round(g.loc["full", "retention_mean"], 4),
                 "full_no_flag": round(g.loc["full_no_flag", "retention_mean"], 4),
                 "flag_perm": round(g.loc[PLACEBO_ARM, "retention_mean"], 4)}
            d["flag_gain_real"] = round(d["full"] - d["full_no_flag"], 4)
            d["flag_gain_permuted"] = round(d["flag_perm"] - d["full_no_flag"], 4)
            pl[f"{mode}_a{alpha}"] = d
            print(f"  {mode:8s} a={alpha:.2f} full {d['full']:.3f} | no_flag "
                  f"{d['full_no_flag']:.3f} | permuted-flag {d['flag_perm']:.3f}  "
                  f"=> real gain {d['flag_gain_real']:+.3f}, permuted gain "
                  f"{d['flag_gain_permuted']:+.3f}")
    summary["flag_placebo"] = pl

    # ---- how often does iron_vision land in the test fold? ----
    g_long = long[(long["mode"] == "grouped") & (long["draw"] >= 0)]
    per_draw = g_long.drop_duplicates(["alpha", "draw"])
    n_iv = per_draw["test_sources"].str.contains("iron_vision").sum()
    print(f"\niron_vision in test fold: {n_iv}/{len(per_draw)} grouped draws")
    summary["iron_vision_test_frequency"] = {"n_draws": int(len(per_draw)),
                                            "n_with_iron_vision": int(n_iv)}

    with open(os.path.join(RES, "hhat_ablation_sourcelevel.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    emit_tex(summary, os.path.join(RES, "hhat_ablation_sourcelevel.tex"))
    print("\nsaved:", os.path.join(RES, "hhat_ablation_sourcelevel.csv"))
    print("saved:", os.path.join(RES, "hhat_ablation_sourcelevel_summary.csv"))
    print("saved:", os.path.join(RES, "hhat_ablation_sourcelevel.json"))
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
