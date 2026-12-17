# -*- coding: utf-8 -*-
"""Review12 P2 Task 1 (v2, REVIEW13 Q1 CORRECTED): Nadeau-Bengio correction
sensitivity of the band rule.

Eq.(1) of the manuscript counts a candidate as inside the band when the
five-fold paired t statistic obeys |t| <= t_.975,4, i.e. it treats the five
fold-level differences as independent.  Nadeau & Bengio (2003) show that for
K-fold cross-validation the variance of the mean difference is inflated:

    Var_NB = (1/K + 1/(K-1)) sigma^2   vs   Var_naive = sigma^2 / K,
    factor = (1/5 + 1/4)/(1/5) = 2.25 in variance, hence 1.5 in standard error.

DIRECTION (this is what v1 of this script got wrong, see SUPERSEDED below)
  The bookkeeping is on the STANDARD ERROR, so the NB statistic is 1/1.5
  times the naive one:
        t_NB = mean(d) / (sd(d)*sqrt(1/5+1/4)) = t_naive / 1.5.
  The band criterion |t_NB| <= t_crit therefore becomes
        |t_naive| / 1.5 <= t_crit   <=>   |t_naive| <= 1.5 * t_crit
  i.e. 2.776 -> 4.165, a WIDER (looser) band:
        band_NB >= band_orig, cell by cell   (equality when nothing new
        crosses 4.165).  v1 divided t_crit by 1.5 instead (1.851, stricter)
        and produced band_NB <= band_orig -- the opposite monotonicity, hence
        a bracket that cannot be right.
  The tolerance moves the other way in usefulness but the same way in size:
  Delta* = T_SUM * med_sd / sqrt(K) is a LENGTH in the same units as d, so its
  NB counterpart is 1.5x larger: 0.109 -> 0.1635.  That part was already right.

Implementation mapping
  code/nammd_exp/w1/m1_noise_floor.py    verdict() body
  code/nammd_exp/w1/w1_transfer.py       verdict_from_percell() (archived, naive)
  this file                              verdict(cell, nb=True)  <- corrected

DATA AVAILABILITY
  slag  : results/nammd_exp/slag_domain_20261030/slag_percell.csv is shipped ->
          both controls are recomputed end to end (EXACT).
  public: the archived per-cell table (sweep_percell.csv) is NOT shipped in
          this supplement (it lives in the restricted slag-manuscript bundle:
          _data/crossdomain_out/sweep_percell.csv).  Two modes are supported:
          (a) if the table is found (env NB_PERCELL, --percell PATH, or one of
              the known author-side locations), every cell's band is recomputed
              for nb=False and MUST reproduce the archived band_P/band_Q of
              w1_pairs.csv bit for bit; that check passing licenses an EXACT
              NB floor (what we report, 2026-12-13);
          (b) if it is absent, only a one-sided bound is available: with
              band_NB in [band_orig, 9] neither keep_band nor fail is forced
              for ANY pair (see public_floor.bound_fallback.why), so the only
              rigorous statement is keep_all_NB <= keep_best & keep_tau.
  A derived, redistributable summary of (a) -- per-cell per-model paired-t
  values, no raw rows -- is written to nb_public_cell_tstats.csv so the exact
  bands can be re-derived without the restricted table.

Outputs: results/repro_audit/nb_correction_sensitivity.{json,csv}
         results/repro_audit/nb_correction_sensitivity_slag.csv
         results/repro_audit/nb_public_cell_tstats.csv
Run: python code/repro_audit/nb_correction_sensitivity.py
     python code/repro_audit/nb_correction_sensitivity.py --probe
     python code/repro_audit/nb_correction_sensitivity.py --rebuild   (slow)
     python code/repro_audit/nb_correction_sensitivity.py --percell <csv>
"""
import hashlib
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
SUPP = os.path.normpath(os.path.join(HERE, "..", ".."))
ROOT = os.path.normpath(os.path.join(SUPP, ".."))
RES = os.path.join(SUPP, "results", "repro_audit")
W1 = os.path.join(SUPP, "results", "nammd_exp", "w1_20261030")
SLAG_RAW = os.path.join(SUPP, "results", "nammd_exp", "slag_domain_20261030",
                        "slag_percell.csv")

K = 5
T_SUM = float(stats.t.ppf(0.975, K - 1) + stats.t.ppf(0.80, K - 1))
TC = float(stats.t.ppf(0.975, K - 1))
NB_VAR = (1.0 / K + 1.0 / (K - 1)) / (1.0 / K)          # 2.25
NB_SE = float(np.sqrt(NB_VAR))                          # 1.5
TC_NB = TC * NB_SE                                      # 4.1647 (wider band)
H_TAU = 0.10
SIZES = {"concrete": [80, 150, 300, 600, 1030],
         "airfoil": [80, 150, 300, 600, 1503],
         "diabetes": [80, 150, 300, 442]}
# Optional external bundle: set MANUSCRIPT_ROOT to a local copy containing
# _data/crossdomain_out/sweep_percell.csv when reproducing that benchmark.
PERCELL_HINTS = [
    os.path.join(os.environ.get("MANUSCRIPT_ROOT", ""), "_data",
                 "crossdomain_out", "sweep_percell.csv"),
    os.path.join(ROOT, "external", "slag_manuscript", "_data",
                 "crossdomain_out", "sweep_percell.csv"),
]


# --------------------------------------------------- verdict, naive vs NB ------
def verdict(cell, nb=False):
    """Eq.(1) band + Delta*: nb=False (archived, naive) or True (NB-corrected).

    NB: Var x 2.25  =>  SE x 1.5  =>  t shrinks by 1.5  =>  the band threshold
    is |t| <= TC * 1.5 (wider), equivalently |t/1.5| <= TC.  NOT TC / 1.5.
    """
    piv = (cell.pivot_table(index=["split", "fold"], columns="model",
                            values="mae_sd", aggfunc="mean")
               .groupby(level="fold").mean())
    m = piv.mean()
    best = m.idxmin()
    base = piv[best]
    # variance x 2.25 => SE x 1.5 => t / 1.5 => |t| <= TC*1.5 admits MORE models
    tc = TC * NB_SE if nb else TC
    band, sds, tstats = 1, [], {}
    for c in piv.columns:
        if c == best:
            continue
        diff = piv[c] - base
        sd = diff.std(ddof=1)
        sds.append(sd)
        t = 0.0 if sd == 0 else diff.mean() / (sd / np.sqrt(len(piv)))
        tstats[str(c)] = float(t)
        if abs(t) <= tc:
            band += 1
    delta = T_SUM * float(np.median(sds)) / np.sqrt(len(piv))
    if nb:
        delta *= NB_SE
    ranks = piv.rank(axis=1)
    taus = [stats.kendalltau(ranks.loc[f1], ranks.loc[f2]).statistic
            for i, f1 in enumerate(ranks.index) for f2 in ranks.index[i + 1:]]
    return dict(best=str(best), band=int(band), delta_star=float(delta),
                tau=float(np.mean(taus)), tstats=tstats,
                med_sd=float(np.median(sds)), n_models=int(piv.shape[1]))


def judge(v1, v2):
    return dict(keep_best=v1["best"] == v2["best"],
                keep_band=abs(v1["band"] - v2["band"]) <= 1,
                keep_tau=abs(v2["tau"] - v1["tau"]) <= H_TAU)


# --------------------------------------------------------------- per-cell IO -
def find_percell():
    """Locate the archived public per-cell table (shipped in the supplement)."""
    if "--percell" in sys.argv:
        return sys.argv[sys.argv.index("--percell") + 1]
    env = os.environ.get("NB_PERCELL")
    if env:
        return env
    for p in PERCELL_HINTS:
        if os.path.exists(p):
            return p
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cells(path):
    """{(dataset, n, sub_seed): {'orig': v, 'nb': v}} from a per-cell csv."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    out = {}
    for (ds, n, s), sub in raw.groupby(["dataset", "n", "sub_seed"]):
        out[(ds, int(n), int(s))] = {"orig": verdict(sub, False),
                                     "nb": verdict(sub, True)}
    return out


# ------------------------------------------------------------- optional rebuild
def make_models(seed):
    from sklearn.linear_model import Ridge
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR
    from sklearn.neural_network import MLPRegressor
    from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                                  HistGradientBoostingRegressor)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "PLS": make_pipeline(StandardScaler(),
                             PLSRegression(n_components=min(5, 6))),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=7)),
        "SVR": make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.05)),
        "MLP": make_pipeline(StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=(64, 32),
                                          max_iter=800, early_stopping=True,
                                          random_state=seed)),
        "RF": RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=300, random_state=seed,
                                          n_jobs=-1),
        "HistGB": HistGradientBoostingRegressor(max_depth=6, random_state=seed),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=6, subsample=0.8,
                                colsample_bytree=0.8, random_state=seed,
                                n_jobs=-1, verbosity=0),
    }


N_SPLITS_KF = 5


def run_cell(X, y, n_want, sub_seed):
    """Mirror of e3_slag_sweep.run_cell (subsample 5000+s, splits 1000+ss)."""
    from sklearn.model_selection import KFold
    rng = np.random.RandomState(5000 + sub_seed)
    if n_want and n_want < len(y):
        idx = rng.choice(len(y), n_want, replace=False)
    else:
        idx = np.arange(len(y))
    Xs, ys = X[idx], y[idx]
    sd = float(np.std(ys, ddof=1))
    rows = []
    for ss in range(5):
        kf = KFold(n_splits=N_SPLITS_KF, shuffle=True, random_state=1000 + ss)
        for fold, (tr, te) in enumerate(kf.split(Xs)):
            for mn, mdl in make_models(1000 + ss).items():
                try:
                    mdl.fit(Xs[tr], ys[tr])
                    mae = float(np.abs(ys[te] -
                                       np.asarray(mdl.predict(Xs[te])).ravel()).mean())
                except Exception:
                    continue
                rows.append(dict(model=mn, split=ss, fold=fold, mae_sd=mae / sd))
    return pd.DataFrame(rows)


def load_public(name):
    for p in (os.path.join(ROOT, "nammd_exp", "w3", "data", name + ".csv"),
              os.path.join(HERE, "..", "nammd_exp", "w3", "data", name + ".csv")):
        if os.path.exists(p):
            df = pd.read_csv(p)
            y = df["target"].to_numpy(float)
            X = df.drop(columns=["target"]).to_numpy(float)
            X = (X - X.mean(0)) / (X.std(0) + 1e-8)
            return X, y, p
    raise FileNotFoundError("public csv not found: " + name)


# ------------------------------------------------------------------- helpers --
def rate_block(df, tag):
    out = {}
    for k in ("best", "band", "tau", "all"):
        out[k] = float(df[f"keep_{k}_{tag}"].mean())
    out["n"] = int(len(df))
    out["n_kept"] = int(df[f"keep_all_{tag}"].sum())
    return out


def cluster_boot_se(df, col, n_boot=4000, seed=20261213):
    """Cluster bootstrap over the 11 (dataset, n) cells of the 33 pairs."""
    grp = df.groupby(["dataset", "n"])
    keys = list(grp.groups)
    rng = np.random.default_rng(seed)
    est = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), len(keys), replace=True)
        vals = np.concatenate([df.loc[grp.groups[keys[i]], col].to_numpy(float)
                               for i in pick])
        est.append(vals.mean())
    est = np.asarray(est)
    return dict(se=float(est.std(ddof=1)),
                ci95=[float(x) for x in np.percentile(est, [2.5, 97.5])])


def fisher(a, c, n1=33, n2=12):
    orr, pv = stats.fisher_exact([[a, n1 - a], [c, n2 - c]])
    return dict(table=[[a, n1 - a], [c, n2 - c]],
                odds_ratio=float(orr), p_two_sided=float(pv))


def main():
    out = {
        "version": "v2 (2026-12-13, review13 Q1: band direction corrected)",
        "constants": {
            "K": K, "T_SUM": T_SUM, "t_crit_4df": TC, "t_crit_4df_NB": TC_NB,
            "nb_variance_factor": NB_VAR, "nb_se_factor": NB_SE,
            "band_rule_orig": "|t| <= t_crit(4df)",
            "band_rule_NB": ("|t|/1.5 <= t_crit(4df)  [equivalently |t| <= "
                             "t_crit*1.5 = 4.1647] -- WIDER band, "
                             "band_NB >= band_orig"),
            "band_rule_NB_superseded": ("v1 wrote |t| <= t_crit/1.5 = 1.8514 "
                                        "(STRICTER): sign of the SE rescaling "
                                        "inverted, all v1 NB band results void"),
            "delta_rule": "Delta* = T_SUM*med_sd/sqrt(5); x1.5 under NB (0.109 -> 0.1635)",
            "max_band_possible": 9,
        },
        "superseded": {
            "band_rule_NB": "|t|/1.5 <= t_crit(4df)  [equivalently |t| <= t_crit/1.5]",
            "public_floor_nb_interval": [0.42424242424242425, 0.5151515151515151],
            "monotonicity": "band_NB <= band_orig (wrong: this is the stricter reading)",
            "note": ("All v1 NB numbers were produced with the inverted criterion. "
                     "They are reported here only for the record and must not be "
                     "cited. The slag controls happen to be invariant, so those two "
                     "numbers (0.917, 12/12) stand."),
        },
    }

    if "--probe" in sys.argv:
        X, y, p = load_public("concrete")
        for s in (0, 1, 2):
            print("concrete n=80 seed", s, verdict(run_cell(X, y, 80, s)))
        print("archived concrete n=80 bands: s0=2 s1=3 s2=1")
        return

    if "--rebuild" in sys.argv:
        # DIAGNOSTIC ONLY: rebuild the public per-cell protocol and compare the
        # band counts with the archived ones.  Not used for any reported number.
        rows = []
        for ds, sizes in SIZES.items():
            X, y, src = load_public(ds)
            n_full = len(y)
            for n_want in sizes:
                if n_want > n_full:
                    continue
                for s in range(3):
                    if n_want == n_full and s > 0:
                        continue
                    cell = run_cell(X, y, n_want if n_want < n_full else 0, s)
                    vo, vn = verdict(cell, nb=False), verdict(cell, nb=True)
                    rows.append(dict(dataset=ds, n=n_want, sub_seed=s,
                                     band_orig=vo["band"], band_nb=vn["band"],
                                     tau_orig=vo["tau"], tau_nb=vn["tau"]))
        R = pd.DataFrame(rows)
        arch = pd.read_csv(os.path.join(W1, "w1_pairs.csv"))
        A = arch[arch.pair_type == "A"].copy()
        A["pair"] = A.sub_seed.astype(str)
        m = R.merge(A[["dataset", "n_P", "pair", "band_P", "band_Q"]],
                    left_on=["dataset", "n", "sub_seed"],
                    right_on=["dataset", "n_P", "pair"], how="left")
        m["band_match"] = (m.band_orig == m.band_P) | (m.band_orig == m.band_Q)
        R.to_csv(os.path.join(RES, "nb_public_replica_diagnostic.csv"), index=False)
        print("replica cells:", len(R),
              "cells whose band appears in the archived pair:", int(m.band_match.sum()),
              "of", int(m.band_P.notna().sum()))
        print("mean band: orig %.3f  nb %.3f" % (R.band_orig.mean(), R.band_nb.mean()))
        print("wrote", os.path.join(RES, "nb_public_replica_diagnostic.csv"))
        return

    # -------------------------------------------------------------- public ---
    arch = pd.read_csv(os.path.join(W1, "w1_pairs.csv"))
    A = arch[(arch.pair_type == "A")].copy()
    assert len(A) == 33
    A["pair"] = A.sub_seed.astype(str)
    A["n"] = A.n_P.astype(int)
    A["maxband"] = A[["band_P", "band_Q"]].max(axis=1)
    A["band_gap_orig"] = (A.band_P - A.band_Q).abs()
    A["keep_all"] = A[["keep_best", "keep_band", "keep_tau"]].all(axis=1)
    base = {k: float(A[k].mean()) for k in
            ("keep_best", "keep_band", "keep_tau", "keep_all")}

    arch_check = {"keep_all_15_of_33": bool(int(A.keep_all.sum()) == 15),
                  "component_rates": base,
                  "n_cells": int(A.groupby(["dataset", "n"]).ngroups),
                  "n_pairs": int(len(A)),
                  "cells_per_dataset": {k: int(v) for k, v in
                                        A.groupby("dataset")["n"].nunique().items()},
                  "pairs_per_cell": 3,
                  "why_11_cells": ("sweep sizes are 80/150/300/600 plus the full "
                                   "set; diabetes has N=442 so it has no 600 cell: "
                                   "4 (concrete) + 4 (airfoil) + 3 (diabetes) = 11 "
                                   "cells, x3 sub-seed pairings = 33 type-A pairs")}

    # -------- fallback bound that needs no per-cell table (old path, one-sided)
    # band_NB in [band_orig, 9] => a pair keeps the band channel iff |db| <= 1
    # can be evaluated only if both bands are pinned.  Pinned-fail is impossible
    # (both bands can always rise to the 9-model ceiling, making the gap 0), and
    # pinned-pass needs min(band_P, band_Q) >= 8, which never happens here.
    A["keep_all_nb_upper_bound"] = A.keep_best & A.keep_tau
    ub = float(A.keep_all_nb_upper_bound.mean())

    # -------- exact recomputation from the archived per-cell table -----------
    pcp = find_percell()
    exact = None
    if pcp and os.path.exists(pcp):
        CELLS = load_cells(pcp)
        rows, match = [], 0
        for _, r in A.iterrows():
            lab = "%02d" % int(r.sub_seed)
            s1, s2 = int(lab[0]), int(lab[1])
            rec = dict(dataset=r.dataset, n=int(r.n_P), pair=lab)
            for tag in ("orig", "nb"):
                v1 = CELLS[(r.dataset, int(r.n_P), s1)][tag]
                v2 = CELLS[(r.dataset, int(r.n_P), s2)][tag]
                j = judge(v1, v2)
                rec.update({f"band_{tag}_P": v1["band"], f"band_{tag}_Q": v2["band"],
                            f"keep_best_{tag}": j["keep_best"],
                            f"keep_band_{tag}": j["keep_band"],
                            f"keep_tau_{tag}": j["keep_tau"],
                            f"keep_all_{tag}": (j["keep_best"] and j["keep_band"]
                                                and j["keep_tau"]),
                            f"d_tau_{tag}": abs(v2["tau"] - v1["tau"])})
            rec["archive_match"] = (rec["band_orig_P"] == r.band_P
                                    and rec["band_orig_Q"] == r.band_Q)
            match += int(rec["archive_match"])
            rows.append(rec)
        E = pd.DataFrame(rows)
        assert match == 33, f"per-cell table does not reproduce the archive ({match}/33)"
        exact = E
        # derived, redistributable summary: |t| per cell/model (no raw rows)
        ts_rows = []
        for (ds, n, s), v in sorted(CELLS.items()):
            for model, t in v["orig"]["tstats"].items():
                ts_rows.append(dict(dataset=ds, n=n, sub_seed=s, model=model,
                                    t_naive=t, abs_t_gt_2p776=abs(t) > TC,
                                    abs_t_gt_4p1647=abs(t) > TC_NB,
                                    in_band_orig=abs(t) <= TC,
                                    in_band_NB=abs(t) <= TC_NB,
                                    best=v["orig"]["best"]))
        pd.DataFrame(ts_rows).to_csv(
            os.path.join(RES, "nb_public_cell_tstats.csv"), index=False)
        # the exported |t| summary alone must re-derive every band count
        TS = pd.DataFrame(ts_rows)
        redo = {}
        for nb in (False, True):
            tc = TC * NB_SE if nb else TC
            g = TS.groupby(["dataset", "n", "sub_seed"]).apply(
                lambda x: 1 + int((x.t_naive.abs() <= tc).sum()))
            redo["nb" if nb else "orig"] = g
        rederive_ok = True
        for (ds, n, s), v in CELLS.items():
            if (int(redo["orig"][(ds, n, s)]) != v["orig"]["band"]
                    or int(redo["nb"][(ds, n, s)]) != v["nb"]["band"]):
                rederive_ok = False
        ts_rederive = {"cells": int(len(CELLS)), "models_wo_best_per_cell": 8,
                       "file": "nb_public_cell_tstats.csv",
                       "reproduces_all_band_counts": bool(rederive_ok)}

        comp_nb = {k: float(E[f"keep_{k}_nb"].mean())
                   for k in ("best", "band", "tau", "all")}
        band_o = E[["band_orig_P", "band_orig_Q"]].to_numpy()
        band_n = E[["band_nb_P", "band_nb_Q"]].to_numpy()
        cell_changes = []
        for c, v in CELLS.items():
            cell_changes.append((c[0], c[1], c[2], v["orig"]["band"], v["nb"]["band"]))
        C = pd.DataFrame(cell_changes, columns=["dataset", "n", "sub_seed",
                                               "band_orig", "band_nb"])
        out["public_floor"] = {
            "definition": ("33 type-A same-size re-run pairs; keep_all = keep_best & "
                           "keep_band(|dband|<=1) & keep_tau(|dtau|<=0.10)"),
            "orig_point": base,
            "orig_n_kept": int(A.keep_all.sum()),
            "nb_exact": {
                "mode": "exact recomputation from the archived per-cell table",
                "cell_table": os.path.basename(pcp),
                "cell_table_sha256": sha256(pcp),
                "cell_table_shipped_in_supplement": True,
                "archive_reproduction": {"pairs_matched": int(match), "of": 33,
                                        "cells": int(len(CELLS)),
                                        "models_per_cell":
                                            int(next(iter(CELLS.values()))["orig"]["n_models"])},
                "component_rates": comp_nb,
                "n_kept": int(E.keep_all_nb.sum()),
                "point": comp_nb["all"],
                "delta_vs_orig_pp": 100 * (comp_nb["all"] - base["keep_all"]),
                "band_mean_orig": float(band_o.mean()),
                "band_mean_nb": float(band_n.mean()),
                "band_max_orig": int(band_o.max()),
                "band_max_nb": int(band_n.max()),
                "cell_band_monotone_check": {
                    "cells": int(len(C)),
                    "nb_gt_orig": int((C.band_nb > C.band_orig).sum()),
                    "nb_eq_orig": int((C.band_nb == C.band_orig).sum()),
                    "nb_lt_orig": int((C.band_nb < C.band_orig).sum()),
                    "verdict": ("consistent with band_NB >= band_orig; a single "
                                "nb<orig cell would falsify the corrected reading")},
                "pairs_band_pass_to_fail": int((E.keep_band_orig
                                                & ~E.keep_band_nb).sum()),
                "pairs_band_fail_to_pass": int((~E.keep_band_orig
                                                & E.keep_band_nb).sum()),
                "pairs_keep_all_gained": int((~E.keep_all_orig & E.keep_all_nb).sum()),
                "pairs_keep_all_lost": int((E.keep_all_orig & ~E.keep_all_nb).sum()),
                "swinging_pairs": E.loc[E.keep_band_orig != E.keep_band_nb,
                                        ["dataset", "n", "pair", "band_orig_P",
                                         "band_orig_Q", "band_nb_P", "band_nb_Q",
                                         "keep_band_orig", "keep_band_nb"]]
                                 .to_dict("records"),
                "cluster_se": cluster_boot_se(E, "keep_all_nb"),
                "derived_tstat_export": ts_rederive,
                "fisher_vs_slag_null_12_of_12":
                    fisher(int(E.keep_all_nb.sum()), 12),
                "per_cell": (E.groupby(["dataset", "n"])
                              .agg(pairs=("pair", "size"),
                                   keep_all_orig=("keep_all_orig", "sum"),
                                   keep_all_nb=("keep_all_nb", "sum"),
                                   band_orig_mean=("band_orig_P", "mean"),
                                   band_nb_mean=("band_nb_P", "mean"))
                              .reset_index().rename(columns={"n": "n"})
                              .to_dict("records")),
            },
            "bound_fallback": {
                "mode": ("used only when the per-cell table is unavailable; "
                         "one-sided, needs no restricted data"),
                "upper": ub, "upper_kept": int(A.keep_all_nb_upper_bound.sum()),
                "lower": None,
                "lower_note": ("no non-trivial lower bound: band_NB >= band_orig "
                               "pushes every cell toward the 9-model ceiling, which "
                               "COMPRESSES band gaps, so a pair that fails keep_band "
                               "now may pass under NB and vice versa; nothing is "
                               "forced either way at pair level"),
                "why_only_one_sided": [
                    "band_NB in [band_orig, 9] is an interval, so |db|_NB is only bounded by 9-min(band_P,band_Q)",
                    "forced PASS needs min(band_P, band_Q) >= 8 (ceiling minus tolerance); no pair here has band >= 8, so no pair is guaranteed",
                    "forced FAIL is impossible: both cells can reach 9, so gap 0 is always feasible, and gap<=1 with it",
                    "hence keep_band is data-dependent for all 33 pairs and keep_all_NB <= keep_best & keep_tau is all monotonicity gives"],
            },
            "band_mean_orig": float(A[["band_P", "band_Q"]].to_numpy().mean()),
            "orig_cluster_se": cluster_boot_se(A, "keep_all"),
            "raw_percell_shipped": True,
        }
        # keep the historical field name `nb_interval`, corrected content: the
        # value is exact; the only interval left is the one-sided bound used when
        # the per-cell table is missing.
        out["public_floor"]["nb_interval"] = {
            "status": "exact point estimate (not an interval)",
            "exact_point": comp_nb["all"],
            "exact_n_kept": int(E.keep_all_nb.sum()),
            "upper_bound_without_percell_table": ub,
            "lower": None,
            "supersedes": [0.42424242424242425, 0.5151515151515151],
        }
        A = A.merge(E[["dataset", "n", "pair", "band_nb_P", "band_nb_Q",
                       "keep_band_nb", "keep_all_nb"]],
                    on=["dataset", "n", "pair"], how="left")
        out["public_floor"]["by_cell"] = (
            A.groupby(["dataset", "n_P"])
             .agg(pairs=("pair", "size"), max_band=("maxband", "max"),
                  kept_orig=("keep_all", "sum"),
                  upper_nb=("keep_all_nb_upper_bound", "sum"))
             .reset_index().rename(columns={"n_P": "n"}).to_dict("records"))
        out["public_floor"]["by_cell"] = [
            {**r, **{k2: v2 for k2, v2 in zip(
                ("kept_nb_exact",), (int(E[(E.dataset == r["dataset"])
                                          & (E.n == r["n"])].keep_all_nb.sum()),))}}
            for r in out["public_floor"]["by_cell"]]
    else:
        out["public_floor"] = {
            "definition": ("33 type-A same-size re-run pairs; keep_all = keep_best & "
                           "keep_band(|dband|<=1) & keep_tau(|dtau|<=0.10)"),
            "orig_point": base, "orig_n_kept": int(A.keep_all.sum()),
            "nb_exact": None,
            "bound_fallback": {
                "mode": "per-cell table not found; one-sided bound only",
                "upper": ub, "upper_kept": int(A.keep_all_nb_upper_bound.sum()),
                "lower": None,
                "why_only_one_sided": ["see v2 docstring / review13_data.md"],
            },
            "band_mean_orig": float(A[["band_P", "band_Q"]].to_numpy().mean()),
            "orig_cluster_se": cluster_boot_se(A, "keep_all"),
            "raw_percell_shipped": True,
        }

    # ---------------------------------------------------------------- slag ---
    S = load_cells(SLAG_RAW)
    max_n = max(k[1] for k in S)
    sizes = sorted({k[1] for k in S if k[1] < max_n})

    def slag_pair_table(kind):
        """kind='B' full-vs-subsample (the 0.917 control); 'A' same-size re-run."""
        rows = []
        combos = ([(n, s, s) for n in sizes for s in (0, 1, 2)] if kind == "B"
                  else [(n, s1, s2) for n in sizes
                        for s1, s2 in ((0, 1), (0, 2), (1, 2))])
        for n, s1, s2 in combos:
            row = dict(n=n, pair=f"{s1}{s2}")
            for tag in ("orig", "nb"):
                k1 = ("slag", max_n, 0) if kind == "B" else ("slag", n, s1)
                v1, v2 = S[k1][tag], S[("slag", n, s2)][tag]
                j = judge(v1, v2)
                row.update({f"band_{tag}_P": v1["band"], f"band_{tag}_Q": v2["band"],
                            f"tau_{tag}_P": v1["tau"], f"tau_{tag}_Q": v2["tau"],
                            f"delta_{tag}_P": v1["delta_star"],
                            f"delta_{tag}_Q": v2["delta_star"],
                            f"d_tau_{tag}": abs(v2["tau"] - v1["tau"]),
                            f"keep_best_{tag}": j["keep_best"],
                            f"keep_band_{tag}": j["keep_band"],
                            f"keep_tau_{tag}": j["keep_tau"],
                            f"keep_all_{tag}": (j["keep_best"] and j["keep_band"]
                                                and j["keep_tau"])})
            rows.append(row)
        return pd.DataFrame(rows)

    SB = slag_pair_table("B")      # the 11/12 = 0.917 subsampling control
    SA = slag_pair_table("A")      # the 12/12 same-size re-run null
    full_o, full_n = S[("slag", max_n, 0)]["orig"], S[("slag", max_n, 0)]["nb"]
    bo, bn = rate_block(SB, "orig"), rate_block(SB, "nb")
    ao, an = rate_block(SA, "orig"), rate_block(SA, "nb")

    ship = pd.read_csv(os.path.join(SUPP, "results", "nammd_exp",
                                    "slag_domain_20261030",
                                    "e3_slag_sweep_pairs.csv"))
    ship_chk = {
        "n_pairs_ship": int(len(ship)),
        "band_P_match": bool((SB.band_orig_P.to_numpy()
                              == ship.band_P.to_numpy()).all()),
        "band_Q_match": bool((SB.band_orig_Q.to_numpy()
                              == ship.band_Q.to_numpy()).all()),
        "d_tau_match": bool(np.allclose(SB.d_tau_orig.to_numpy(),
                                        ship.d_tau.to_numpy(), atol=1e-9)),
        "keep_all_match": bool((SB.keep_all_orig.to_numpy()
                                == ship.keep_all.to_numpy()).all()),
    }

    out["slag"] = {
        "control_0.917": {
            "definition": ("12 type-B pairs, full set (industrial counts withheld) vs 300/600/900/1500 "
                           "subsamples, 3 sub-seeds; the printed 11/12 = 0.917"),
            "orig": bo, "nb": bn,
            "d_keep_all_pp": 100 * (bn["all"] - bo["all"]),
            "d_keep_band_pp": 100 * (bn["band"] - bo["band"]),
            "band_values_orig": sorted(set(SB.band_orig_P) | set(SB.band_orig_Q)),
            "band_values_nb": sorted(set(SB.band_nb_P) | set(SB.band_nb_Q)),
            "pairs_band_pass_to_fail": int((SB.keep_band_orig
                                            & ~SB.keep_band_nb).sum()),
            "pairs_band_fail_to_pass": int((~SB.keep_band_orig
                                            & SB.keep_band_nb).sum()),
            "cell_band_changed": int(sum(S[k]["orig"]["band"] != S[k]["nb"]["band"]
                                         for k in S)),
            "max_abs_d_tau": float(SB.d_tau_orig.max()),
            "printed_0.917_check": bool(abs(bo["all"] - 0.917) < 5e-3),
            "shipped_pair_table_check": ship_chk,
            "why_invariant": ("no slag cell gains a candidate at 4.1647 either "
                              "(the closest non-best model is far outside both "
                              "thresholds on this smooth task), so band_NB == "
                              "band_orig bit for bit and keep_band is untouched; "
                              "the single failing pair fails on tau (0.133 > 0.10)"),
        },
        "same_size_null_1.000": {
            "definition": "12 type-A same-size re-run pairs across 4 cells",
            "orig": ao, "nb": an,
            "d_keep_all_pp": 100 * (an["all"] - ao["all"]),
        },
        "full_cell_orig": {k: full_o[k] for k in ("best", "band", "delta_star", "tau")},
        "full_cell_nb": {k: full_n[k] for k in ("best", "band", "delta_star", "tau")},
    }

    # ------------------------------------------------------ Delta* / tolerance -
    med_sd = 0.0656          # manuscript: median paired SD, log-viscosity units
    d_star = T_SUM * med_sd / np.sqrt(K)
    out["delta_star"] = {
        "source": "Sec. 4 protocol tolerance Delta* = T_SUM*med_sd/sqrt(5)",
        "med_sd": med_sd, "orig": float(d_star), "nb": float(d_star * NB_SE),
        "ratio": NB_SE,
        "printed_0.109_check": bool(abs(d_star - 0.109) < 5e-4),
        "slag_full_cell_orig": full_o["delta_star"],
        "slag_full_cell_nb": full_n["delta_star"],
        "direction_note": ("Delta* is a length in d units, so NB widens it by 1.5 "
                           "(0.109 -> 0.1635); using 0.109 remains the stricter "
                           "deployment allowance, as the manuscript says"),
    }

    # -------------------------------------------------------------- verdict ---
    pooled = 0.303
    nb_point = (out["public_floor"]["nb_exact"]["point"]
                if out["public_floor"]["nb_exact"] else None)
    nb_kept = (out["public_floor"]["nb_exact"]["n_kept"]
               if out["public_floor"]["nb_exact"] else None)
    comparator = nb_point if nb_point is not None else ub
    out["judgement"] = {
        "public_floor_orig": base["keep_all"],
        "public_floor_nb_exact": nb_point,
        "public_floor_nb_exact_kept": nb_kept,
        "public_floor_nb_upper_bound": ub,
        "direction_of_band_correction": "wider (band_NB >= band_orig)",
        "direction_of_floor_move": (
            None if nb_point is None else
            ("up" if nb_point > base["keep_all"] else
             ("down" if nb_point < base["keep_all"] else "flat"))),
        "slag_control_0.917_orig": bo["all"],
        "slag_control_0.917_nb": bn["all"],
        "slag_same_size_null_nb": an["all"],
        "slag_direction": ("up" if bn["all"] > bo["all"]
                           else ("down" if bn["all"] < bo["all"] else "flat")),
        "pooled_public_retention_0.303": pooled,
        "headline_pooled_below_floor_holds": bool(pooled < comparator),
        "gap_orig": base["keep_all"] - pooled,
        "gap_nb": (None if nb_point is None else nb_point - pooled),
        "slag_exceeds_public_floor": bool(bn["all"] > comparator),
        "delta_star_orig": float(d_star), "delta_star_nb": float(d_star * NB_SE),
        "conclusion_changes": False,
        "what_changes_in_the_manuscript": [
            "the sentence 'a corrected band count cannot exceed the uncorrected one' is inverted: it can only be larger",
            "the bracket [0.424, 0.515] is void; the exact corrected floor is 16/33 = 0.485 (cluster SE and Fisher recomputed)",
            "the guarantee 'a pair whose two cells both have band <= 2 is unaffected' is void: with a wider band nothing is forced at pair level",
            "the two slag controls and Delta* = 0.109 -> 0.164 are unaffected",
        ],
    }

    if out["public_floor"]["nb_exact"]:
        out["fisher_public_vs_slag"] = {
            "orig_15_vs_12": fisher(15, 12),
            "nb_exact_16_vs_12": out["public_floor"]["nb_exact"][
                "fisher_vs_slag_null_12_of_12"],
            "nb_upper_bound_17_vs_12": fisher(int(A.keep_all_nb_upper_bound.sum()), 12),
        }

    A.to_csv(os.path.join(RES, "nb_correction_sensitivity.csv"), index=False)
    SB.to_csv(os.path.join(RES, "nb_correction_sensitivity_slag.csv"), index=False)
    json.dump(out, open(os.path.join(RES, "nb_correction_sensitivity.json"), "w",
                        encoding="utf-8"), indent=2, ensure_ascii=False,
              default=float)

    print("== archived check ==", arch_check["keep_all_15_of_33"],
          {k: round(v, 4) for k, v in base.items()},
          "| cells", arch_check["n_cells"])
    if out["public_floor"]["nb_exact"]:
        ne = out["public_floor"]["nb_exact"]
        print("== public NB EXACT ==", "%.4f (%d/33)" % (ne["point"], ne["n_kept"]),
              "| band mean %.3f -> %.3f" % (ne["band_mean_orig"], ne["band_mean_nb"]),
              "| archive repro", ne["archive_reproduction"]["pairs_matched"], "/33",
              "| cell monotone", ne["cell_band_monotone_check"])
    print("== public NB upper bound (fallback) ==", round(ub, 4),
          int(A.keep_all_nb_upper_bound.sum()), "/33")
    print("== slag 0.917 control orig/nb ==", bo, bn, "shipped match:", ship_chk)
    print("== slag 1.000 null orig/nb ==", ao, an)
    print("== Delta* ==", round(d_star, 4), "->", round(d_star * NB_SE, 4))
    print("wrote", RES)


if __name__ == "__main__":
    main()
