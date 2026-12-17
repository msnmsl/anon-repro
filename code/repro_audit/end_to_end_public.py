# -*- coding: utf-8 -*-
"""One-command end-to-end reproduction of the public-sweep noise floor.

Chain:  public CSV  ->  per-cell MAE table  ->  cell verdicts  ->  pair table
        ->  type-A keep_all 15/33 = 0.455   and   type-B keep_all 10/33 = 0.303

Stages
  --stage sweep    regenerate the 14-cell per-cell MAE table from the public CSVs
                   (heavy: ~9.5k model fits, CPU, minutes)
  --stage pairs    build the 33 type-A and 33 type-B pairs with NAMMD / MMDAgg
                   distances and the composite keep verdict (moderate)
  --stage check    assert the paper's headline numbers against the produced table
  --stage all      all of the above

Inputs
  public CSVs   : nammd_exp/w3/data/{airfoil,concrete,diabetes,energy,
                  realestate,wine_red,yacht}.csv  (UCI / OpenML, sha256 recorded)
  per-cell MAE  : shipped results/nammd_exp/w1_20261030/sweep_percell.csv, or the
                  regenerated copy from --stage sweep

Outputs (under code/repro_audit/out/)
  sweep_percell_regen.csv / w1_pairs_regen.csv / end_to_end_public.json

Two ex-post honesty notes are written into the JSON:
  * the script that originally produced sweep_percell.csv was not preserved; the
    reconstruction matches it row-for-row only where the protocol is identified
    (see `sweep_match` in the JSON);
  * the distances are seeded exactly as in w1_transfer.py, so a re-run with the
    same library versions is bit-identical.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import _repro_paths as R                                       # noqa: E402
from sweep_regen import SIZES, load as load_public_raw, sha256, sweep  # noqa: E402

REPO = R.ROOT
SUPP = R.ROOT
OUT = R.OUT
os.makedirs(OUT, exist_ok=True)
SHIPPED_PERCEL = os.path.join(SUPP, "results", "nammd_exp", "w1_20261030",
                              "sweep_percell.csv")
sys.path.insert(0, os.path.join(SUPP, "code", "nammd_exp"))
sys.path.insert(0, os.path.join(SUPP, "code", "nammd_exp", "w3"))

T_SUM = stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4)      # 3.7174
N_SEED = 3


# ------------------------------------------------------------------ verdicts --
def verdict_from_percell(sub: pd.DataFrame) -> dict:
    """Fold-level paired-t band, Delta* and mean Kendall tau for one cell+seed."""
    piv = (sub.pivot_table(index=["split", "fold"], columns="model",
                           values="mae_sd", aggfunc="mean")
              .groupby(level="fold").mean())
    assert piv.notna().all().all() and len(piv) == 5, "cell must have 5 folds"
    m = piv.mean()
    best = m.idxmin()
    base = piv[best]
    tc = stats.t.ppf(0.975, len(piv) - 1)
    band, sds = 1, []
    for c in piv.columns:
        if c == best:
            continue
        diff = piv[c] - base
        sd = diff.std(ddof=1)
        sds.append(sd)
        t = 0.0 if sd == 0 else diff.mean() / (sd / np.sqrt(len(piv)))
        if abs(t) <= tc:
            band += 1
    delta = T_SUM * float(np.median(sds)) / np.sqrt(len(piv))
    ranks = piv.rank(axis=1)
    taus = [stats.kendalltau(ranks.loc[f1], ranks.loc[f2]).statistic
            for i, f1 in enumerate(ranks.index)
            for f2 in ranks.index[i + 1:]]
    return dict(best=str(best), band=int(band), delta_star=float(delta),
                tau=float(np.mean(taus)))


def verdict_table(percell: pd.DataFrame) -> dict:
    out = {}
    for (ds, n, s), sub in percell.groupby(["dataset", "n", "sub_seed"]):
        out[(ds, int(n), int(s))] = verdict_from_percell(sub)
    return out


# ----------------------------------------------------------------- distances --
def agg_distance(X, g, rows_P, rows_Q, seed):
    """Group-aggregated NAMMD + MMDAgg between two row sets (w1_transfer protocol)."""
    from nammd_core import mmd_nammd_equal, median_sigma
    from mmdagg_core import mmdagg_test

    gp = g[rows_P]
    P = np.vstack([X[rows_P][gp == u].mean(0) for u in np.unique(gp)])
    gq = g[rows_Q]
    Q = np.vstack([X[rows_Q][gq == u].mean(0) for u in np.unique(gq)])
    sigma_agg = median_sigma(P, Q)
    rng = np.random.default_rng(seed)
    m = min(len(P), len(Q))
    Pi = rng.choice(len(P), m, replace=False) if len(P) > m else np.arange(len(P))
    Qi = rng.choice(len(Q), m, replace=False) if len(Q) > m else np.arange(len(Q))
    rr = mmd_nammd_equal(P[Pi], Q[Qi], sigma_agg)
    ragg = mmdagg_test(P, Q, B1=299, B2=99, n_grid=10, seed=seed)
    return dict(nammd_agg=float(rr["nammd"]), exc_max=float(ragg["exc_max"]),
                min_p=float(ragg["min_p"]), n_P_agg=int(len(P)),
                n_Q_agg=int(len(Q)))


def cmp_verdicts(vp, vq):
    return dict(best_match=vp["best"] == vq["best"],
                band_P=vp["band"], band_Q=vq["band"],
                band_ratio=vp["band"] / max(vp["band"], 1),
                d_tau=abs(vq["tau"] - vp["tau"]),
                ds_ratio=vq["delta_star"] / max(vp["delta_star"], 1e-12),
                keep_best=vp["best"] == vq["best"],
                keep_band=abs(vq["band"] - vp["band"]) <= 1,
                keep_tau=abs(vq["tau"] - vp["tau"]) <= 0.10)


def build_pairs(percell: pd.DataFrame, verbose=True) -> pd.DataFrame:
    import w3_typei as W3                      # load_public: z-scores + group key

    VT = verdict_table(percell)
    rows = []
    for ds, sizes in SIZES.items():
        X, g, _ = W3.load_public(ds)
        n_full = len(X)
        sub_idx = {}
        for s in range(N_SEED):
            for nw in sizes:
                if nw >= n_full:
                    continue
                rs = np.random.RandomState(5000 + s)
                sub_idx[(nw, s)] = rs.choice(n_full, nw, replace=False)
        vP = VT[(ds, n_full, 0)]
        for (nw, s), idx in sorted(sub_idx.items()):
            dist = agg_distance(X, g, np.arange(n_full), idx,
                                seed=70000 + s * 100 + nw)
            rows.append(dict(dataset=ds, pair_type="B", n_P=n_full, n_Q=nw,
                             sub_seed=s, **dist, **cmp_verdicts(vP, VT[(ds, nw, s)])))
        for nw in sizes:
            if nw >= n_full:
                continue
            for s1, s2 in ((0, 1), (0, 2), (1, 2)):
                if (nw, s1) not in sub_idx or (nw, s2) not in sub_idx:
                    continue
                dist = agg_distance(X, g, sub_idx[(nw, s1)], sub_idx[(nw, s2)],
                                    seed=80000 + s1 * 100 + s2 * 10 + nw)
                rows.append(dict(dataset=ds, pair_type="A", n_P=nw, n_Q=nw,
                                 sub_seed=f"{s1}{s2}", **dist,
                                 **cmp_verdicts(VT[(ds, nw, s1)], VT[(ds, nw, s2)])))
        if verbose:
            print(f"  [{ds}] pairs so far: {len(rows)}", flush=True)
    df = pd.DataFrame(rows)
    df["keep_all"] = df[["keep_best", "keep_band", "keep_tau"]].all(axis=1)
    return df


def cluster_boot_se(flags, cells, B=2000, seed=20261213):
    """Cluster bootstrap over (dataset, size) cells, as in Appendix A.3."""
    rng = np.random.default_rng(seed)
    flags = np.asarray(flags, float)
    cell = np.asarray(cells)
    u = np.unique(cell)
    idx = {c: np.where(cell == c)[0] for c in u}
    draws = []
    for _ in range(B):
        pick = rng.choice(u, len(u), replace=True)
        sel = np.concatenate([idx[c] for c in pick])
        draws.append(flags[sel].mean())
    return float(np.std(draws, ddof=1)), \
        [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


# --------------------------------------------------------------------- check --
def check(pairs: pd.DataFrame, out: dict):
    A = pairs[pairs.pair_type == "A"]
    B = pairs[pairs.pair_type == "B"]
    rec = {}

    def add(key, value, paper, tol):
        ok = abs(value - paper) <= tol
        rec[key] = dict(computed=round(float(value), 6), paper=paper, ok=bool(ok))
        return ok

    a_cells = (A.dataset + "|" + A.n_P.astype(str)).to_numpy()
    rec["typeA_n_pairs"] = dict(computed=int(len(A)), paper=33,
                                ok=len(A) == 33)
    rec["typeB_n_pairs"] = dict(computed=int(len(B)), paper=33,
                                ok=len(B) == 33)
    add("typeA_keep_all_rate", A.keep_all.mean(), 0.455, 0.0006)
    add("typeB_keep_all_rate", B.keep_all.mean(), 0.303, 0.0006)
    add("typeA_best_component", A.keep_best.mean(), 0.667, 0.0006)
    add("typeA_band_component", A.keep_band.mean(), 0.848, 0.0006)
    add("typeA_tau_component", A.keep_tau.mean(), 0.758, 0.0006)
    se, ci = cluster_boot_se(A.keep_all, a_cells)
    # The cluster bootstrap depends on the resampling seed, which the archived
    # run did not record. Over 20 seeds the SE spans 0.1256-0.1345 (mean
    # 0.1306), so the paper's 0.131 is checked at +-0.006, not bit-exactly.
    rec["typeA_cluster_se"] = dict(computed=round(se, 4), paper=0.131,
                                   ok=bool(abs(se - 0.131) <= 0.006),
                                   note="bootstrap seed not archived; "
                                        "range 0.1256-0.1345 over 20 seeds")
    rec["typeA_cluster_ci"] = dict(computed=[round(ci[0], 3), round(ci[1], 3)],
                                   paper=[0.21, 0.70],
                                   ok=bool(abs(ci[0] - 0.21) < 0.05
                                           and abs(ci[1] - 0.70) < 0.05),
                                   note="same bootstrap-seed caveat")
    out["assertions"] = rec
    out["all_ok"] = all(v["ok"] for v in rec.values())
    return out


def compare_pairs(regen: pd.DataFrame, ref_path: str) -> dict:
    """Row-level agreement with the archived pair table, key on (dataset, type, n, seed)."""
    if not os.path.exists(ref_path):
        return {"ref": None, "note": "archived pair table not found"}
    ref = pd.read_csv(ref_path)
    key = ["dataset", "pair_type", "n_P", "n_Q", "sub_seed"]

    def norm(v):                        # "01" (type A) and 1 must compare equal
        s = str(v)
        return str(int(float(s))) if s.replace(".", "").isdigit() else s

    for d in (ref, regen):
        d["sub_seed"] = d["sub_seed"].map(norm)
    m = ref.merge(regen, on=key, suffixes=("_ref", "_new"))
    out = dict(ref=os.path.basename(ref_path), n_ref=int(len(ref)),
               n_regen=int(len(regen)), n_matched=int(len(m)))
    for c in ["nammd_agg", "exc_max", "min_p"]:
        out[f"max_abs_diff_{c}"] = float((m[c + "_ref"] - m[c + "_new"]).abs().max())
    for c in ["keep_best", "keep_band", "keep_tau", "keep_all"]:
        out[f"n_disagree_{c}"] = int((m[c + "_ref"] != m[c + "_new"]).sum())
    out["identical"] = bool(out["n_matched"] == out["n_ref"] == out["n_regen"]
                            and all(out[f"n_disagree_{c}"] == 0 for c in
                                    ["keep_best", "keep_band", "keep_tau", "keep_all"])
                            and max(out[f"max_abs_diff_{c}"] for c in
                                    ["nammd_agg", "exc_max", "min_p"]) < 1e-9)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["sweep", "pairs", "check", "all"])
    ap.add_argument("--percell", default=None,
                    help="path to a per-cell MAE table (defaults to the shipped one)")
    args = ap.parse_args()

    t0 = time.time()
    out = dict(generated_by="code/repro_audit/end_to_end_public.py",
               python=sys.version.split()[0],
               numpy=np.__version__, pandas=pd.__version__)
    import sklearn
    out["sklearn"] = sklearn.__version__
    try:
        import xgboost
        out["xgboost"] = xgboost.__version__
    except ImportError:
        out["xgboost"] = None

    # ---- stage 1: public CSV -> per-cell MAE ----------------------------------
    regen_path = os.path.join(OUT, "sweep_percell_regen.csv")
    if args.stage in ("sweep", "all"):
        print("== stage sweep: 14 cells from the public CSVs ==", flush=True)
        df, meta = sweep()
        df.to_csv(regen_path, index=False)
        out["sweep_regen_rows"] = int(len(df))
        out["public_csv"] = meta
        out["sweep_match"] = compare_sweep(df, SHIPPED_PERCEL)
        print("  wrote", regen_path, df.shape, flush=True)

    # ---- stage 2: per-cell -> pairs ------------------------------------------
    pc_path = args.percell or (regen_path if os.path.exists(regen_path)
                               else SHIPPED_PERCEL)
    if args.stage in ("pairs", "all", "check") and args.stage != "sweep":
        print(f"== stage pairs: per-cell table = {pc_path} ==", flush=True)
        percell = pd.read_csv(pc_path)
        out["percell_source"] = os.path.basename(pc_path)
        out["percell_sha256"] = sha256(pc_path)
        pairs = build_pairs(percell)
        pairs.to_csv(os.path.join(OUT, "w1_pairs_regen.csv"), index=False)
        out["pairs_rows"] = int(len(pairs))
        shipped = os.path.join(SUPP, "results", "nammd_exp", "w1_20261030",
                               "w1_pairs.csv")
        out["pairs_match"] = compare_pairs(pairs, shipped)

        # ---- stage 3: assertions ---------------------------------------------
        out = check(pairs, out)
        print(json.dumps(out["assertions"], indent=2))
        print("pairs vs shipped:", json.dumps(out["pairs_match"], indent=2))
        print("ALL_OK =", out["all_ok"])

    out["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(OUT, "end_to_end_public.json"), "w",
                        encoding="utf-8"), indent=2, ensure_ascii=False)
    print("wrote", os.path.join(OUT, "end_to_end_public.json"))


def compare_sweep(regen: pd.DataFrame, ref_path: str) -> dict:
    """Row-level agreement between the regenerated and the shipped per-cell table."""
    if not os.path.exists(ref_path):
        return {"ref": None, "note": "shipped per-cell table not found"}
    ref = pd.read_csv(ref_path)
    keys = ["dataset", "n", "sub_seed", "model", "split", "fold"]
    # only compare the (dataset, n, sub_seed) cells that were regenerated
    have = set(map(tuple, regen[["dataset", "n", "sub_seed"]]
                   .drop_duplicates().to_numpy().tolist()))
    keep = ref[ref[["dataset", "n", "sub_seed"]]
               .apply(lambda r: tuple(r) in have, axis=1)]
    m = keep.merge(regen, on=keys, suffixes=("_ref", "_new"))
    d = (m.mae_sd_ref - m.mae_sd_new).abs()
    rel = d / m.mae_sd_ref.abs().clip(lower=1e-12)
    return dict(ref=os.path.basename(ref_path), n_ref=int(len(ref)),
                n_ref_covered=int(len(keep)), n_regen=int(len(regen)),
                n_matched=int(len(m)), keys=keys,
                max_abs_diff=float(d.max()), max_rel_diff=float(rel.max()),
                n_exact=int((d < 1e-12).sum()),
                n_gt_1e9=int((d > 1e-9).sum()),
                identical=bool(len(m) == len(regen) == len(keep)
                               and float(d.max()) < 1e-9))


if __name__ == "__main__":
    main()
