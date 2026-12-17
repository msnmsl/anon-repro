# -*- coding: utf-8 -*-
"""Number ledger: recompute every headline number from the shipped result tables.

Each entry is (paper value, source file, selector, formula). The script prints a
pass/fail table and writes results/repro_audit/number_ledger.json. Nothing here
re-runs a model: it re-derives the reported statistic from the archived table,
which is the check a reviewer can perform in seconds.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.environ.get("REPO_ROOT", ".")  # project root, set when rerunning outside the package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _repro_paths as R                                        # noqa: E402

SUPP = R.ROOT
RES = os.path.join(SUPP, "results")
RA = os.path.join(RES, "repro_audit")
OUT = R.OUT
os.makedirs(OUT, exist_ok=True)

T_SUM = stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4)     # 3.71741
rows = []


def rec(claim, paper, computed, src, field, formula, nd=3):
    ok = bool(abs(computed - paper) <= 0.5 * 10 ** (-nd)) if paper is not None else None
    rows.append(dict(claim=claim, paper=paper,
                     computed=None if computed is None else round(float(computed), 6),
                     ok=ok, source=os.path.relpath(src, REPO).replace("\\", "/")
                     if os.path.exists(src) else src,
                     field=field, formula=formula))


def cluster_boot(flags, cells, B=4000, seed=20261213):
    rng = np.random.default_rng(seed)
    f = np.asarray(flags, float)
    c = np.asarray(cells)
    u = np.unique(c)
    idx = {k: np.where(c == k)[0] for k in u}
    d = [f[np.concatenate([idx[k] for k in rng.choice(u, len(u), replace=True)])].mean()
         for _ in range(B)]
    return float(np.std(d, ddof=1)), [float(np.percentile(d, 2.5)),
                                      float(np.percentile(d, 97.5))]


def main():
    # ---------------------------------------------------------------- floor --
    pairs_path = os.path.join(RA.replace("repro_audit", "nammd_exp/w1_20261030"),
                              "w1_pairs.csv")
    if not os.path.exists(pairs_path):
        pairs_path = os.path.join(REPO, "output_nammd_exp", "w1_20261030",
                                  "w1_pairs.csv")
    p = pd.read_csv(pairs_path)
    A, B = p[p.pair_type == "A"], p[p.pair_type == "B"]
    rec("public floor, composite keep", 0.455, A.keep_all.mean(), pairs_path,
        "pair_type=='A' . keep_all (mean)", "15/33", 3)
    rec("  A pair count", 33.0, float(len(A)), pairs_path, "rows", "n", 0)
    rec("  A best component", 0.667, A.keep_best.mean(), pairs_path, "keep_best", "22/33", 3)
    rec("  A band component", 0.848, A.keep_band.mean(), pairs_path, "keep_band", "28/33", 3)
    rec("  A tau component", 0.758, A.keep_tau.mean(), pairs_path, "keep_tau", "25/33", 3)
    se, ci = cluster_boot(A.keep_all, (A.dataset + "|" + A.n_P.astype(str)).to_numpy())
    rec("  A cluster-bootstrap SE", 0.131, se, pairs_path,
        "cells = dataset x size", "sd of cluster-resampled mean", 2)
    rows[-1]["note"] = f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}] (paper [0.21, 0.70])"
    rec("pooled subsample retention (type B)", 0.303, B.keep_all.mean(), pairs_path,
        "pair_type=='B' . keep_all (mean)", "10/33", 3)

    # ------------------------------------------------------- industrial slag --
    slug = os.path.join(RES, "nammd_exp", "slag_domain_20261030",
                        "e3_slag_sweep_pairs.csv")
    s = pd.read_csv(slug)
    rec("slag full-vs-subsample keep_all", 0.917, s.keep_all.mean(), slug,
        "keep_all (mean)", "11/12", 3)
    nb = json.load(open(os.path.join(RA, "slag_null.json"), encoding="utf-8"))
    rec("slag same-size null keep_all", 1.000, nb["empirical"]["joint"],
        os.path.join(RA, "slag_null.json"), "empirical.joint", "12/12", 3)

    # -------------------------------------------------------- design effect --
    e1 = pd.read_csv(os.path.join(RES, "e1_real.csv"))
    zero = ["wine_red", "diabetes"]
    rec("Spearman DEFF vs observed size, 9 pts", 0.899,
        stats.spearmanr(e1.DEFF, e1.observed_size).statistic,
        os.path.join(RES, "e1_real.csv"), "DEFF, observed_size", "spearmanr", 3)
    rec("  without the two zero-controls, 7 pts", 0.847,
        stats.spearmanr(e1[~e1.dataset.isin(zero)].DEFF,
                        e1[~e1.dataset.isin(zero)].observed_size).statistic,
        os.path.join(RES, "e1_real.csv"), "drop wine_red, diabetes", "spearmanr", 3)
    rec("  without wine_red, 8 pts", 0.892,
        stats.spearmanr(e1[e1.dataset != "wine_red"].DEFF,
                        e1[e1.dataset != "wine_red"].observed_size).statistic,
        os.path.join(RES, "e1_real.csv"), "drop wine_red", "spearmanr", 3)
    six = e1[~e1.dataset.isin(["wine_red", "diabetes", "yacht"])]
    rec("  without wine_red and both controls, 6 pts", 0.754,
        stats.spearmanr(six.DEFF, six.observed_size).statistic,
        os.path.join(RES, "e1_real.csv"), "drop wine_red, diabetes, yacht",
        "spearmanr", 3)

    # ------------------------------------------------------------ gate layer --
    e3 = pd.read_csv(os.path.join(RES, "e3_real.csv"))
    rg = e3[e3.setting == "random_grouped"].set_index("alpha")
    for a, want in ((0.05, 0.012), (0.10, 0.053), (0.20, 0.153)):
        rec(f"retention at alpha={a}", want, rg.loc[a, "retention_mean"],
            os.path.join(RES, "e3_real.csv"),
            f"setting=='random_grouped' & alpha=={a} . retention_mean", "", 3)
    for a, want in ((0.05, 0.955), (0.10, 0.874), (0.20, 0.783)):
        rec(f"source-level coverage at alpha={a}", want, rg.loc[a, "coverage_mean"],
            os.path.join(RES, "e3_real.csv"),
            f"setting=='random_grouped' & alpha=={a} . coverage_mean", "", 3)
    cuf = rg.loc[0.10, "false_reuse_mean"] / rg.loc[0.10, "retention_mean"]
    rec("CUF = Pr(unsafe|pass) at alpha=0.10", 0.289, cuf,
        os.path.join(RES, "e3_real.csv"),
        "false_reuse_mean / retention_mean @ alpha=0.10",
        "0.0153 / 0.0529 = 0.289", 3)

    # ------------------------------------------------------- LOSO recalibration --
    loso = e3[(e3.setting == "leave_one_source_out") & (e3.alpha == 0.10)]
    # "eligible" = a source with at least one safe pair; the four slag windows
    # have safe_frac 0 and are therefore outside the weighted mean (App. p3-recal)
    elig = loso[loso.safe_frac_mean > 0]
    w = elig.n_test.to_numpy(float)
    wmean = float((elig.coverage_mean.to_numpy() * w).sum() / w.sum())
    rec("LOSO n_test-weighted mean coverage, alpha=0.10", 0.927, wmean,
        os.path.join(RES, "e3_real.csv"),
        "alpha==0.10 & setting=='leave_one_source_out' & safe_frac_mean>0 . coverage_mean",
        "sum(n*coverage)/sum(n) over the five eligible sources", 3)
    rows[-1]["note"] = (f"{len(elig)} eligible sources, n_test={list(elig.n_test.astype(int))} "
                        f"(W={int(w.sum())}), coverage="
                        f"{[round(v, 5) for v in elig.coverage_mean]}")

    # ------------------------------------------------- Nadeau-Bengio correction --
    nbj = json.load(open(os.path.join(RA, "nb_correction_sensitivity.json"),
                         encoding="utf-8"))
    rec("NB-corrected public floor", 0.485, nbj["public_floor"]["nb_exact"]["point"],
        os.path.join(RA, "nb_correction_sensitivity.json"),
        "public_floor.nb_exact.point", "16/33", 3)
    rec("  NB corrected kept count", 16.0,
        float(nbj["public_floor"]["nb_exact"]["n_kept"]),
        os.path.join(RA, "nb_correction_sensitivity.json"),
        "public_floor.nb_exact.n_kept", "", 0)

    # ------------------------------------------------------------ tolerance --
    # Delta* for the production domain: bands_paired.csv (viscosity row) carries
    # med_sd_d in Delta-MAE units (0.09886) and delta_ln in log-viscosity units
    # (0.0656 x T / sqrt(5) = 0.10914). Both are reproduced below.
    bp_path = os.path.join(RES, "nammd_exp", "bands_paired.csv")
    bp = pd.read_csv(bp_path).set_index("dataset")
    vis = bp.loc["viscosity"]
    rec("deployment tolerance Delta* (log units)", 0.109, float(vis.delta_ln),
        bp_path, "dataset=='viscosity' . delta_ln", "T*0.0656/sqrt(5)", 3)
    rec("Delta* in Delta-MAE units", 0.164, float(vis.delta), bp_path,
        "dataset=='viscosity' . delta", "T*0.09886/sqrt(5)", 3)
    rec("NB-corrected Delta*", 0.164, 1.5 * float(vis.delta_ln),
        bp_path, "1.5 * delta_ln", "nb_se_factor = 1.5", 3)

    # cross-check the per-cell Delta* against every public sweep cell
    sp_path = os.path.join(RES, "nammd_exp", "w1_20261030", "sweep_paired.csv")
    sp = pd.read_csv(sp_path)
    dmax = float((sp.delta - T_SUM * sp.med_sd_d / np.sqrt(5)).abs().max())
    rows.append(dict(claim="  per-cell Delta* recomputation (14 cells)", paper=None,
                     computed=round(dmax, 12), ok=bool(dmax < 1e-9),
                     source=os.path.relpath(sp_path, REPO).replace("\\", "/"),
                     field="delta vs T*med_sd_d/sqrt(5)",
                     formula="max abs difference", note=None))
    # and the k=5 rows of bands_paired.csv, same rule (iron_silicon uses a
    # different replicate count, so its Delta* is not on this scale)
    bpj = pd.read_csv(bp_path)
    k5 = bpj[bpj.n_repl == 5]
    dm = float((k5.delta.dropna() - T_SUM * k5.med_sd_d / np.sqrt(5)).abs().max())
    rows.append(dict(claim=f"  bands_paired.csv Delta* rescaling ({len(k5)} k=5 rows)",
                     paper=None, computed=round(dm, 12), ok=bool(dm < 1e-9),
                     source=os.path.relpath(bp_path, REPO).replace("\\", "/"),
                     field="delta vs T*med_sd_d/sqrt(5)",
                     formula="max abs difference", note=None))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "number_ledger.csv"), index=False)
    json.dump(rows, open(os.path.join(OUT, "number_ledger.json"), "w",
                         encoding="utf-8"), indent=2, ensure_ascii=False)
    print(df.to_string(index=False, max_colwidth=54))
    n_ok = int(df.ok.sum())
    print(f"\n{n_ok}/{len(df)} ledger entries reproduce the paper value")
    print("ALL_OK =", bool(df.ok.all()))


if __name__ == "__main__":
    main()
