# -*- coding: utf-8 -*-
"""Step 3-4 of expansion 4: pair audit, domain heterogeneity, two-level
cluster bootstrap, and an explicit ranking-disagreement verdict per dataset.

All numbers are recomputed from the two expanded CSVs; nothing is hard-coded
except the bootstrap B and seed specified by the review assignment.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

SUPP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BASE = os.path.join(SUPP, "results", "repro_audit", "expansion4")
SHIPPED = os.path.join(SUPP, "results", "nammd_exp", "w1_20261030")
B = 20000
SEED = 20261213
DATASETS = ["concrete", "airfoil", "diabetes", "energy", "realestate", "wine_red", "yacht"]
OLD = ["concrete", "airfoil", "diabetes"]
NEW = ["energy", "realestate", "wine_red", "yacht"]


def boot_dataset(flags, ds, B=B, seed=SEED):
    """Resample the 7 datasets (top-level independent units)."""
    rng = np.random.default_rng(seed)
    f = np.asarray(flags, float)
    d = np.asarray(ds)
    u = np.unique(d)
    idx = {c: np.where(d == c)[0] for c in u}
    draws = np.empty(B)
    for b in range(B):
        pick = rng.choice(u, len(u), replace=True)
        sel = np.concatenate([idx[c] for c in pick])
        draws[b] = f[sel].mean()
    return dict(n_clusters=len(u), se=float(draws.std(ddof=1)),
                ci=[float(np.percentile(draws, 2.5)),
                    float(np.percentile(draws, 97.5))],
                point=float(f.mean()), n_pairs=int(len(f)))


def boot_cluster(flags, cluster, B=B, seed=SEED):
    """Generic cluster bootstrap over arbitrary cluster labels."""
    rng = np.random.default_rng(seed)
    f = np.asarray(flags, float)
    c = np.asarray(cluster)
    u = np.unique(c)
    idx = {x: np.where(c == x)[0] for x in u}
    draws = np.empty(B)
    for b in range(B):
        pick = rng.choice(u, len(u), replace=True)
        sel = np.concatenate([idx[x] for x in pick])
        draws[b] = f[sel].mean()
    return dict(n_clusters=len(u), se=float(draws.std(ddof=1)),
                ci=[float(np.percentile(draws, 2.5)),
                    float(np.percentile(draws, 97.5))],
                point=float(f.mean()), n_pairs=int(len(f)))


def boot_dataset_subseed(pairs, B=B, seed=SEED):
    """Crossed (dataset x sub-seed) bootstrap: 7 x 3 = 21 clusters.

    Each type-A pair (s1,s2) contributes one observation to (dataset,s1) and
    one to (dataset,s2), so all 21 clusters are non-empty and the full-sample
    mean is exactly the pooled pair-level keep_all rate.
    """
    sub = pairs[pairs.pair_type == "A"].copy()
    sub["sub_seed"] = sub["sub_seed"].astype(str).str.zfill(2)
    rows = []
    for r in sub.itertuples(index=False):
        for s in (str(r.sub_seed)[0], str(r.sub_seed)[1]):
            rows.append((r.dataset, int(s), bool(r.keep_all)))
    x = pd.DataFrame(rows, columns=["dataset", "sub_seed", "keep_all"])
    assert x.groupby(["dataset", "sub_seed"]).size().shape[0] == 21
    lab = (x.dataset + "|" + x.sub_seed.astype(str)).to_numpy()
    out = boot_cluster(x.keep_all.to_numpy(), lab, B=B, seed=seed)
    out["n_expanded_observations"] = int(len(x))
    out["semantic"] = "each pair appears once under each of its two sub-seeds"
    return out


def main():
    pc = pd.read_csv(os.path.join(BASE, "sweep_percell_expanded.csv"))
    pr = pd.read_csv(os.path.join(BASE, "w1_pairs_expanded.csv"),
                     dtype={"sub_seed": str})
    A = pr[pr.pair_type == "A"].copy()
    A["sub_seed"] = A["sub_seed"].astype(str).str.zfill(2)
    out = dict(B=B, seed=SEED,
               sample_construction_log=[
                   dict(step="raw CSVs (7)", n=sum(len(pd.read_csv(
                       os.path.join(BASE, "data", d + ".csv"))) for d in DATASETS)),
                   dict(step="dataset-size cells", n=len(pc.groupby(["dataset", "n"]))),
                   dict(step="dataset-size-subseed cells", n=len(pc.groupby(
                       ["dataset", "n", "sub_seed"]))),
                   dict(step="per-cell MAE rows", n=len(pc)),
                   dict(step="pairs rows (type A + type B)", n=len(pr)),
                   dict(step="type-A pairs", n=len(A)),
               ])

    # ---- pair counts and per-domain keep rates ------------------------------
    per_ds = []
    for d in DATASETS:
        a = A[A.dataset == d]
        b = pr[(pr.pair_type == "B") & (pr.dataset == d)]
        per_ds.append(dict(dataset=d, status="new" if d in NEW else "archived",
                           n_A=int(len(a)), keep_A=int(a.keep_all.sum()),
                           keep_all_rate=float(a.keep_all.mean()),
                           keep_best=float(a.keep_best.mean()),
                           keep_band=float(a.keep_band.mean()),
                           keep_tau=float(a.keep_tau.mean()),
                           n_B=int(len(b)),
                           n_cells=int(a.groupby("n_P").ngroups)))
    out["per_dataset"] = per_ds
    out["pooled_A"] = dict(n=len(A), kept=int(A.keep_all.sum()),
                           rate=float(A.keep_all.mean()),
                           keep_best=float(A.keep_best.mean()),
                           keep_band=float(A.keep_band.mean()),
                           keep_tau=float(A.keep_tau.mean()))
    rates = np.array([r["keep_all_rate"] for r in per_ds])
    out["domain_heterogeneity"] = dict(
        min=float(rates.min()), max=float(rates.max()),
        range=float(rates.max() - rates.min()), sd=float(rates.std(ddof=1)),
        n_zero=int((rates == 0).sum()), n_one=int((rates == 1).sum()))

    # ---- bootstrap layers --------------------------------------------------
    out["bootstrap"] = {}
    out["bootstrap"]["dataset_7"] = boot_dataset(
        A.keep_all.to_numpy(), A.dataset.to_numpy())
    out["bootstrap"]["dataset_subseed_21"] = boot_dataset_subseed(pr)
    a_cells = (A.dataset + "|" + A.n_P.astype(str)).to_numpy()
    out["bootstrap"]["cell_25"] = boot_cluster(A.keep_all.to_numpy(), a_cells)
    # archived 11-cell scope: only the three original datasets
    old = A[A.dataset.isin(OLD)]
    out["bootstrap"]["cell_11_recomputed"] = boot_cluster(
        old.keep_all.to_numpy(),
        (old.dataset + "|" + old.n_P.astype(str)).to_numpy())
    out["bootstrap"]["dataset_3_recomputed"] = boot_dataset(
        old.keep_all.to_numpy(), old.dataset.to_numpy())
    out["bootstrap"]["archived_reference"] = dict(
        se=0.131, ci=[0.21, 0.70], rate=0.455, n_pairs=33, n_cells=11)

    # ---- ranking-disagreement verdict -------------------------------------
    winner_rows = []
    for d in DATASETS:
        sub = pc[pc.dataset == d]
        # best model per (n, sub_seed) from fold-level MAE, same rule as
        # end_to_end_public.verdict_from_percell
        best = (sub.groupby(["n", "sub_seed", "model"]).mae_sd.mean()
                .groupby(level=[0, 1]).idxmin())
        winners = sorted(set(w[2] for w in best))
        a = A[A.dataset == d]
        winner_rows.append(dict(
            dataset=d, n_cells=int(len(best)),
            distinct_winners=len(winners), winners=winners,
            winner_counts={w: int(sum(1 for x in best if x[2] == w))
                           for w in winners},
            typeA_keep_best=float(a.keep_best.mean()),
            typeA_keep_best_n=int(a.keep_best.sum()),
            typeA_n=int(len(a)),
            verdict=("ranking disagreement" if len(winners) > 1
                     else "single model dominates (no ranking information)")))
    out["ranking_disagreement"] = winner_rows

    # ---- row-level pair/cell audit ----------------------------------------
    audit = {}
    for d in DATASETS:
        sub = pr[(pr.pair_type == "A") & (pr.dataset == d)]
        cnt = sub.groupby(["n_P", "sub_seed"]).size()
        per_n = sub.groupby("n_P").size()
        audit[d] = dict(pairs=int(len(sub)),
                        pairs_per_cell=sorted(set(cnt.tolist())),
                        pairs_per_n=sorted(set(per_n.tolist())),
                        n_values=sorted(int(x) for x in per_n.index),
                        n_cells=int(len(cnt)),
                        sub_seeds=sorted(sub.sub_seed.unique().tolist()),
                        all_flag_consistent=bool(
                            (sub.keep_all ==
                             (sub.keep_best & sub.keep_band & sub.keep_tau)).all()))
    out["pair_audit"] = audit

    with open(os.path.join(BASE, "stats_expanded.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("PER-DATASET")
    for r in per_ds:
        print(f"  {r['dataset']:11s} {r['status']:8s} "
              f"{r['keep_A']:2d}/{r['n_A']:2d} = {r['keep_all_rate']:.4f}")
    print("POOLED", out["pooled_A"])
    for k, v in out["bootstrap"].items():
        if isinstance(v, dict) and "n_clusters" in v:
            print(f"BOOT {k:22s} clusters={v['n_clusters']:2d} "
                  f"n={v['n_pairs']:2d} se={v['se']:.4f} "
                  f"ci=[{v['ci'][0]:.3f},{v['ci'][1]:.3f}]")
    for r in winner_rows:
        print(f"RANK {r['dataset']:11s} winners={r['distinct_winners']} "
              f"{r['winner_counts']} -> {r['verdict']}")
    print("wrote", os.path.join(BASE, "stats_expanded.json"))


if __name__ == "__main__":
    main()
