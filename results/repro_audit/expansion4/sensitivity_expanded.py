# -*- coding: utf-8 -*-
"""Honesty sensitivity: seed stability of the two bootstrap layers and the
keep_all rate restricted to datasets that actually exhibit model-ranking
disagreement (i.e. that can inform verdict stability at all).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

SUPP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BASE = os.path.join(SUPP, "results", "repro_audit", "expansion4")
B, SEED = 20000, 20261213


def boot(f, c, rng, B):
    f = np.asarray(f, float)
    c = np.asarray(c)
    u = np.unique(c)
    idx = {x: np.where(c == x)[0] for x in u}
    draws = np.empty(B)
    for b in range(B):
        pick = rng.choice(u, len(u), replace=True)
        sel = np.concatenate([idx[x] for x in pick])
        draws[b] = f[sel].mean()
    return float(draws.std(ddof=1)), [float(np.percentile(draws, 2.5)),
                                      float(np.percentile(draws, 97.5))]


def main():
    pr = pd.read_csv(os.path.join(BASE, "w1_pairs_expanded.csv"),
                     dtype={"sub_seed": str})
    st = json.load(open(os.path.join(BASE, "stats_expanded.json"), encoding="utf-8"))
    A = pr[pr.pair_type == "A"].copy()
    A["sub_seed"] = A["sub_seed"].astype(str).str.zfill(2)
    out = {}

    # 20-seed sensitivity for the two headline layers
    for name in ["dataset_7", "dataset_subseed_21"]:
        ses, los, his = [], [], []
        for s in range(SEED, SEED + 20):
            if name == "dataset_7":
                se, ci = boot(A.keep_all, A.dataset, np.random.default_rng(s), B)
            else:
                rows = []
                for r in A.itertuples(index=False):
                    for x in (r.sub_seed[0], r.sub_seed[1]):
                        rows.append((r.dataset, int(x), bool(r.keep_all)))
                x = pd.DataFrame(rows, columns=["dataset", "sub_seed", "keep"])
                se, ci = boot(x.keep, x.dataset + "|" + x.sub_seed.astype(str),
                              np.random.default_rng(s), B)
            ses.append(se); los.append(ci[0]); his.append(ci[1])
        out[name] = dict(se_min=min(ses), se_max=max(ses),
                         se_mean=float(np.mean(ses)),
                         ci_lo_min=min(los), ci_lo_max=max(los),
                         ci_hi_min=min(his), ci_hi_max=max(his),
                         n_seeds=20, B=B)

    # informative-only scope: exclude energy and yacht (single winner in every cell)
    informative = [r["dataset"] for r in st["ranking_disagreement"]
                   if r["distinct_winners"] > 1]
    I = A[A.dataset.isin(informative)]
    se, ci = boot(I.keep_all, I.dataset, np.random.default_rng(SEED), B)
    out["informative_only"] = dict(
        datasets=informative, n=int(len(I)), kept=int(I.keep_all.sum()),
        rate=float(I.keep_all.mean()), se=se, ci=ci,
        cell_se=boot(I.keep_all,
                     I.dataset + "|" + I.n_P.astype(str),
                     np.random.default_rng(SEED), B))

    with open(os.path.join(BASE, "sensitivity_expanded.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
