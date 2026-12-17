# -*- coding: utf-8 -*-
"""Contract checks for the expansion-4 artifacts:
 - per-cell row counts and model completeness
 - pair counts per dataset and per n
 - every pair's verdict fields recomputed from the per-cell table
 - archived shipped results untouched (sha256)
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

SUPP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BASE = os.path.join(SUPP, "results", "repro_audit", "expansion4")
SHIPPED = os.path.join(SUPP, "results", "nammd_exp", "w1_20261030")
ARCHIVED = [
    os.path.join(SHIPPED, "w1_pairs.csv"),
    os.path.join(SHIPPED, "sweep_percell.csv"),
    os.path.join(SUPP, "results", "repro_audit", "nb_public_cell_tstats.csv"),
]
SIZES = {
    "concrete": [80, 150, 300, 600, 1030], "airfoil": [80, 150, 300, 600, 1503],
    "diabetes": [80, 150, 300, 442], "energy": [80, 150, 300, 600, 768],
    "wine_red": [80, 150, 300, 600, 1599], "realestate": [80, 150, 300, 414],
    "yacht": [80, 150, 300, 308],
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    import sys
    sys.path.insert(0, os.path.join(SUPP, "code", "repro_audit"))
    import end_to_end_public as E

    pc = pd.read_csv(os.path.join(BASE, "sweep_percell_expanded.csv"))
    pr = pd.read_csv(os.path.join(BASE, "w1_pairs_expanded.csv"),
                     dtype={"sub_seed": str})
    VT = E.verdict_table(pc)
    out = {"percell": {}, "pairs": {}, "archived": {}, "contract": {}}

    # shape / dtype / missing / duplicate-key / balance contracts
    out["contract"] = dict(
        percell_shape=list(pc.shape), pairs_shape=list(pr.shape),
        percell_missing=int(pc.isna().sum().sum()),
        pairs_missing=int(pr.isna().sum().sum()),
        percell_dup_keys=int(pc.duplicated(
            ["dataset", "n", "sub_seed", "model", "split", "fold"]).sum()),
        pairs_dup_keys=int(pr.duplicated(
            ["dataset", "pair_type", "n_P", "n_Q", "sub_seed"]).sum()),
        n_dataset_size_cells=int(pc.groupby(["dataset", "n"]).ngroups),
        rows_per_cell=sorted(set(pc.groupby(
            ["dataset", "n", "sub_seed"]).size().tolist())),
        models_per_cell=sorted(set(pc.groupby(
            ["dataset", "n", "sub_seed"]).model.nunique().tolist())),
        datasets=sorted(pc.dataset.unique().tolist()),
    )

    for ds, sizes in SIZES.items():
        sub = pc[pc.dataset == ds]
        out["percell"][ds] = dict(n_full=len(pd.read_csv(
            os.path.join(BASE, "data", ds + ".csv"))),
            sizes=sizes,
            rows=int(len(sub)),
            rows_per_cell=sorted(set(sub.groupby(
                ["n", "sub_seed"]).size().tolist())))
        a = pr[(pr.dataset == ds) & (pr.pair_type == "A")]
        b = pr[(pr.dataset == ds) & (pr.pair_type == "B")]
        out["pairs"][ds] = dict(
            n_A=int(len(a)), n_B=int(len(b)),
            A_per_n={str(int(n)): int(c) for n, c in a.groupby("n_P").size().items()},
            B_expected=int(3 * (len(sizes) - 1)),
            A_expected=int(3 * (len(sizes) - 1)),
            flag_and_ok=bool((a.keep_all ==
                              (a.keep_best & a.keep_band & a.keep_tau)).all()))

    # recompute every type-A pair's verdict fields straight from per-cell MAE
    bad = []
    for r in pr[pr.pair_type == "A"].itertuples(index=False):
        ds, nw = r.dataset, int(r.n_P)
        s1, s2 = int(str(r.sub_seed)[0]), int(str(r.sub_seed)[1])
        v1, v2 = VT[(ds, nw, s1)], VT[(ds, nw, s2)]
        checks = dict(best_match=(bool(r.best_match) == (v1["best"] == v2["best"])),
                      band_P=(int(r.band_P) == v1["band"]),
                      band_Q=(int(r.band_Q) == v2["band"]),
                      d_tau=abs(float(r.d_tau) - abs(v2["tau"] - v1["tau"])) < 1e-9,
                      ds_ratio=abs(float(r.ds_ratio)
                                   - v2["delta_star"] / max(v1["delta_star"], 1e-12)) < 1e-8)
        if not all(checks.values()):
            bad.append(dict(dataset=ds, n=nw, sub_seed=r.sub_seed, **checks))
    out["pair_verdict_recompute"] = dict(n_checked=int(len(
        pr[pr.pair_type == "A"])), n_mismatch=len(bad), examples=bad[:5])

    # recompute type-B against the full-cell verdict
    badb = []
    for r in pr[pr.pair_type == "B"].itertuples(index=False):
        ds, nw, s = r.dataset, int(r.n_Q), int(r.sub_seed)
        vP, vQ = VT[(ds, int(r.n_P), 0)], VT[(ds, nw, s)]
        if not (int(r.band_P) == vP["band"] and int(r.band_Q) == vQ["band"]
                and bool(r.best_match) == (vP["best"] == vQ["best"])):
            badb.append((ds, nw, s))
    out["typeB_verdict_recompute"] = dict(n_checked=int(len(
        pr[pr.pair_type == "B"])), n_mismatch=len(badb), examples=badb[:5])

    for p in ARCHIVED:
        out["archived"][os.path.basename(p)] = dict(
            sha256=sha256(p), bytes=os.path.getsize(p),
            mtime_utc=__import__("datetime").datetime.utcfromtimestamp(
                os.path.getmtime(p)).isoformat() + "Z")
    for f in ["sweep_percell_expanded.csv", "w1_pairs_expanded.csv",
              "stats_expanded.json"]:
        p = os.path.join(BASE, f)
        out["archived"]["NEW:" + f] = dict(sha256=sha256(p), bytes=os.path.getsize(p))

    with open(os.path.join(BASE, "verify_expanded.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({"contract": out["contract"],
                      "pairs": out["pairs"],
                      "A_verdict_mismatch": out["pair_verdict_recompute"]["n_mismatch"],
                      "B_verdict_mismatch": out["typeB_verdict_recompute"]["n_mismatch"],
                      "archived": out["archived"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
