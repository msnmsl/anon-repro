# -*- coding: utf-8 -*-
"""Expansion-4 sweep + type-A/B pairs, isolated from shipped scripts.

No shipped file is modified: this driver imports the audited functions and
overrides only module-level configuration (data dir, SIZES, w3 data path).
All outputs go to results/repro_audit/expansion4/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

SUPP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BASE = os.path.join(SUPP, "results", "repro_audit", "expansion4")
CLEAN = os.path.join(BASE, "data")
CODE = os.path.join(SUPP, "code", "repro_audit")
W3DIR = os.path.join(SUPP, "code", "nammd_exp", "w3")
SHIPPED = os.path.join(SUPP, "results")
sys.path.insert(0, CODE)
sys.path.insert(0, W3DIR)

import sweep_regen as SR                                      # noqa: E402
import end_to_end_public as E                                 # noqa: E402
import w3_typei as W3                                         # noqa: E402

# absolute n-ladders: no dataset is asked for n > n_full
SIZES_EXPANDED = {
    "concrete": [80, 150, 300, 600, 1030],
    "airfoil": [80, 150, 300, 600, 1503],
    "diabetes": [80, 150, 300, 442],
    "energy": [80, 150, 300, 600, 768],
    "wine_red": [80, 150, 300, 600, 1599],
    "realestate": [80, 150, 300, 414],
    "yacht": [80, 150, 300, 308],
}
SR.DATA = CLEAN
SR.SIZES = SIZES_EXPANDED
E.SIZES = SIZES_EXPANDED
W3._data_path = lambda name: os.path.join(CLEAN, name + ".csv")

# realestate: after dropping "No", X1 transaction date is column 0 (the
# intended repeat axis in the original group-key comment). All other loaders
# are left byte-identical to the shipped w3_typei.load_public.
_ORIG_LOAD_PUBLIC = W3.load_public


def _load_public_clean(name):
    if name == "realestate":
        df = pd.read_csv(os.path.join(CLEAN, name + ".csv"))
        y = df["target"].to_numpy(float)
        X = df.drop(columns=["target"]).to_numpy(float)
        key = df.iloc[:, 0].astype(str)          # X1 transaction date
        return W3.zscore(X), key.to_numpy(), name
    return _ORIG_LOAD_PUBLIC(name)


W3.load_public = _load_public_clean


def stage_sweep():
    t0 = time.time()
    df, meta = SR.sweep()
    df.to_csv(os.path.join(BASE, "sweep_percell_expanded.csv"), index=False)
    json.dump({"sizes": SIZES_EXPANDED, "meta": meta,
               "elapsed_s": round(time.time() - t0, 1)},
              open(os.path.join(BASE, "sweep_expanded_meta.json"), "w",
                   encoding="utf-8"), indent=2, ensure_ascii=False)
    print("wrote sweep_percell_expanded.csv", df.shape,
          "elapsed_s", round(time.time() - t0, 1), flush=True)
    # exactness check on the three archived datasets
    ref = pd.read_csv(os.path.join(SHIPPED, "nammd_exp", "w1_20261030",
                                   "sweep_percell.csv"))
    keys = ["dataset", "n", "sub_seed", "model", "split", "fold"]
    old = ["concrete", "airfoil", "diabetes"]
    m = ref[ref.dataset.isin(old)].merge(df[df.dataset.isin(old)],
                                        on=keys, suffixes=("_ref", "_new"))
    d = (m.mae_sd_ref - m.mae_sd_new).abs()
    print("[exactness] archived 3 datasets:", len(m), "rows matched;",
          "max_abs_diff", float(d.max()), flush=True)


def stage_pairs():
    t0 = time.time()
    pc = pd.read_csv(os.path.join(BASE, "sweep_percell_expanded.csv"))
    pairs = E.build_pairs(pc)
    pairs.to_csv(os.path.join(BASE, "w1_pairs_expanded.csv"), index=False)
    print("wrote w1_pairs_expanded.csv", pairs.shape,
          "elapsed_s", round(time.time() - t0, 1), flush=True)
    # exactness check on the archived type-A/type-B rows
    ref = pd.read_csv(os.path.join(SHIPPED, "nammd_exp", "w1_20261030",
                                   "w1_pairs.csv"))
    key = ["dataset", "pair_type", "n_P", "n_Q", "sub_seed"]

    def norm(v):
        s = str(v)
        return str(int(float(s))) if s.replace(".", "").isdigit() else s

    for x in (ref, pairs):
        x["sub_seed"] = x["sub_seed"].map(norm)
    m = ref.merge(pairs, on=key, suffixes=("_ref", "_new"))
    dd = {c: int((m[c + "_ref"] != m[c + "_new"]).sum())
          for c in ["keep_best", "keep_band", "keep_tau", "keep_all"]}
    print("[exactness] archived pairs:", len(ref), "rows;", len(m),
          "matched; flag disagreements", dd, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sweep", "pairs"], required=True)
    args = ap.parse_args()
    (stage_sweep if args.stage == "sweep" else stage_pairs)()
