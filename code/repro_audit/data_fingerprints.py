# -*- coding: utf-8 -*-
"""Data fingerprint table for the reproducibility package.

Emits, for every input and every shipped result table: rows, columns, sha256,
and the provenance URL (public) or a "not redistributed" note (industrial).
For the image-derived matrices it also emits per-column summary statistics so a
reader can compare a re-extraction against the shipped numbers without ever
seeing an original image.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.environ.get("REPO_ROOT", ".")  # project root, set when rerunning outside the package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _repro_paths as R                                        # noqa: E402

SUPP = R.ROOT
PUB = R.public_csv_dir()
OUT = R.OUT
os.makedirs(OUT, exist_ok=True)

PUBLIC_URL = {
    "airfoil": "https://archive.ics.uci.edu/dataset/291/airfoil+self+noise",
    "concrete": "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength",
    "diabetes": "https://www.openml.org/d/267 (sklearn.datasets.load_diabetes)",
    "energy": "https://archive.ics.uci.edu/dataset/242/energy+efficiency",
    "realestate": "https://www.openml.org/d/41216 (real estate valuation)",
    "wine_red": "https://archive.ics.uci.edu/dataset/186/wine+quality",
    "yacht": "https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_row(path, provenance):
    df = pd.read_csv(path)
    return dict(file=os.path.relpath(path, REPO).replace("\\", "/"),
                rows=int(df.shape[0]), cols=int(df.shape[1]),
                sha256=sha256(path), provenance=provenance)


def npz_row(path, provenance, max_cols_report=8):
    z = np.load(path, allow_pickle=False)
    rec = dict(file=os.path.relpath(path, REPO).replace("\\", "/"),
               sha256=sha256(path), provenance=provenance, arrays={})
    for k in z.files:
        a = z[k]
        d = dict(shape=list(a.shape), dtype=str(a.dtype))
        if a.ndim == 2 and a.dtype.kind == "f":
            d["col_min"] = [round(float(v), 6) for v in a.min(0)[:max_cols_report]]
            d["col_max"] = [round(float(v), 6) for v in a.max(0)[:max_cols_report]]
            d["col_mean"] = [round(float(v), 6) for v in a.mean(0)[:max_cols_report]]
            d["per_column_stats_csv"] = None
        rec["arrays"][k] = d
    return rec


def main():
    rows = []

    # ---- 1. public raw CSVs --------------------------------------------------
    # shipped inside the supplement, so a reviewer needs no external download
    pub = os.path.join(SUPP, "code", "nammd_exp", "w3", "data")
    if not os.path.isdir(pub):
        pub = PUB
    for name, url in PUBLIC_URL.items():
        p = os.path.join(pub, name + ".csv")
        if os.path.exists(p):
            rows.append(csv_row(p, url))

    # ---- 2. industrial slag: derived per-cell MAE table (redistributable) -----
    slag_pc = os.path.join(SUPP, "results", "nammd_exp", "slag_domain_20261030",
                           "slag_percell.csv")
    if os.path.exists(slag_pc):
        rows.append(csv_row(slag_pc,
                            "derived from the industrial partner data; the raw "
                            "feature table is not redistributed, this per-cell "
                            "table is"))

    # ---- 3. shippable per-cell table of the public sweep ---------------------
    p = os.path.join(SUPP, "results", "nammd_exp", "w1_20261030",
                     "sweep_percell.csv")
    if os.path.exists(p):
        rows.append(csv_row(p, "public-sweep per-cell MAE table (14 cells, "
                               "9450 rows); regenerable from the seven public "
                               "CSVs by code/repro_audit/end_to_end_public.py "
                               "--stage sweep"))

    # ---- 4. every shipped result csv / json ----------------------------------
    res = os.path.join(SUPP, "results")
    for root, _dirs, files in os.walk(res):
        for fn in sorted(files):
            if not fn.lower().endswith((".csv", ".json")):
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, REPO).replace("\\", "/")
            if fn.lower().endswith(".csv"):
                try:
                    df = pd.read_csv(p)
                    rows.append(dict(file=rel, rows=int(df.shape[0]),
                                     cols=int(df.shape[1]), sha256=sha256(p),
                                     provenance="result table"))
                except Exception as e:                      # noqa: BLE001
                    rows.append(dict(file=rel, rows=None, cols=None,
                                     sha256=sha256(p),
                                     provenance=f"result table (unparsed: {e})"))
            else:
                rows.append(dict(file=rel, rows=None, cols=None,
                                 sha256=sha256(p), provenance="result json"))

    # ---- 5. feature matrices (the image substitute) --------------------------
    feats = []
    for fn, note in [
        ("features_all.npz", "iron-silicon: industrial image-derived 512-d ResNet-34 features (restricted attachment)"),
        ("x1_feature_bank.npz", "baseline + 4 perturbation conditions, 354 x 512"),
        ("x1_feature_bank_full.npz", "baseline + 34 perturbation conditions, 354 x 512"),
        ("sanity_test_features.npz", "66 x 512 sanity subset"),
        ("features_east.npz", "hot-metal temperature, east plant, 2560-d"),
        ("features_west.npz", "hot-metal temperature, west plant, 2560-d"),
    ]:
        p = os.path.join(SUPP, "features", fn)
        if os.path.exists(p):
            rec = npz_row(p, "derived features only; the source images are NOT "
                             "redistributed (partner data agreement)")
            rec["note"] = note
            feats.append(rec)

    # one row per file: the richer provenance seen first wins
    seen, uniq = set(), []
    for r in rows:
        if r["file"] in seen:
            continue
        seen.add(r["file"])
        uniq.append(r)
    rows = uniq
    payload = dict(inputs=rows, feature_matrices=feats)
    json.dump(payload, open(os.path.join(OUT, "data_fingerprints.json"), "w",
                            encoding="utf-8"), indent=2, ensure_ascii=False)

    # ---- per-column stats for the iron matrix (full 512 columns) -------------
    z = np.load(os.path.join(SUPP, "features", "features_all.npz"))
    a = z["features"].astype(float)
    pd.DataFrame({"col": np.arange(a.shape[1]), "min": a.min(0), "max": a.max(0),
                  "mean": a.mean(0), "sd": a.std(0)}).to_csv(
        os.path.join(OUT, "iron_feature_colstats.csv"), index=False)

    df = pd.DataFrame([r for r in rows if r.get("rows") is not None])
    df.to_csv(os.path.join(OUT, "data_fingerprints.csv"), index=False)
    print(df.to_string(index=False))
    print()
    for f in feats:
        print(f["file"], f["sha256"], f["note"])
        for k, v in f["arrays"].items():
            print("   ", k, v["shape"], v["dtype"])


if __name__ == "__main__":
    main()
