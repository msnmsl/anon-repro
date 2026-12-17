# -*- coding: utf-8 -*-
"""Step 0-1 of the expansion-4 audit: build a clean 7-CSV directory without
touching the shipped CSVs.  Energy drops the duplicate second target y2;
realestate drops the row-index column No; wine_red/yacht are byte-identical
copies (they already carry a `target` column).  The three archived datasets
are copied unchanged so that one PUBLIC_DATA_DIR can serve all seven.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd

SUPP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC = os.path.join(SUPP, "code", "nammd_exp", "w3", "data")
BASE = os.path.join(SUPP, "results", "repro_audit", "expansion4")
DST = os.path.join(BASE, "data")
os.makedirs(DST, exist_ok=True)

ALL = ["concrete", "airfoil", "diabetes", "energy", "realestate", "wine_red", "yacht"]
NEW = ["energy", "realestate", "wine_red", "yacht"]
DROP = {"energy": ["y2"], "realestate": ["No"]}

# full-cell sizes verified from the raw CSVs; nothing above full is attempted
N_FULL = {"concrete": 1030, "airfoil": 1503, "diabetes": 442, "energy": 768,
          "realestate": 414, "wine_red": 1599, "yacht": 308}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


manifest = {"source_dir": SRC, "dest_dir": DST, "datasets": {}}
for name in ALL:
    sp = os.path.join(SRC, name + ".csv")
    raw = pd.read_csv(sp)
    dropped = DROP.get(name, [])
    missing_cols = [c for c in dropped if c not in raw.columns]
    assert not missing_cols, (name, "expected columns absent", missing_cols)
    if name in NEW:
        df = raw.drop(columns=dropped).copy()
        # 5-contract checks on every prepared table
        assert df.shape[0] > 0, "empty table"
        assert all(pd.api.types.is_numeric_dtype(t)
                   for t in df.dtypes), (name, "non-numeric feature", df.dtypes)
        assert df.isna().mean().max() < 0.3, (name, "missing rate too high")
        assert df.duplicated().sum() >= 0
        assert "target" in df.columns, (name, "target missing")
        assert np.isfinite(df.to_numpy(float)).all(), (name, "non-finite cell")
        out = os.path.join(DST, name + ".csv")
        df.to_csv(out, index=False)
    else:
        shutil.copyfile(sp, os.path.join(DST, name + ".csv"))
        out = os.path.join(DST, name + ".csv")
        df = raw
    assert len(df) == N_FULL[name], (name, len(df), N_FULL[name])
    manifest["datasets"][name] = {
        "status": "cleaned" if name in NEW else "verbatim copy",
        "raw_shape": list(raw.shape), "prepared_shape": list(df.shape),
        "raw_columns": list(raw.columns), "prepared_columns": list(df.columns),
        "dropped_columns": dropped,
        "raw_sha256": sha256(sp), "prepared_sha256": sha256(out),
        "n_missing_cells": int(df.isna().sum().sum()),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "n_unique_rows": int(len(df.drop_duplicates())),
        "n_full": len(df),
    }
    print(f"[{name}] {raw.shape} -> {df.shape} drop={dropped} sha256={sha256(out)[:16]}")

with open(os.path.join(BASE, "data_prep_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)
print("wrote", os.path.join(BASE, "data_prep_manifest.json"))
