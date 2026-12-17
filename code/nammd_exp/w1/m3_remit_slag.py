# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""M3: re-run the censored slag pairs at B1 = 19999 (the cheap remedy).

The floor of min_p at B1=299 is 1/300 = 0.00333.  Increasing B1 lowers the
floor linearly at ~0.06 s per pair here, so the floor is a budget artefact on
this domain, not a property of the data.  For each censored pair we report
(z, p at B1=299, p at B1=19999) and whether the pair is still censored.

Outputs: output_nammd_exp/w1_20261030/m3_remit_slag.{txt,csv}
"""
import os
import sys
import zlib
import numpy as np
import pandas as pd

sys.path.insert(0, P("nammd_exp"))
from nammd_core import median_sigma
from mmdagg_core import mmdagg_test

MANU = P("external/slag_manuscript")
OUT = P("output_nammd_exp/slag_domain_20261030")
BIG = 19999

sys.path.insert(0, P("nammd_exp/w1"))
sys.path.insert(0, MANU)
import res_common
from e12_slag_domain import build_pairs, REF_MONTHS, LATE_MONTHS, FURNACES

REF5 = REF_MONTHS + ["2026-05"]


def aggregate(X, g, rows):
    gg = g[rows]
    return np.vstack([X[rows][gg == u].mean(0) for u in np.unique(gg)])


def main():
    df = res_common.load_data()
    df["month"] = df["date"].str[:7]
    feats = res_common.SCHEMES["F3"]
    X = df[feats].to_numpy(float)
    g = df["group"].to_numpy()

    pairs = build_pairs(df)
    stored = pd.read_csv(os.path.join(OUT, "e12_slag_pairs.csv"), encoding="utf-8-sig")
    cens = stored[stored.min_p <= 1 / 300 + 1e-9][["exp", "pair"]].drop_duplicates()
    keys = set(map(tuple, cens.to_numpy()))
    print(f"censored pairs to re-run: {len(keys)}", flush=True)

    rows = []
    for p in pairs:
        if (p["exp"], p["pair"]) not in keys:
            continue
        rP, rQ = p["rows_P"], p["rows_Q"]
        mu, sd = X[rP].mean(0), X[rP].std(0) + 1e-8
        Xz = (X - mu) / sd
        P, Q = aggregate(Xz, g, rP), aggregate(Xz, g, rQ)
        seed = 70000 + zlib.crc32(p["pair"].encode()) % 99991
        r1 = mmdagg_test(P, Q, B1=299, B2=99, n_grid=10, seed=seed)
        r2 = mmdagg_test(P, Q, B1=BIG, B2=199, n_grid=10, seed=seed)
        rows.append(dict(exp=p["exp"], pair=p["pair"], m=len(P), n=len(Q),
                         z=round(r1["exc_max"], 3),
                         p_299=r1["min_p"], p_big=r2["min_p"],
                         still_censored=bool(r2["min_p"] <= 1 / (BIG + 1) + 1e-12),
                         z_big=round(r2["exc_max"], 3)))
        print(rows[-1], flush=True)

    R = pd.DataFrame(rows)
    lines = ["== M3: censored slag pairs re-run at B1=19999 ==",
             f"floor: {1/300:.2e} -> {1/(BIG+1):.2e}", ""]
    lines.append(R.to_string(index=False))
    lines.append("")
    lines.append(f"still censored after B1={BIG}: "
                 f"{int(R.still_censored.sum())} / {len(R)}")
    txt = "\n".join(lines)
    open(os.path.join(OUT, "m3_remit_slag.txt"), "w", encoding="utf-8").write(txt)
    R.to_csv(os.path.join(OUT, "m3_remit_slag.csv"), index=False)
    print(txt)


if __name__ == "__main__":
    main()
