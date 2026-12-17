# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""M4: same remedy on the hot-metal domain (censored pairs at B1=19999)."""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, P("nammd_exp"))
from nammd_core import mmd_nammd_equal, median_sigma
from mmdagg_core import mmdagg_test

OUT = P("output_nammd_exp/irontemp_domain_20261030")
sys.path.insert(0, P("nammd_exp/w1"))
from e5_irontemp import build_pairs, pseed, MIN_ANCHORS

BIG = 19999


def dist(XP, XQ, seed, B1):
    mu, sd = np.vstack([XP, XQ]).mean(0), np.vstack([XP, XQ]).std(0) + 1e-8
    P, Q = (XP - mu) / sd, (XQ - mu) / sd
    sig = median_sigma(P, Q)
    m = min(len(P), len(Q))
    rn = mmd_nammd_equal(P[np.linspace(0, len(P) - 1, m).astype(int)],
                         Q[np.linspace(0, len(Q) - 1, m).astype(int)], sig)
    nammd = rn["nammd"] if isinstance(rn, dict) else rn
    rr = mmdagg_test(P, Q, B1=B1, B2=199 if B1 > 1000 else 99, n_grid=10, seed=seed)
    return float(nammd), float(rr["exc_max"]), float(rr["min_p"])


def main():
    A = pd.read_csv(f"{OUT}/anchor_table.csv")
    A["t"] = pd.to_datetime(A["t"])
    F = {p: np.load(f"{OUT}/features_{p}.npz", allow_pickle=True) for p in ["east", "west"]}
    AL = {}
    for p in ["east", "west"]:
        d = F[p]
        AL[p] = pd.DataFrame(dict(t=pd.to_datetime(d["t"]), label=d["label"],
                                  feat=list(d["feat"]))).sort_values("t").reset_index(drop=True)

    def take(port, w):
        al = AL[port]
        d = al[(al.t >= w["t0"]) & (al.t < w["t1"])]
        return np.stack(d.feat.values), d.label.values

    stored = pd.read_csv(f"{OUT}/e5_irontemp_pairs.csv", encoding="utf-8-sig")
    cens = stored[stored.min_p <= 1 / 300 + 1e-9]
    keys = set(zip(cens.family, cens.p_win, cens.q_win))
    print(f"censored hot-metal pairs: {len(keys)}", flush=True)

    rows = []
    for fam, port, wp, wq in build_pairs(A):
        pw = f'{wp["t0"].date()}~{wp["t1"].date()}'
        qw = f'{wq["t0"].date()}~{wq["t1"].date()}'
        if (fam, pw, qw) not in keys:
            continue
        pp = port[0] if isinstance(port, tuple) else port
        qq = port[1] if isinstance(port, tuple) else port
        XP, _ = take(pp, wp)
        XQ, _ = take(qq, wq)
        seed = pseed(f'{fam}|{port}|{wp["t0"].date()}->{wq["t1"].date()}')
        nm, z, p_small = dist(XP, XQ, seed, 299)
        nm2, z2, p_big = dist(XP, XQ, seed, BIG)
        rows.append(dict(family=fam, p_win=pw, q_win=qw, m=len(XP), n=len(XQ),
                         z=round(z, 3), p_299=p_small, p_big=p_big,
                         still_censored=bool(p_big <= 1 / (BIG + 1) + 1e-12),
                         z_big=round(z2, 3)))
        print(rows[-1], flush=True)

    R = pd.DataFrame(rows)
    lines = ["== M4: censored hot-metal pairs re-run at B1=19999 ==",
             f"floor: {1/300:.2e} -> {1/(BIG+1):.2e}", ""]
    lines.append(R.to_string(index=False))
    lines.append("")
    lines.append(f"still censored: {int(R.still_censored.sum())} / {len(R)}")
    txt = "\n".join(lines)
    open(os.path.join(OUT, "m4_remit_irontemp.txt"), "w", encoding="utf-8").write(txt)
    R.to_csv(os.path.join(OUT, "m4_remit_irontemp.csv"), index=False)
    print(txt)


if __name__ == "__main__":
    main()
