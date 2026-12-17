# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""M1: formalise the zero-drift noise floor of the composite keep verdict.

The paper reports that under a zero-drift null the composite verdict
keep_all = keep_best & keep_band & keep_tau survives in 0.455 of 33
same-size re-run pairs.  This script tests a closed-form decomposition:

    P(keep_all) ~= P(keep_best) P(keep_band) P(keep_tau)
    P(keep_best) = Phi(|Delta_12| / (sqrt2 sigma_n)),
    P(keep_tau)  = 2 Phi(h_tau / (sqrt2 sigma_tau,n)) - 1,

with sigma_n and sigma_tau,n estimated from independent sub-seed replicates of
the *same* cell, i.e. before any pair is formed.  P(keep_band) is left
non-parametric: band is an integer count whose flip is a boundary effect at
the t-threshold.

Outputs: m1_noise_floor.{txt,csv}, m1_noise_floor_pairs.csv
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

MANU = P("external/slag_manuscript")
OUT = P("output_nammd_exp/w1_20261030")
T_SUM = stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4)
SIZES = {"concrete": [80, 150, 300, 600, 1030],
         "airfoil": [80, 150, 300, 600, 1503],
         "diabetes": [80, 150, 300, 442]}
H_TAU = 0.10
C4_3 = 0.8862          # E[s]/sigma for a 3-sample SD


def verdict(cell):
    piv = (cell.pivot_table(index=["split", "fold"], columns="model",
                            values="mae_sd", aggfunc="mean")
               .groupby(level="fold").mean())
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
            for i, f1 in enumerate(ranks.index) for f2 in ranks.index[i + 1:]]
    return dict(best=str(best), band=int(band), delta_star=float(delta),
                tau=float(np.mean(taus)), mae=m)


def main():
    pc = pd.read_csv(MANU + r"\_data\crossdomain_out\sweep_percell.csv")
    V = {}
    for (ds, n, s), sub in pc.groupby(["dataset", "n", "sub_seed"]):
        V[(ds, int(n), int(s))] = verdict(sub)

    # ---- sampling noise, cell-internal, pooled by n ------------------------
    # The three sub-seeds of a cell are independent draws of the same estimand;
    # full-size cells (n == n_max) reproduce the same rows and carry no noise.
    recs, trecs = [], []
    for (ds, n), grp in pd.DataFrame([
            dict(ds=k[0], n=k[1], s=k[2], tau=V[k]["tau"],
                 **{f"M_{m}": v for m, v in V[k]["mae"].items()}) for k in V]
            ).groupby(["ds", "n"]):
        if len(grp) < 3:
            continue
        sd_tau = grp.tau.std(ddof=1)
        if sd_tau > 0:
            trecs.append((n, sd_tau))
        for c in [c for c in grp.columns if c.startswith("M_")]:
            vals = grp[c].to_numpy()
            sd = vals.std(ddof=1)
            if sd > 0:
                recs.append((n, sd))
    R = pd.DataFrame(recs, columns=["n", "sd"])
    T = pd.DataFrame(trecs, columns=["n", "sd"])
    sig_n = R.groupby("n").sd.apply(lambda s: np.sqrt((s ** 2).mean()) / C4_3)
    sig_tau_n = T.groupby("n").sd.apply(lambda s: np.sqrt((s ** 2).mean()) / C4_3)

    # ---- the 33 type-A pairs, recomputed exactly as w1_transfer.py ---------
    rows = []
    for ds, sizes in SIZES.items():
        cells = sorted({k[1] for k in V if k[0] == ds and k[1] < max(sizes)})
        for nw in cells:
            for s1, s2 in ((0, 1), (0, 2), (1, 2)):
                v1, v2 = V[(ds, nw, s1)], V[(ds, nw, s2)]
                rows.append(dict(dataset=ds, n=nw, pair=f"{s1}{s2}",
                                 keep_best=v1["best"] == v2["best"],
                                 keep_band=abs(v1["band"] - v2["band"]) <= 1,
                                 keep_tau=abs(v1["tau"] - v2["tau"]) <= H_TAU))
    A = pd.DataFrame(rows)
    A["keep_all"] = A[["keep_best", "keep_band", "keep_tau"]].all(axis=1)

    # ---- closed-form predictions ------------------------------------------
    pred = []
    for ds, sizes in SIZES.items():
        cells = sorted({k[1] for k in V if k[0] == ds and k[1] < max(sizes)})
        for nw in cells:
            m_avg = pd.DataFrame([V[(ds, nw, s)]["mae"] for s in (0, 1, 2)]).mean()
            order = m_avg.sort_values()
            d12 = float(order.iloc[1] - order.iloc[0])
            p_best = stats.norm.cdf(d12 / (np.sqrt(2) * sig_n[nw]))
            p_tau = 2 * stats.norm.cdf(H_TAU / (np.sqrt(2) * sig_tau_n[nw])) - 1
            bands = [V[(ds, nw, s)]["band"] for s in (0, 1, 2)]
            pr = [(bands[i], bands[j]) for i in range(3) for j in range(i + 1, 3)]
            p_band = float(np.mean([abs(a - b) <= 1 for a, b in pr]))
            pred.append(dict(dataset=ds, n=nw, d12=d12,
                             sigma_n=sig_n[nw], sigma_tau=sig_tau_n[nw],
                             p_best=p_best, p_band=p_band, p_tau=p_tau,
                             p_joint=p_best * p_band * p_tau))
    P = pd.DataFrame(pred)

    emp = dict(best=A.keep_best.mean(), band=A.keep_band.mean(),
               tau=A.keep_tau.mean(), joint=A.keep_all.mean())
    prd = dict(best=P.p_best.mean(), band=P.p_band.mean(),
               tau=P.p_tau.mean(), joint=P.p_joint.mean())

    lines = []
    lines.append("== M1: zero-drift noise floor, formalised ==")
    lines.append(f"cells={len(P)}  pairs={len(A)}")
    lines.append("sigma_n (MAE units, from sub-seed replicates of one cell): "
                 + ", ".join(f"n={n}: {v:.3f}" for n, v in sig_n.items()))
    lines.append("sigma_tau: " + ", ".join(f"n={n}: {v:.3f}" for n, v in sig_tau_n.items()))
    lines.append("")
    lines.append(f"{'component':10s} {'empirical':>10s} {'closed-form':>12s} {'diff':>7s}")
    for c in ("best", "band", "tau", "joint"):
        lines.append(f"{c:10s} {emp[c]:10.3f} {prd[c]:12.3f} {prd[c]-emp[c]:+7.3f}")
    se = np.sqrt(emp["joint"] * (1 - emp["joint"]) / len(A))
    lines.append(f"binomial SE of the joint rate (n={len(A)}): {se:.3f}")
    lines.append(f"product of empirical component rates: "
                 f"{emp['best']*emp['band']*emp['tau']:.3f}  vs joint {emp['joint']:.3f}")
    lines.append("")
    lines.append("== per-cell detail ==")
    lines.append(P.round(3).to_string(index=False))
    lines.append("")
    lines.append("== 2x2x2 cell counts ==")
    for k, v in A.groupby(["keep_best", "keep_band", "keep_tau"]).size().items():
        lines.append(f"  best={int(k[0])} band={int(k[1])} tau={int(k[2])}: {v}")

    txt = "\n".join(lines)
    open(os.path.join(OUT, "m1_noise_floor.txt"), "w", encoding="utf-8").write(txt)
    P.to_csv(os.path.join(OUT, "m1_noise_floor_cells.csv"), index=False)
    A.to_csv(os.path.join(OUT, "m1_noise_floor_pairs.csv"), index=False)
    print(txt)


if __name__ == "__main__":
    main()
