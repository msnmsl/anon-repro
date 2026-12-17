# -*- coding: utf-8 -*-
"""Review4 P2 Task B: slag zero-drift null rate, same algorithm as m1_noise_floor.py.

Data: icml2027_supplement/results/nammd_exp/slag_domain_20261030/slag_percell.csv
Verdict and pair rules copied verbatim from
icml2027_supplement/code/nammd_exp/w1/m1_noise_floor.py (M1).
Public reference: output_nammd_exp/w1_20261030/m1_noise_floor_pairs.csv -> 15/33 = 0.455.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import P  # noqa: E402

CSV = P("results/nammd_exp/slag_domain_20261030/slag_percell.csv")
PUB = P("results/nammd_exp/w1_20261030/m1_noise_floor_pairs.csv")
OUT = P("results/repro_audit/slag_null.json")
T_SUM = stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4)
H_TAU = 0.10
C4_3 = 0.8862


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


def cr1_se(y, clusters):
    """Cluster-robust SE of the sample mean (CR1, intercept-only regression)."""
    y = np.asarray(y, dtype=float)
    cl = np.asarray(clusters)
    n = len(y)
    g = len(np.unique(cl))
    grand = y.mean()
    meat = 0.0
    for c in np.unique(cl):
        s = y[cl == c] - grand
        meat += s.sum() ** 2
    var = (g / (g - 1)) * ((n - 1) / n) * meat / (n ** 2)
    return float(np.sqrt(var)), g


pc = pd.read_csv(CSV, encoding="utf-8-sig")
V = {}
for (ds, n, s), sub in pc.groupby(["dataset", "n", "sub_seed"]):
    V[(ds, int(n), int(s))] = verdict(sub)

# check full-size cells reproduce the same rows across sub-seeds (M1 assumption)
max_n = max(k[1] for k in V)
full_identical = {}
for ds in sorted({k[0] for k in V}):
    cells = [k for k in V if k[0] == ds and k[1] == max_n]
    vals = [V[k]["mae"].round(12).to_dict() for k in sorted(cells, key=lambda z: z[2])]
    full_identical[ds] = all(v == vals[0] for v in vals[1:])

rows = []
for ds in sorted({k[0] for k in V}):
    sizes = sorted({k[1] for k in V if k[0] == ds})
    cells = [n for n in sizes if n < max(sizes)]
    for nw in cells:
        for s1, s2 in ((0, 1), (0, 2), (1, 2)):
            v1, v2 = V[(ds, nw, s1)], V[(ds, nw, s2)]
            rows.append(dict(dataset=ds, n=nw, pair=f"{s1}{s2}",
                             keep_best=v1["best"] == v2["best"],
                             keep_band=abs(v1["band"] - v2["band"]) <= 1,
                             keep_tau=abs(v1["tau"] - v2["tau"]) <= H_TAU))
A = pd.DataFrame(rows)
A["keep_all"] = A[["keep_best", "keep_band", "keep_tau"]].all(axis=1)

# sampling noise from sub-seed replicates of the same cell, pooled by n
recs, trecs = [], []
base = pd.DataFrame([dict(ds=k[0], n=k[1], s=k[2], tau=V[k]["tau"],
                          **{f"M_{m}": v for m, v in V[k]["mae"].items()}) for k in V])
for (ds, n), grp in base.groupby(["ds", "n"]):
    if len(grp) < 3 or n == max_n:
        continue
    sd_tau = grp.tau.std(ddof=1)
    if sd_tau > 0:
        trecs.append((n, sd_tau))
    for c in [c for c in grp.columns if c.startswith("M_")]:
        sd = grp[c].to_numpy().std(ddof=1)
        if sd > 0:
            recs.append((n, sd))
R = pd.DataFrame(recs, columns=["n", "sd"])
T = pd.DataFrame(trecs, columns=["n", "sd"])
sig_n = R.groupby("n").sd.apply(lambda s: np.sqrt((s ** 2).mean()) / C4_3)
sig_tau_n = T.groupby("n").sd.apply(lambda s: np.sqrt((s ** 2).mean()) / C4_3)

pred = []
for ds in sorted({k[0] for k in V}):
    sizes = sorted({k[1] for k in V if k[0] == ds})
    for nw in [n for n in sizes if n < max(sizes)]:
        m_avg = pd.DataFrame([V[(ds, nw, s)]["mae"] for s in (0, 1, 2)]).mean()
        order = m_avg.sort_values()
        d12 = float(order.iloc[1] - order.iloc[0])
        p_best = stats.norm.cdf(d12 / (np.sqrt(2) * sig_n[nw]))
        p_tau = 2 * stats.norm.cdf(H_TAU / (np.sqrt(2) * sig_tau_n[nw])) - 1
        bands = [V[(ds, nw, s)]["band"] for s in (0, 1, 2)]
        pr = [(bands[i], bands[j]) for i in range(3) for j in range(i + 1, 3)]
        p_band = float(np.mean([abs(a - b) <= 1 for a, b in pr]))
        pred.append(dict(dataset=ds, n=nw, d12=d12, sigma_n=float(sig_n[nw]),
                         sigma_tau=float(sig_tau_n[nw]), p_best=p_best,
                         p_band=p_band, p_tau=p_tau, p_joint=p_best * p_band * p_tau))

emp = {c: float(A["keep_" + c].mean()) for c in ("best", "band", "tau")}
emp["joint"] = float(A.keep_all.mean())
prd = {c: float(np.mean([r["p_" + c] for r in pred])) for c in ("best", "band", "tau")}
prd["joint"] = float(np.mean([r["p_joint"] for r in pred]))

se_bin = float(np.sqrt(emp["joint"] * (1 - emp["joint"]) / len(A)))
se_cl, n_cl = cr1_se(A.keep_all.to_numpy(), A["n"].to_numpy())
tcrit = stats.t.ppf(0.975, n_cl - 1)

pub = pd.read_csv(PUB, encoding="utf-8-sig")
pub_joint = float(pub.keep_all.mean())
pub_n = len(pub)
pub_se_bin = float(np.sqrt(pub_joint * (1 - pub_joint) / pub_n))
pub_se_cl, pub_n_cl = cr1_se(pub.keep_all.to_numpy(),
                             (pub["dataset"].astype(str) + "_" + pub["n"].astype(str)).to_numpy())
fisher_p = float(stats.fisher_exact([[int(A.keep_all.sum()), int((~A.keep_all).sum())],
                                     [int(pub.keep_all.sum()), int((~pub.keep_all).sum())]]).pvalue)
# exact Clopper-Pearson lower bound for 12/12 successes
cp_lower = float((0.025) ** (1 / len(A))) if A.keep_all.all() else None
# probability of observing all 12 keeps under the per-cell closed-form floor
p_all_keeps = float(np.prod([r["p_joint"] ** 3 for r in pred]))

out = dict(
    n_cells=int(len([k for k in V if k[1] < max_n])), n_pairs=int(len(A)),
    n_clusters=n_cl, full_size_cells_identical_across_subseed=full_identical,
    empirical=emp, closed_form=prd,
    se_binomial=se_bin, se_cluster_by_n=se_cl,
    ci95_cluster=(emp["joint"] - tcrit * se_cl, emp["joint"] + tcrit * se_cl),
    ci95_binomial=(emp["joint"] - 1.96 * se_bin, emp["joint"] + 1.96 * se_bin),
    per_n=A.groupby("n").agg(n_pairs=("keep_all", "size"),
                             keep_best=("keep_best", "mean"),
                             keep_band=("keep_band", "mean"),
                             keep_tau=("keep_tau", "mean"),
                             keep_all=("keep_all", "mean")).to_dict("index"),
    pairs=A.to_dict("records"),
    cell_pred=pred,
    public=dict(n_pairs=pub_n, joint=pub_joint, se_binomial=pub_se_bin,
                se_cluster_by_dataset_n=pub_se_cl, n_clusters=pub_n_cl),
    fisher_two_sided_p=fisher_p,
    clopper_pearson_lower95=cp_lower,
    p_all_keeps_under_closed_form=p_all_keeps,
    diff_slag_minus_public=emp["joint"] - pub_joint,
)
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

print("slag cells=%d pairs=%d clusters(n)=%d full-size-identical=%s" %
      (out["n_cells"], out["n_pairs"], n_cl, full_identical))
for c in ("best", "band", "tau", "joint"):
    print(f"  {c:5s}: empirical={emp[c]:.4f}  closed_form={prd[c]:.4f}")
print(f"joint keep_all = {A.keep_all.sum()}/{len(A)} = {emp['joint']:.6f}")
print(f"binomial SE={se_bin:.4f}  95%CI=({out['ci95_binomial'][0]:.3f},{out['ci95_binomial'][1]:.3f})")
print(f"cluster SE by n (G={n_cl})={se_cl:.4f}  t.975,df={n_cl-1}={tcrit:.3f}  "
      f"95%CI=({out['ci95_cluster'][0]:.3f},{out['ci95_cluster'][1]:.3f})")
print("per-n:", A.groupby("n").keep_all.agg(["sum", "size", "mean"]).to_string())
print("public: %d/%d=%.4f binSE=%.4f clusterSE(dataset,n; G=%d)=%.4f" %
      (int(pub.keep_all.sum()), pub_n, pub_joint, pub_se_bin, pub_n_cl, pub_se_cl))
print("slag - public = %+.4f; Fisher two-sided p=%.5g; CP lower95=%.4f; "
      "P(all 12 keep | closed-form floor)=%.4f" %
      (out["diff_slag_minus_public"], fisher_p, cp_lower or float("nan"), p_all_keeps))
print("saved", OUT)
