# -*- coding: utf-8 -*-
"""Review11 P2-1: single-bandwidth permutation-matched control for the R=100 power table.

Question. Table tab:power-app compares asymptotic single-bandwidth NAMMD (cell d_asym)
with MMDAgg multi-bandwidth permutation testing (cell d_agg). Those two cells change
calibration AND bandwidth aggregation at once. This script adds a third cell that
holds calibration fixed (permutation, identical B1/B2 budget and identical bisection
level correction) and removes only the aggregation step:

  single-bandwidth permutation test at h_med = median(adaptive_bandwidths(X,Y,10))

where adaptive_bandwidths() is the very same Section-5.2 grid that MMDAgg uses on the
same split. Everything else (seed, splits, shifts, B1=499, B2=199, B3=30, alpha=.05)
is byte-for-byte the w3_mmdagg.py power loop, so the comparison is paired over reps.

Outputs: results/repro_audit/single_bandwidth_control.{json,csv}
         results/repro_audit/single_bandwidth_control_replicates.csv

Run (from anywhere):
  python code/repro_audit/single_bandwidth_control.py --datasets airfoil,diabetes
  python code/repro_audit/single_bandwidth_control.py            # all nine datasets

Restricted inputs (slag res_common, iron features) are resolved from the local
project workspace when present; public CSVs fall back to <project_root>/nammd_exp/w3/data.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SUPP = os.path.dirname(os.path.dirname(HERE))          # icml2027_supplement
PROJ = os.path.dirname(SUPP)                            # project root
for _p in (os.path.join(SUPP, "code", "nammd_exp"),
           os.path.join(SUPP, "code", "nammd_exp", "w3"),
           os.path.join(PROJ, "nammd_exp"),
           os.path.join(PROJ, "nammd_exp", "w3")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from mmdagg_core import (adaptive_bandwidths, mmdagg_test, pooled_d2,
                         _mmd_u_from_blocksums)                       # noqa: E402
from nammd_core import dct_reject, median_sigma, mmd_nammd_equal      # noqa: E402
import w3_typei as W3                                                 # noqa: E402

# ---------------------------------------------------------------------------
# configuration identical to w3_mmdagg.py formal run
SEED0 = 20261030
ALPHA = 0.05
B1, B2, B3 = 499, 199, 30
N_GRID = 10
DELTAS = (0.10, 0.25, 0.50)
DATASETS = ["slag", "iron", "concrete", "airfoil", "energy",
            "realestate", "wine_red", "diabetes", "yacht"]
BOOT_SEED = 20261211
N_BOOT = 10000

OUTDIR = os.path.join(SUPP, "results", "repro_audit")
os.makedirs(OUTDIR, exist_ok=True)

# ---------------------------------------------------------------------------
# data loading: supplement layout first, project-root workspace as fallback
_ORIG_DATA_PATH = W3._data_path


def _data_path(name):
    path = _ORIG_DATA_PATH(name)
    if os.path.exists(path):
        return path
    alt = os.path.join(PROJ, "nammd_exp", "w3", "data", name + ".csv")
    return alt if os.path.exists(alt) else path


W3._data_path = _data_path
# restricted slag bundle lives outside the supplement; use it only when present
_SLAG_BUNDLE = os.environ.get("MANUSCRIPT_ROOT", "")  # optional external slag loader bundle
if os.path.isfile(os.path.join(_SLAG_BUNDLE, "res_common.py")):
    W3.MANU = _SLAG_BUNDLE


def load_dataset(name):
    if name == "slag":
        return W3.load_slag()
    if name == "iron":
        npz = os.path.join(PROJ, "output_nammd_exp", "features_all.npz")
        if not os.path.exists(npz):
            npz = W3.P("output_nammd_exp/features_all.npz")
        z = np.load(npz)
        return W3.zscore(z["features"].astype(float)), z["sample"].astype(str), "iron(512d,proprietary)"
    return W3.load_public(name)


# ---------------------------------------------------------------------------
# matched single-bandwidth permutation test
def single_bw_perm_test(X, Y, seed, B1n=B1, B2n=B2, B3n=B3, n_grid=N_GRID):
    """MMDAgg Algorithm 1 restricted to ONE bandwidth (the grid median).

    The RNG call order is identical to mmdagg_test: adaptive_bandwidths() first
    (same grid, same possible subsampling draws), then the B1+B2 permutations.
    w = 1/n_grid_with_one_bw = 1, so the bisection level correction is applied
    at the same alpha with the same independent B2 pool.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    m, n = len(X), len(Y)
    rng = np.random.default_rng(seed)
    bws, lam_min, lam_max = adaptive_bandwidths(X, Y, n_grid, False, rng=rng)
    h = float(np.median(bws))                       # geometric mid-grid bandwidth
    D2 = pooled_d2(np.vstack([X, Y]))
    N = m + n
    B_tot = B1n + B2n
    perms = np.argsort(rng.random((B_tot, N)), axis=1)
    M_perm = np.zeros((N, B_tot))
    cols = np.broadcast_to(np.arange(B_tot)[:, None], (B_tot, m))
    M_perm[perms[:, :m], cols] = 1.0
    M_obs = np.zeros(N)
    M_obs[:m] = 1.0

    K = np.exp(-D2 / (2.0 * h * h))
    mmd_obs = _mmd_u_from_blocksums(K, M_obs[:, None], m, n)[0]
    mp_all = _mmd_u_from_blocksums(K, M_perm, m, n)  # (B_tot,) one bandwidth
    p1, p2 = mp_all[:B1n], mp_all[B1n:]
    pool = np.sort(np.concatenate([p1, [mmd_obs]]))

    def q_thresh(u):
        pos = np.clip((B1n + 1) * (1.0 - u) - 1.0, 0.0, B1n)
        lo_i = int(np.floor(pos))
        hi_i = min(lo_i + 1, B1n)
        frac = pos - lo_i
        return pool[lo_i] * (1.0 - frac) + pool[hi_i] * frac

    lo, hi = 0.0, 1.0
    for _ in range(B3n):
        mid = 0.5 * (lo + hi)
        thr = q_thresh(mid)
        if (p2 > thr).mean() <= ALPHA:
            lo = mid
        else:
            hi = mid
    u_hat = lo
    reject = bool(mmd_obs > q_thresh(u_hat))
    return dict(reject=reject, h=h, u_hat=float(u_hat),
                mmd_obs=float(mmd_obs),
                pval=float((1.0 + (p1 >= mmd_obs).sum()) / (B1n + 1.0)),
                bw_grid=bws)


# ---------------------------------------------------------------------------
# paired bootstrap ratio CI + exact tests
def paired_ratio(a, b, n_boot=N_BOOT, seed=BOOT_SEED):
    """a = multi-bandwidth rejections, b = single-bandwidth rejections (paired)."""
    a = np.asarray(a, int)
    b = np.asarray(b, int)
    na, nb = int(a.sum()), int(b.sum())
    R = len(a)
    p_a, p_b = na / R, nb / R
    ratio = p_a / p_b if nb else float("inf")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, R, size=(n_boot, R))
    pa = a[idx].mean(1)
    pb = b[idx].mean(1)
    # bootstrap draws with zero single-bandwidth rejections would give an
    # infinite ratio; floor the denominator at one replicate (1/R) so the
    # percentile CI stays finite. The point ratio above is left unsmoothed.
    rb = pa / np.maximum(pb, 1.0 / R)
    ci = [float(x) for x in np.percentile(rb, [2.5, 97.5])]
    # discordant pairs: c = multi rejects only; d = single rejects only
    c = int(((a == 1) & (b == 0)).sum())
    d = int(((a == 0) & (b == 1)).sum())
    p_mcn = (float(stats.binomtest(c, c + d, 0.5, alternative="greater").pvalue)
             if c + d else 1.0)
    odds, p_fish = stats.fisher_exact([[na, R - na], [nb, R - nb]],
                                      alternative="greater")
    return dict(n_multi=na, n_single=nb, power_multi=p_a, power_single=p_b,
                ratio_multi_over_single=ratio, ratio_ci95=ci,
                mcnemar_p_greater=p_mcn, fisher_p_greater=float(p_fish),
                fisher_odds_ratio=float(odds), discordant_multi_only=c,
                discordant_single_only=d)


def fisher_asym_vs_multi(asym, multi):
    R = len(multi)
    _, p = stats.fisher_exact([[int(multi.sum()), R - int(multi.sum())],
                               [int(asym.sum()), R - int(asym.sum())]],
                              alternative="greater")
    return float(p)


# ---------------------------------------------------------------------------
def run_dataset(name, r_power):
    X, g, label = load_dataset(name)
    off = zlib.crc32(label.encode()) % 100000
    n = len(X)
    agg_all = W3.aggregate(X, g)
    sigma_agg = median_sigma(agg_all, agg_all)
    rms = float(np.sqrt((X.std(0) ** 2).mean()))
    t0 = time.time()
    recs = []
    for r in range(r_power):
        rng = np.random.default_rng(SEED0 + off + 100000 + 1000 * r)
        u = rng.normal(size=X.shape[1])
        u /= np.linalg.norm(u)
        # row-split a_agg is recomputed only for provenance of the published cell
        idx = rng.permutation(n)
        h = n // 2
        XA, XB = X[idx[:h]], X[idx[h:2 * h]]
        a_agg = {}
        for delta in DELTAS:
            a_agg[delta] = bool(mmdagg_test(
                XA, XB + delta * rms * u, B1=B1, B2=B2, n_grid=N_GRID,
                seed=SEED0 + off + r + 900000)["reject"])
        # group-split d cells: this is the caliber used in tab:power-app
        XA2, gA, XB2, gB = W3.equalize_by_groups(X, g, rng)
        dA = W3.aggregate(XA2, gA)
        iB = np.where(np.isin(g, gB))[0]
        ugB = np.unique(g[iB])
        for delta in DELTAS:
            XBs = X[iB] + delta * rms * u
            dBs = np.vstack([XBs[g[iB] == un].mean(0) for un in ugB])
            if len(dBs) != len(dA):                  # legacy d needs equal n
                m0 = min(len(dA), len(dBs))
                dA_e = dA[rng.choice(len(dA), m0, replace=False)]
                dB_e = dBs[rng.choice(len(dBs), m0, replace=False)]
            else:
                dA_e, dB_e = dA, dBs
            seed = SEED0 + off + r + 800000
            r_multi = mmdagg_test(dA, dBs, B1=B1, B2=B2,
                                  n_grid=N_GRID, seed=seed)
            r_single = single_bw_perm_test(dA, dBs, seed=seed)
            rr = mmd_nammd_equal(dA_e, dB_e, sigma_agg)
            r_asym = bool(dct_reject(rr["nammd"], rr["se_nammd"],
                                     0.0, ALPHA)[0])
            recs.append(dict(dataset=label, rep=r, delta=delta,
                             n_agg=len(dA), n_agg_b=len(dBs),
                             h_med=r_single["h"],
                             rej_asym=int(r_asym),
                             rej_single=int(r_single["reject"]),
                             rej_multi=int(r_multi["reject"]),
                             rej_a_agg=int(a_agg[delta]),
                             p_single=float(r_single["pval"]),
                             u_single=float(r_single["u_hat"]),
                             u_multi=float(r_multi["u_hat"])))
    df = pd.DataFrame(recs)
    info = dict(dataset=label, n=n, n_groups=len(np.unique(g)),
                offset=off, r_power=r_power, sec=round(time.time() - t0, 1),
                h_median_across_reps=float(df["h_med"].median()),
                h_min=float(df["h_med"].min()), h_max=float(df["h_med"].max()))
    return df, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--r-power", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    names = [s.strip() for s in args.datasets.split(",") if s.strip()]
    tag = args.tag or (f"_R{args.r_power}" if args.r_power != 100 else "")

    # published R=100 counts, used only as a cross-check (never overwritten)
    pub_path = os.path.join(PROJ, "output_nammd_exp", "w3_formal_20261030",
                            "w3_typeI_9datasets_R200_mmdagg.csv")
    pub = pd.read_csv(pub_path) if os.path.exists(pub_path) else None

    all_recs, summary, rows = [], {}, []
    for name in names:
        df, info = run_dataset(name, args.r_power)
        all_recs.append(df)
        dsum = {}
        for delta in DELTAS:
            sub = df[np.isclose(df["delta"], delta)]
            a = sub["rej_asym"].to_numpy()
            s = sub["rej_single"].to_numpy()
            m = sub["rej_multi"].to_numpy()
            st = paired_ratio(m, s, n_boot=args.n_boot)
            st["n_asym"] = int(a.sum())
            st["power_asym"] = float(a.mean())
            st["fisher_p_asym_vs_multi_greater"] = fisher_asym_vs_multi(a, m)
            den = st["power_multi"] - st["power_asym"]
            # fraction of the published total gain (multi minus asymptotic)
            # that remains once calibration is matched as permutation
            st["aggregation_fraction_of_gain"] = (
                float((st["power_multi"] - st["power_single"]) / den)
                if den > 0 else None)
            st["reproduced_published"] = None
            if pub is not None and args.r_power == 100:
                prow = pub[pub["dataset"] == info["dataset"]]
                if len(prow):
                    pv = prow.iloc[0]
                    ca = int(pv[f"d_asym_pow{delta:.2f}"])
                    cm = int(pv[f"d_agg_pow{delta:.2f}"])
                    st["reproduced_published"] = dict(
                        published_asym=ca, recomputed_asym=int(a.sum()),
                        published_multi=cm, recomputed_multi=int(m.sum()),
                        exact=(ca == int(a.sum()) and cm == int(m.sum())))
            dsum[f"delta_{delta:.2f}"] = st
            rows.append(dict(dataset=info["dataset"], delta=delta,
                             n_rep=args.r_power, n_asym=int(a.sum()),
                             n_single=st["n_single"], n_multi=st["n_multi"],
                             power_asym=st["power_asym"],
                             power_single=st["power_single"],
                             power_multi=st["power_multi"],
                             ratio_multi_over_single=st["ratio_multi_over_single"],
                             ratio_ci95_lo=st["ratio_ci95"][0],
                             ratio_ci95_hi=st["ratio_ci95"][1],
                             mcnemar_p_greater=st["mcnemar_p_greater"],
                             fisher_p_multi_vs_single=st["fisher_p_greater"],
                             fisher_p_asym_vs_multi=st["fisher_p_asym_vs_multi_greater"],
                             h_med=info["h_median_across_reps"],
                             aggregation_fraction_of_gain=st["aggregation_fraction_of_gain"]))
        summary[info["dataset"]] = dict(info=info, deltas=dsum)
        print(f"[{info['dataset']}] {info['sec']}s  " +
              " ".join(f"d={k[-4:]}:A/S/M={v['n_asym']}/{v['n_single']}/{v['n_multi']}"
                       for k, v in dsum.items()), flush=True)

    rep = pd.concat(all_recs, ignore_index=True)
    tab = pd.DataFrame(rows)
    rep.to_csv(os.path.join(OUTDIR, f"single_bandwidth_control_replicates{tag}.csv"),
               index=False)
    tab.to_csv(os.path.join(OUTDIR, f"single_bandwidth_control{tag}.csv"),
               index=False)
    payload = dict(
        experiment="review11_P2_1_single_bandwidth_permutation_matched_control",
        generated_by="code/repro_audit/single_bandwidth_control.py",
        question="Does the 3-17x power gain survive when calibration is held fixed as permutation and only bandwidth aggregation is removed?",
        protocol=dict(
            source="w3_mmdagg.py formal power loop, group-split d cells",
            alpha=ALPHA, seed0=SEED0, deltas=list(DELTAS),
            B1=B1, B2=B2, B3=B3, n_grid=N_GRID,
            calibration="permutation + bisection level correction, identical for single and multi bandwidth",
            single_bandwidth_rule="h = median(adaptive_bandwidths(X,Y,n_grid=10)) on the same split",
            paired=True, bootstrap_reps=N_BOOT, bootstrap_seed=BOOT_SEED,
            ratio_ci_convention="paired percentile bootstrap over replicates; bootstrap denominator floored at 1/R, point ratio unsmoothed",
            data_dependency="slag/iron need the local restricted workspace; seven public CSVs fall back to <project_root>/nammd_exp/w3/data"),
        published_table="paper_icml2027/main.tex tab:power-app (R=100 per cell)",
        datasets=summary,
        note="Asymptotic cell is cell d_asym; multi is cell d_agg; single is the new matched control. No published number was edited.")
    with open(os.path.join(OUTDIR, f"single_bandwidth_control{tag}.json"),
              "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(tab.round(4).to_string(index=False))
    print("wrote", OUTDIR)


if __name__ == "__main__":
    main()
