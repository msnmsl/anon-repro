# -*- coding: utf-8 -*-
"""Review-14 re-analysis: LODO validation of the zero-drift keep recipe
and propagation of sub-seed parameter uncertainty.

Inputs (read-only): expansion4/sweep_percell_expanded.csv (21600 rows)
                    expansion4/w1_pairs_expanded.csv      (150 rows)
                    expansion4/sweep_expanded_meta.json
Outputs: lodo/results.json, lodo/lodo_cells.csv, lodo/lodo_pairs_pred.csv
         plus the markdown report assembled by write_report.py.

No shipped script and no main.tex is modified.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

T0 = time.time()
SUPP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BASE = os.path.join(SUPP, "results", "repro_audit", "expansion4")
OUT = os.path.join(SUPP, "results", "repro_audit", "lodo")
os.makedirs(OUT, exist_ok=True)

C4_3 = 0.8862                                  # E[s]/sigma, 3-sample SD
H_TAU = 0.10
T_SUM = stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4)
DATASETS = ["concrete", "airfoil", "diabetes", "energy",
            "realestate", "wine_red", "yacht"]
INFORMATIVE = ["concrete", "airfoil", "diabetes", "realestate", "wine_red"]
NGRID = [80, 150, 300, 600]
SEED = 20261215
B = 5000                                        # >= 2000 per assignment

meta = json.load(open(os.path.join(BASE, "sweep_expanded_meta.json"), encoding="utf-8"))
SIZES = {d: meta["sizes"][d] for d in DATASETS}


# ------------------------------------------------------------------ verdicts --
def verdict(sub: pd.DataFrame) -> dict:
    """Exact copy of end_to_end_public.verdict_from_percell + mean MAE vector."""
    piv = (sub.pivot_table(index=["split", "fold"], columns="model",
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
            for i, f1 in enumerate(ranks.index)
            for f2 in ranks.index[i + 1:]]
    return dict(best=str(best), band=int(band), tau=float(np.mean(taus)),
                delta_star=float(delta), mae=m.to_dict())


t_read = time.time()
pc = pd.read_csv(os.path.join(BASE, "sweep_percell_expanded.csv"))
pr = pd.read_csv(os.path.join(BASE, "w1_pairs_expanded.csv"), dtype={"sub_seed": str})
A = pr[pr.pair_type == "A"].copy()

V = {}
for (ds, n, s), sub in pc.groupby(["dataset", "n", "sub_seed"]):
    V[(ds, int(n), int(s))] = verdict(sub)
t_verdict = time.time()

# ---------------------------------------------------------- cell-level table --
MODELS = sorted({c for v in V.values() for c in v["mae"]})
cells = []
for ds in DATASETS:
    sizes = SIZES[ds]
    n_full = max(sizes)
    for n in sizes:
        if n >= n_full:                       # full-size cells carry no noise
            continue
        v3 = [V[(ds, n, s)] for s in (0, 1, 2)]
        mae = pd.DataFrame([v["mae"] for v in v3])[MODELS]
        m_avg = mae.mean()
        order = m_avg.sort_values()
        d12 = float(order.iloc[1] - order.iloc[0])
        bands = [v["band"] for v in v3]
        taus = [v["tau"] for v in v3]
        p_band = float(np.mean([abs(bands[i] - bands[j]) <= 1
                                for i in range(3) for j in range(i + 1, 3)]))
        sd_M = [float(mae[c].std(ddof=1)) for c in MODELS]
        sd_tau = float(np.std(taus, ddof=1))
        obs = A[(A.dataset == ds) & (A.n_P == n)].keep_all
        cells.append(dict(dataset=ds, n=int(n), d12=d12, p_band=p_band,
                          bands=tuple(bands), taus=tuple(taus),
                          sd_M=sd_M, sd_tau=sd_tau,
                          mae=mae.to_numpy(),          # (3, M)
                          band_arr=np.array(bands), tau_arr=np.array(taus),
                          obs_keep=float(obs.mean()) if len(obs) else np.nan,
                          n_pairs=int(len(obs))))
C = pd.DataFrame([{k: v for k, v in c.items()
                   if k not in ("mae", "band_arr", "tau_arr")} for c in cells])
NCELL = len(cells)

# ---- observed rates ---------------------------------------------------------
obs_ds = A.groupby("dataset").keep_all.agg(["mean", "sum", "count"])
obs_pooled = float(A.keep_all.mean())
obs_arch = float(A[A.dataset.isin(["concrete", "airfoil", "diabetes"])].keep_all.mean())
obs_inf = float(A[A.dataset.isin(INFORMATIVE)].keep_all.mean())


# -------------------------------------------------------------- recipe fit ---
def fit_sigma(train_datasets):
    """Pooled RMS of cell-internal sub-seed SDs / c4, by n (original recipe)."""
    sig_n, sig_tau = {}, {}
    for n in NGRID:
        sds = [s for c in cells if c["dataset"] in train_datasets
               and c["n"] == n for s in c["sd_M"] if s > 0]
        tds = [c["sd_tau"] for c in cells if c["dataset"] in train_datasets
               and c["n"] == n and c["sd_tau"] > 0]
        sig_n[n] = float(np.sqrt(np.mean(np.square(sds))) / C4_3) if sds else np.nan
        sig_tau[n] = float(np.sqrt(np.mean(np.square(tds))) / C4_3) if tds else np.nan
    return sig_n, sig_tau


def fit_band(train_datasets, sig_n):
    """Two calibration variants for the non-parametric band channel."""
    tr = [c for c in cells if c["dataset"] in train_datasets]
    const = float(np.mean([c["p_band"] for c in tr]))
    x = np.array([c["d12"] / sig_n[c["n"]] for c in tr])
    y = np.array([c["p_band"] for c in tr])
    slope, intercept = np.polyfit(x, y, 1)       # LPM; clipped at predict time
    return dict(const=const, slope=float(slope), intercept=float(intercept),
                x_train=float(np.mean(x)), r2=float(np.corrcoef(x, y)[0, 1] ** 2))


def predict(train_datasets, band_model="lpm", predict_datasets=None):
    """Fit sigma/band on train_datasets, predict p_joint for predict_datasets."""
    sig_n, sig_tau = fit_sigma(train_datasets)
    bf = fit_band(train_datasets, sig_n)
    if predict_datasets is None:
        predict_datasets = train_datasets
    rows = []
    for c in cells:
        if c["dataset"] not in predict_datasets:
            continue
        pb = stats.norm.cdf(c["d12"] / (np.sqrt(2) * sig_n[c["n"]]))
        pt = 2 * stats.norm.cdf(H_TAU / (np.sqrt(2) * sig_tau[c["n"]])) - 1
        if band_model == "cell":
            # faithful in-sample recipe: the cell's own 3-sub-seed band rate
            pband = c["p_band"]
        elif band_model == "const":
            pband = bf["const"]
        else:
            pband = float(np.clip(bf["intercept"] + bf["slope"] *
                                  c["d12"] / sig_n[c["n"]], 0, 1))
        pj = pb * pband * pt
        rows.append(dict(dataset=c["dataset"], n=c["n"], d12=c["d12"],
                         sigma_n=sig_n[c["n"]], sigma_tau=sig_tau[c["n"]],
                         p_best=float(pb), p_band=float(pband),
                         p_tau=float(pt), p_joint=float(pj),
                         obs_keep=c["obs_keep"],
                         train_set="|".join(sorted(train_datasets))))
    return pd.DataFrame(rows), sig_n, sig_tau, bf


# ---- in-sample (all 7); also archived 3-cell scope ---------------------------
# "cell" = faithful reproduction of the shipped recipe (uses each cell's own
# 3-sub-seed band rate). "lpm"/"const" are out-of-sample band calibrations.
P_all, sig_all, stau_all, bf_all = predict(DATASETS, "cell")
P_all_lpm, _, _, _ = predict(DATASETS, "lpm")
P_all_c, _, _, bf_const = predict(DATASETS, "const")
pred_pooled_all = float(P_all.p_joint.mean())
pred_pooled_all_lpm = float(P_all_lpm.p_joint.mean())
pred_pooled_all_c = float(P_all_c.p_joint.mean())
P_old, sn_old, st_old, _ = predict(["concrete", "airfoil", "diabetes"], "cell")
pred_pooled_old = float(P_old.p_joint.mean())

# ---- LODO on 7 and on the 5 informative datasets ----------------------------
def lodo(datasets, band_model="lpm", train_pool=None):
    recs = []
    for h in datasets:
        tr = [d for d in (train_pool if train_pool is not None else datasets) if d != h]
        P, sn, st, bf = predict(tr, band_model, predict_datasets=[h])
        ph = float(P.p_joint.mean())
        ob = float(obs_ds.loc[h, "mean"])
        recs.append(dict(heldout=h, train=",".join(tr), pred=ph, obs=ob,
                         diff=ph - ob, abs_err=abs(ph - ob),
                         n_pairs=int(obs_ds.loc[h, "count"]),
                         sigma_n_80=sn[80], sigma_tau_80=st[80],
                         p_band_const=bf["const"], band_slope=bf["slope"]))
    return pd.DataFrame(recs)


LODO7 = lodo(DATASETS, "lpm")
LODO7c = lodo(DATASETS, "const")
LODO5 = lodo(INFORMATIVE, "lpm")
LODO5c = lodo(INFORMATIVE, "const")
LODO3 = lodo(["concrete", "airfoil", "diabetes"], "lpm")
LODO3c = lodo(["concrete", "airfoil", "diabetes"], "const")
# sensitivity: fit on the 5 informative datasets only, predict energy/yacht too
LODO_5train_all = lodo(["energy", "yacht"], "lpm", train_pool=INFORMATIVE)

# --------------------------------------------------- sub-seed bootstrap CI ----
# Resample each cell's 3 sub-seeds WITH REPLACEMENT; recompute sigma_n,
# sigma_tau, d12 (gap of the two SMALLEST mean MAEs), p_band, and p_joint.
# B draws are shared across all cells so the pooled CI retains the dependence
# induced by the shared sigma_n / sigma_tau estimates.
n_by_cell = np.array([c["n"] for c in cells])
mae_stack = np.stack([c["mae"] for c in cells])          # (NCELL,3,M)
tau_stack = np.stack([c["tau_arr"] for c in cells])      # (NCELL,3)
band_stack = np.stack([c["band_arr"] for c in cells])    # (NCELL,3)
corr = np.sqrt(3.0 / 2.0)   # 3-seed SD resampling is downward-biased by sqrt(2/3)


def _seed_boot(cell_ix, sig_fallback, stau_fallback, B=B, seed=SEED, scale=1.0):
    """Return (B x ncell) joint draws and (B,) pooled draws for a cell subset."""
    ix_all = np.asarray(cell_ix, int)
    ns = n_by_cell[ix_all]
    nb = len(ix_all)
    nset = sorted(set(int(x) for x in ns))
    nix = {n: np.where(ns == n)[0] for n in nset}
    rng = np.random.default_rng(seed)
    M = mae_stack.shape[2]
    dj = np.empty((B, nb))
    dp = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, 3, size=(nb, 3))
        mb = np.take_along_axis(mae_stack[ix_all], pick[:, :, None], axis=1)
        tb = np.take_along_axis(tau_stack[ix_all], pick, axis=1)
        bb = np.take_along_axis(band_stack[ix_all], pick, axis=1)
        sdm = mb.std(axis=1, ddof=1) * scale
        sdt = tb.std(axis=1, ddof=1) * scale
        sn, st = {}, {}
        for n in nset:
            v = sdm[nix[n]][sdm[nix[n]] > 0]
            w = sdt[nix[n]][sdt[nix[n]] > 0]
            sn[n] = float(np.sqrt(np.mean(v ** 2)) / C4_3) if len(v) else sig_fallback[n]
            st[n] = float(np.sqrt(np.mean(w ** 2)) / C4_3) if len(w) else stau_fallback[n]
        mbar = mb.mean(axis=1)
        part = np.partition(mbar, 1, axis=1)[:, :2]   # two SMALLEST mean-MAE models
        d12b = part[:, 1] - part[:, 0]
        pband_b = sum((np.abs(bb[:, i] - bb[:, j]) <= 1).astype(float) / 3
                      for i, j in ((0, 1), (0, 2), (1, 2)))
        svec = np.array([sn[int(n)] for n in ns])
        tvec = np.array([st[int(n)] for n in ns])
        pbest_b = stats.norm.cdf(d12b / (np.sqrt(2) * svec))
        ptau_b = 2 * stats.norm.cdf(H_TAU / (np.sqrt(2) * tvec)) - 1
        pj = pbest_b * pband_b * ptau_b
        dj[b] = pj
        dp[b] = pj.mean()
    return dj, dp


def _scope_boot(scope):
    ix = [i for i, c in enumerate(cells) if c["dataset"] in scope]
    # point sigma for this scope (used only as fallback for degenerate draws)
    sp = fit_sigma(scope)[0]
    tp = fit_sigma(scope)[1]
    dj, dp = _seed_boot(ix, sp, tp, scale=1.0)
    djc, dpc = _seed_boot(ix, sp, tp, scale=corr)
    pt = float(predict(scope, "cell")[0].p_joint.mean())
    out = dict(
        n_cells=len(ix),
        point=pt,
        boot_mean=float(dp.mean()), boot_median=float(np.median(dp)),
        ci=[float(np.percentile(dp, 2.5)), float(np.percentile(dp, 97.5))],
        ci_corrected=[float(np.percentile(dpc, 2.5)),
                      float(np.percentile(dpc, 97.5))],
        boot_mean_corrected=float(dpc.mean()),
        covers_point=bool(np.percentile(dp, 2.5) <= pt <= np.percentile(dp, 97.5)),
        covers_point_corrected=bool(np.percentile(dpc, 2.5) <= pt <= np.percentile(dpc, 97.5)),
    )
    return out, dj, djc, ix


BOOT_ALL, draws_joint, draws_joint_corr, all_ix = _scope_boot(DATASETS)
BOOT_OLD, _, _, old_ix = _scope_boot(["concrete", "airfoil", "diabetes"])
BOOT_INF, _, _, inf_ix = _scope_boot(INFORMATIVE)
draws_pool = draws_joint.mean(axis=1)
draws_pool_corr = draws_joint_corr.mean(axis=1)
sn_draw = {n: np.array([np.nan]) for n in NGRID}  # diagnostic only (all-7 point sigma)
ci_pool = BOOT_ALL["ci"]
ci_pool_corr = BOOT_ALL["ci_corrected"]

cell_ci = []
for k, i in enumerate(all_ix):
    c = cells[i]
    lo, hi = np.percentile(draws_joint[:, k], [2.5, 97.5])
    loc, hic = np.percentile(draws_joint_corr[:, k], [2.5, 97.5])
    cell_ci.append(dict(dataset=c["dataset"], n=c["n"],
                        point=float(P_all.iloc[i].p_joint), obs=c["obs_keep"],
                        lo=float(lo), hi=float(hi),
                        lo_corr=float(loc), hi_corr=float(hic),
                        covers=bool(lo <= c["obs_keep"] <= hi),
                        covers_corr=bool(loc <= c["obs_keep"] <= hic)))
CELLCI = pd.DataFrame(cell_ci)

# ---- assemble machine-readable results --------------------------------------
res = dict(
    timing=dict(total_s=round(time.time() - T0, 2),
                read_s=round(t_read - T0, 2),
                verdict_s=round(t_verdict - t_read, 2),
                lodo_s=None, bootstrap_s=None),
    data=dict(percell_rows=int(len(pc)), pairs_rows=int(len(pr)),
              typeA_pairs=int(len(A)), cells=NCELL, models=len(MODELS),
              sweep_original_s=meta.get("elapsed_s")),
    sigma_all=dict(sigma_n=sig_all, sigma_tau=stau_all),
    band_fit_all=bf_all, band_fit_const=bf_const,
    in_sample=dict(pred_all7=pred_pooled_all,
                   pred_all7_lpm=pred_pooled_all_lpm,
                   pred_all7_const=pred_pooled_all_c,
                   pred_arch3=pred_pooled_old,
                   obs_all7=obs_pooled, obs_arch3=obs_arch, obs_informative=obs_inf,
                   err_all7=pred_pooled_all - obs_pooled,
                   err_arch3=pred_pooled_old - obs_arch,
                   sigma_arch3_n={n: round(v, 5) for n, v in sn_old.items()},
                   sigma_arch3_tau={n: round(v, 5) for n, v in st_old.items()}),
    lodo7=LODO7.to_dict("records"),
    lodo7_const=LODO7c.to_dict("records"),
    lodo3=LODO3.to_dict("records"),
    lodo3_const=LODO3c.to_dict("records"),
    lodo5=LODO5.to_dict("records"),
    lodo5_const=LODO5c.to_dict("records"),
    lodo_5train_energy_yacht=LODO_5train_all.to_dict("records"),
    bootstrap=dict(B=B, seed=SEED, pooled_point=pred_pooled_all,
                   pooled_ci=ci_pool, pooled_ci_corrected=ci_pool_corr,
                   pooled_boot_mean=float(draws_pool.mean()),
                   pooled_boot_median=float(np.median(draws_pool)),
                   pooled_boot_mean_corrected=float(draws_pool_corr.mean()),
                   pooled_sd=float(draws_pool.std(ddof=1)),
                   all7=BOOT_ALL, archived3=BOOT_OLD, informative5=BOOT_INF,
                   obs_all7=obs_pooled, obs_arch3=obs_arch, obs_informative=obs_inf,
                   covers_obs=bool(ci_pool[0] <= obs_pooled <= ci_pool[1]),
                   covers_obs_corrected=bool(ci_pool_corr[0] <= obs_pooled <= ci_pool_corr[1]),
                   covers_arch3=bool(BOOT_OLD["ci"][0] <= obs_arch <= BOOT_OLD["ci"][1]),
                   covers_arch3_corrected=bool(BOOT_OLD["ci_corrected"][0] <= obs_arch
                                               <= BOOT_OLD["ci_corrected"][1]),
                   cell_cover_rate=float(CELLCI.covers.mean()),
                   cell_cover_rate_corrected=float(CELLCI.covers_corr.mean())),
    )

C.to_csv(os.path.join(OUT, "lodo_cells.csv"), index=False)
P_all.to_csv(os.path.join(OUT, "lodo_pred_in_sample.csv"), index=False)
LODO7.to_csv(os.path.join(OUT, "lodo_by_dataset.csv"), index=False)
CELLCI.to_csv(os.path.join(OUT, "lodo_bootstrap_cells.csv"), index=False)
json.dump(res, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False, default=float)

# quick console audit
print("TIMING total_s", res["timing"]["total_s"])
print("SIGMA all", {n: round(v, 5) for n, v in sig_all.items()})
print("BAND fit lpm", bf_all, "const", round(bf_const["const"], 4))
print("IN-SAMPLE pred7(cell) %.4f pred7(lpm) %.4f pred7(const) %.4f obs7 %.4f | pred3 %.4f obs3 %.4f" %
      (pred_pooled_all, pred_pooled_all_lpm, pred_pooled_all_c,
       obs_pooled, pred_pooled_old, obs_arch))
print("ARCH3 sigma_n", {n: round(v, 4) for n, v in sn_old.items()},
      "sigma_tau", {n: round(v, 4) for n, v in st_old.items()})
print("LODO7\n", LODO7.round(4).to_string(index=False))
print("MAE7 lpm %.4f const %.4f | MAE5 lpm %.4f const %.4f" %
      (LODO7.abs_err.mean(), LODO7c.abs_err.mean(),
       LODO5.abs_err.mean(), LODO5c.abs_err.mean()))
print("BOOT pooled point %.4f CI %s corr %s covers %s cell_cover %.3f" %
      (pred_pooled_all, [round(x, 4) for x in ci_pool],
       [round(x, 4) for x in ci_pool_corr],
       res["bootstrap"]["covers_obs"], res["bootstrap"]["cell_cover_rate"]))
