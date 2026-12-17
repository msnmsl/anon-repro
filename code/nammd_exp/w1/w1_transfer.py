# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""W1 (handover B3+B4): verdict-transfer bridge and the epsilon* protocol.

Question: does a distributional closeness distance between a reference
dataset P and a new dataset Q predict whether the model-comparison verdict
measured on P still holds on Q?

Pair types (all same-domain, real gradients):
  B  full-vs-subsample : P = full rows, Q = one sweep subsample
     (sizes 80/150/300/600, sub_seeds 0-2, exact reproduction of the
      RandomState(5000+s).choice draws that produced sweep_percell.csv).
  A  same-size draws   : P, Q = two independent subsamples of the same cell
     (distance ~ 0 anchor; quantifies the protocol's verdict noise floor).
  C  iron perturbations: P = baseline, Q = X4 condition; distance from the
     pilot x4 pipeline (sample-mean PCA-feature NAMMD), verdict = |dMAE| <=
     delta_tol (0.03 wt%, W4's tolerance).

Verdict per cell recomputed from sweep_percell.csv exactly as the shipped
_sweep_paired.py does, but per sub_seed: fold-mean MAE (mean over the 5
splits), band = paired-t rule |t| <= t_.975,4, Delta* = T(4df)*med_sd/sqrt(5),
tau = mean Kendall tau over fold-ranking pairs.

Distances for B/A: group-aggregated points (W3 calibration), then
  nammd_agg  asymptotic NAMMD at sigma_agg (equalized sizes)
  exc_max    MMDAgg max standardized MMD^2 (bandwidth-free evidence score)
  min_p      MMDAgg min per-bandwidth permutation p-value
epsilon* analysis (B4): sweep-domain keep-rate curves K(eps), leave-one-
dataset-out epsilon*, sensitivity to the target rate and the distance metric.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, P("nammd_exp"))
sys.path.insert(0, P("nammd_exp/w3"))
from nammd_core import mmd_nammd_equal, median_sigma
from mmdagg_core import mmdagg_test
import w3_typei as W3                       # load_public + aggregate

MANU = P("external/slag_manuscript")
OUT = P("output_nammd_exp/w1_20261030")
os.makedirs(OUT, exist_ok=True)
T_SUM = stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4)     # = 3.7174
SIZES = {"concrete": [80, 150, 300, 600, 1030],
         "airfoil": [80, 150, 300, 600, 1503],
         "diabetes": [80, 150, 300, 442]}
DELTA_TOL_IRON = 0.03                                     # wt%, W4 protocol


# ---------------------------------------------------------------- verdicts ----
def verdict_from_percell(sub):
    piv = (sub.pivot_table(index=["split", "fold"], columns="model",
                           values="mae_sd", aggfunc="mean")
              .groupby(level="fold").mean())
    assert piv.notna().all().all() and len(piv) == 5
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
    ranks = piv.rank(axis=1)                               # per-fold model ranks
    taus = [stats.kendalltau(ranks.loc[f1], ranks.loc[f2]).statistic
            for i, f1 in enumerate(ranks.index)
            for f2 in ranks.index[i + 1:]]
    return dict(best=str(best), band=int(band), delta_star=float(delta),
                tau=float(np.mean(taus)))


def verdict_table():
    pc = pd.read_csv(MANU + r"\_data\crossdomain_out\sweep_percell.csv")
    out = {}
    for (ds, n, s), sub in pc.groupby(["dataset", "n", "sub_seed"]):
        out[(ds, int(n), int(s))] = verdict_from_percell(sub)
    return out


# --------------------------------------------------------------- distances ----
def agg_distance(X, g, rows_P, rows_Q, seed):
    """Group-aggregated distance between the row sets rows_P and rows_Q."""
    gp = g[rows_P]
    P = np.vstack([X[rows_P][gp == u].mean(0) for u in np.unique(gp)])
    gq = g[rows_Q]
    Q = np.vstack([X[rows_Q][gq == u].mean(0) for u in np.unique(gq)])
    sigma_agg = median_sigma(P, Q)
    rng = np.random.default_rng(seed)
    m = min(len(P), len(Q))
    Pi = rng.choice(len(P), m, replace=False) if len(P) > m else np.arange(len(P))
    Qi = rng.choice(len(Q), m, replace=False) if len(Q) > m else np.arange(len(Q))
    rr = mmd_nammd_equal(P[Pi], Q[Qi], sigma_agg)
    ragg = mmdagg_test(P, Q, B1=299, B2=99, n_grid=10, seed=seed)
    return dict(nammd_agg=rr["nammd"], exc_max=ragg["exc_max"],
                min_p=ragg["min_p"], n_P_agg=len(P), n_Q_agg=len(Q))


def cmp_verdicts(vp, vq):
    return dict(best_match=vp["best"] == vq["best"],
                band_P=vp["band"], band_Q=vq["band"],
                band_ratio=vq["band"] / max(vp["band"], 1),
                d_tau=abs(vq["tau"] - vp["tau"]),
                ds_ratio=vq["delta_star"] / max(vp["delta_star"], 1e-12),
                keep_best=vp["best"] == vq["best"],
                keep_band=abs(vq["band"] - vp["band"]) <= 1,
                keep_tau=abs(vq["tau"] - vp["tau"]) <= 0.10)


# -------------------------------------------------------------------- main ----
def main():
    VT = verdict_table()
    rows = []
    for ds, sizes in SIZES.items():
        X, g, label = W3.load_public(ds)
        n_full = len(X)
        sub_idx = {}
        for s in range(3):
            for nw in sizes:
                if nw >= n_full:
                    continue
                rs = np.random.RandomState(5000 + s)
                sub_idx[(nw, s)] = rs.choice(n_full, nw, replace=False)
        vP = VT[(ds, n_full, 0)]
        # B: full vs subsample (same sub_seed pairing; full-cell runs are
        # identical across sub_seeds, so vP is shared)
        for (nw, s), idx in sorted(sub_idx.items()):
            vQ = VT[(ds, nw, s)]
            dist = agg_distance(X, g, np.arange(n_full), idx,
                                seed=70000 + s * 100 + nw)
            rows.append(dict(dataset=ds, pair_type="B", n_P=n_full, n_Q=nw,
                             sub_seed=s, **dist, **cmp_verdicts(vP, vQ)))
        # A: same-size independent draws (noise floor at distance ~ 0)
        for nw in sizes:
            if nw >= n_full:
                continue
            for s1, s2 in ((0, 1), (0, 2), (1, 2)):
                if (nw, s1) not in sub_idx or (nw, s2) not in sub_idx:
                    continue
                v1, v2 = VT[(ds, nw, s1)], VT[(ds, nw, s2)]
                dist = agg_distance(X, g, sub_idx[(nw, s1)], sub_idx[(nw, s2)],
                                    seed=80000 + s1 * 100 + s2 * 10 + nw)
                rows.append(dict(dataset=ds, pair_type="A", n_P=nw, n_Q=nw,
                                 sub_seed=f"{s1}{s2}", **dist,
                                 **cmp_verdicts(v1, v2)))
        print(f"[{ds}] pairs so far: {len(rows)}", flush=True)

    df = pd.DataFrame(rows)
    keep = df[["keep_best", "keep_band", "keep_tau"]].all(axis=1)
    df["keep_all"] = keep
    df.to_csv(os.path.join(OUT, "w1_pairs.csv"), index=False)

    # ---- iron gradient from the pilot X4 table ------------------------------
    x4 = pd.read_csv(P("output_nammd_exp/x4_domain_error.csv"))
    iron = x4[["condition", "nammd_mean", "delta_sample_mae", "sample_mae"]].copy()
    iron["keep_all"] = iron["delta_sample_mae"].abs() <= DELTA_TOL_IRON
    iron["pair_type"] = "C"
    iron["dataset"] = "iron_vision"
    iron.to_csv(os.path.join(OUT, "w1_iron.csv"), index=False)

    # ---- keep-rate curves + epsilon* ----------------------------------------
    lines = []

    def curve(d, keepc, metric):
        d = d.sort_values(metric)
        eps = np.unique(d[metric].to_numpy())
        out = []
        for e in eps:
            sel = d[metric] <= e
            out.append((e, keepc[sel].mean(), int(sel.sum())))
        return out


        # sweep gradient (type B): composite and component-wise keep curves
    B = df[df.pair_type == "B"]
    for metric in ("nammd_agg", "exc_max"):
        for comp in ("keep_all", "keep_best", "keep_band", "keep_tau"):
            c = curve(B, B[comp].to_numpy(), metric)
            head = c[0] if c else (float("nan"), float("nan"), 0)
            tail = c[-1] if c else (float("nan"), float("nan"), 0)
            lines.append(f"== sweep B, {metric}, {comp}: smallest-eps keep={head[1]:.3f} "
                         f"(n={head[2]})  widest-eps keep={tail[1]:.3f} (n={tail[2]}) ==")
        c = curve(B, B["keep_all"].to_numpy(), metric)
        for e, kr, cov in c:
            lines.append(f"  eps={e:+.4f}  keep_all={kr:.3f}  n={cov}")
    A = df[df.pair_type == "A"]
    lines.append(f"== noise floor (type A, distance~0): keep_all="
                 f"{A['keep_all'].mean():.3f}  keep_best={A['keep_best'].mean():.3f} "
                 f"keep_band={A['keep_band'].mean():.3f} keep_tau={A['keep_tau'].mean():.3f} "
                 f"(nammd_agg max={A['nammd_agg'].max():.4f}) ==")
    lines.append(f"== iron (type C, own scale): keep_rate={iron['keep_all'].mean():.3f} "
                 f"at delta_tol={DELTA_TOL_IRON}; keep vs nammd_mean:")
    for _, r in iron.sort_values("nammd_mean").iterrows():
        lines.append(f"  {r['condition']:22s} nammd={r['nammd_mean']:+.4f} "
                     f"dMAE={r['delta_sample_mae']:+.4f} keep={int(r['keep_all'])}")

    # ---- Spearman summaries: does distance predict verdict preservation? ----
    lines.append("")
    lines.append("== Spearman rho(distance, keep) by domain ==")
    for dom, sub in [("sweep B (all)", B)] + [
            (f"sweep B {ds}", B[B.dataset == ds]) for ds in sorted(B.dataset.unique())]:
        for metric in ("nammd_agg", "exc_max"):
            for comp in ("keep_all", "keep_best"):
                rho = stats.spearmanr(sub[metric], sub[comp].astype(float))[0]
                lines.append(f"  {dom:18s} {metric:10s} x {comp:9s}: rho={rho:+.3f} (n={len(sub)})")
    ir_rho = stats.spearmanr(iron["nammd_mean"], iron["keep_all"].astype(float))[0]
    ir_rho2 = stats.spearmanr(iron["nammd_mean"], iron["delta_sample_mae"].abs())[0]
    lines.append(f"  iron (type C)      nammd_mean x keep_all    : rho={ir_rho:+.3f} (n={len(iron)})")
    lines.append(f"  iron (type C)      nammd_mean x |dMAE|      : rho={ir_rho2:+.3f}")

    # ---- iron-domain epsilon* (the clean deployment gradient) ---------------
    ir = iron.sort_values("nammd_mean")
    keep_flags = ir["keep_all"].to_numpy()
    viol = ir[~ir["keep_all"]]
    if len(viol):
        e_star = viol["nammd_mean"].min()
        sel = ir[ir["nammd_mean"] <= e_star]
        lines.append("")
        lines.append(f"== iron epsilon*: smallest violating distance = {e_star:.4f}; "
                     f"keep-rate below it = {sel['keep_all'].mean():.3f} "
                     f"(n={len(sel)}, violations above: {len(viol)}) ==")

    # ---- leave-one-dataset-out epsilon* on the sweep domain -----------------
    def eps_star(pairs, metric, target, min_cov=6):
        c = curve(pairs, pairs["keep_all"].to_numpy(), metric)
        ok = [e for e, kr, cov in c if kr >= target and cov >= min_cov]
        return min(ok) if ok else None

    lines.append("")
    lines.append("== leave-one-dataset-out epsilon* (sweep type-B, metric, target) ==")
    for metric in ("nammd_agg", "exc_max"):
        for target in (0.8, 0.9):
            held = []
            for ds in sorted(B.dataset.unique()):
                tr, te = B[B.dataset != ds], B[B.dataset == ds]
                e = eps_star(tr, metric, target)
                if e is None:
                    held.append((ds, None, None, int(len(te))))
                    continue
                sel = te[te[metric] <= e]
                kr = sel["keep_all"].mean() if len(sel) else float("nan")
                held.append((ds, e, kr, int(len(sel))))
            txt = "; ".join(f"{d}: eps*={e if e is None else round(e, 4)}, "
                            f"keep={kr if kr is None else round(kr, 3)} (n={n})"
                            for d, e, kr, n in held)
            lines.append(f"  {metric} target={target}: {txt}")

    report = "\n".join(lines)
    open(os.path.join(OUT, "w1_eps_analysis.txt"), "w", encoding="utf-8").write(report)
    print(report)


if __name__ == "__main__":
    main()
