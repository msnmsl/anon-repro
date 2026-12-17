# -*- coding: utf-8 -*-
"""Review12 P2 Task 2: tau and band tolerance sensitivity (Appendix J.2 cover).

The floor table (Table 17 in the supplement) varies only the MAE tolerance
delta.  Two other margins of the composite verdict were never swept:

  tau  : keep_tau  = |tau_P - tau_Q| <= 0.10   (rank-stability allowance)
  band : keep_band = |band_P - band_Q| <= 1    (integer band allowance)

Appendix J.2 reports max |Delta tau| = 0.0667 on the slag control, i.e. a margin
of 0.0333 to the 0.10 allowance, so the reviewer asks whether the reported
retention rates are threshold artefacts.  This script re-derives all three
component channels from the per-pair statistics that are already shipped:

  results/nammd_exp/w1_20261030/w1_pairs.csv
      type A (33 pairs, same-size re-run, the 0.455 floor)
      type B (33 pairs, full vs subsample, the public resolution sweep)
  results/nammd_exp/slag_domain_20261030/slag_percell.csv
      -> the 12 type-B slag pairs (the 0.917 control), verdict recomputed
         end to end with the archived `verdict()` body

No number is overwritten; only the tolerance grid is new.

Outputs: results/repro_audit/tau_band_tolerance_sensitivity.{json,csv,tex}
Run: python code/repro_audit/tau_band_tolerance_sensitivity.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SUPP = os.path.normpath(os.path.join(HERE, "..", ".."))
RES = os.path.join(SUPP, "results", "repro_audit")
W1 = os.path.join(SUPP, "results", "nammd_exp", "w1_20261030")
SLAG_RAW = os.path.join(SUPP, "results", "nammd_exp", "slag_domain_20261030",
                        "slag_percell.csv")

K = 5
T_SUM = float(stats.t.ppf(0.975, K - 1) + stats.t.ppf(0.80, K - 1))
TAU_GRID = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20]
BAND_GRID = [0, 1, 2]
TAU_MAIN, BAND_MAIN = 0.10, 1


def verdict(cell):
    """Archived Eq.(1) verdict body, unchanged."""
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
                tau=float(np.mean(taus)))


def rates(df, tau_tol, band_tol):
    # At the published tau = 0.10 the archived flags are authoritative: one
    # public pair sits at |d tau| = 0.1 to float precision (the CSV prints 0.1,
    # the unrounded value is marginally above), so a raw <= comparison on the
    # rounded column would add one spurious success.
    if tau_tol == TAU_MAIN and "keep_tau_arch" in df:
        kt = df.keep_tau_arch.to_numpy(bool)
    else:
        kt = (df.d_tau <= tau_tol).to_numpy(bool)
    keep = (df.keep_best.to_numpy(bool)
            & ((df.band_P - df.band_Q).abs().to_numpy() <= band_tol)
            & kt)
    return dict(n=int(len(df)), n_kept=int(keep.sum()), rate=float(keep.mean()),
                rate_tau=float(kt.mean()),
                rate_band=float(((df.band_P - df.band_Q).abs() <= band_tol).mean()))


def main():
    pub = pd.read_csv(os.path.join(W1, "w1_pairs.csv"))
    A = pub[pub.pair_type == "A"].copy()          # 33 same-size re-run pairs
    B = pub[pub.pair_type == "B"].copy()          # 33 full-vs-subsample pairs
    for d in (A, B):
        d["d_tau"] = d.d_tau.astype(float)
        d["band_P"] = d.band_P.astype(int)
        d["band_Q"] = d.band_Q.astype(int)
        d["keep_best"] = d.keep_best.astype(bool)
        d["keep_tau_arch"] = d.keep_tau.astype(bool)
    assert len(A) == 33 and len(B) == 33

    # ---- slag type-B control, verdict recomputed from the shipped per-cell rows
    raw = pd.read_csv(SLAG_RAW, encoding="utf-8-sig")
    V = {}
    for (ds, n, s), sub in raw.groupby(["dataset", "n", "sub_seed"]):
        V[(int(n), int(s))] = verdict(sub)
    max_n = max(k[0] for k in V)
    rows = []
    for n in sorted({k[0] for k in V if k[0] < max_n}):
        for s in (0, 1, 2):
            vP, vQ = V[(max_n, 0)], V[(n, s)]
            rows.append(dict(dataset="slag", n=n, sub_seed=s,
                             band_P=vP["band"], band_Q=vQ["band"],
                             d_tau=abs(vQ["tau"] - vP["tau"]),
                             keep_best=vP["best"] == vQ["best"]))
    S = pd.DataFrame(rows)
    S["keep_tau_arch"] = S.d_tau <= TAU_MAIN
    assert len(S) == 12
    ship = pd.read_csv(os.path.join(SUPP, "results", "nammd_exp",
                                    "slag_domain_20261030",
                                    "e3_slag_sweep_pairs.csv"))
    replay = {
        "band_P_match": bool((S.band_P.to_numpy() == ship.band_P.to_numpy()).all()),
        "band_Q_match": bool((S.band_Q.to_numpy() == ship.band_Q.to_numpy()).all()),
        "d_tau_match": bool(np.allclose(S.d_tau.to_numpy(), ship.d_tau.to_numpy(),
                                        atol=1e-9)),
        "keep_all_at_0.10_1_match": bool(
            (rates(S, 0.10, 1)["n_kept"]) == int(ship.keep_all.sum())),
    }

    sets = {"public_same_size_A": A, "public_full_vs_sub_B": B, "slag_full_vs_sub_B": S}

    # ---- grid 1: tau, with the band allowance held at 1 ---------------------
    grid_tau = {}
    for name, d in sets.items():
        grid_tau[name] = {f"{t:.2f}": rates(d, t, BAND_MAIN) for t in TAU_GRID}

    # ---- grid 2: band allowance, with tau held at 0.10 ----------------------
    grid_band = {}
    for name, d in sets.items():
        grid_band[name] = {str(b): rates(d, TAU_MAIN, b) for b in BAND_GRID}

    # ---- per-dataset view of the same-size floor ---------------------------
    by_ds = {}
    for ds, sub in A.groupby("dataset"):
        by_ds[ds] = {f"{t:.2f}": rates(sub, t, BAND_MAIN) for t in TAU_GRID}

    # ---- margins ----------------------------------------------------------
    margins = {}
    for name, d in sets.items():
        margins[name] = {
            "max_d_tau": float(d.d_tau.max()),
            "p90_d_tau": float(np.percentile(d.d_tau, 90)),
            "n_over_0.10": int((d.d_tau > 0.10).sum()),
            "n_over_0.05": int((d.d_tau > 0.05).sum()),
            "max_band_gap": int((d.band_P - d.band_Q).abs().max()),
            "n_band_gap_gt1": int(((d.band_P - d.band_Q).abs() > 1).sum()),
            "n_band_gap_gt0": int(((d.band_P - d.band_Q).abs() > 0).sum()),
            "tau_margin_to_0.10": float(0.10 - d.d_tau.max()),
        }

    # ---- judgement --------------------------------------------------------
    def span(name, grid, key="rate"):
        vals = [grid[name][k][key] for k in grid[name]]
        return float(min(vals)), float(max(vals))

    lo_t, hi_t = span("public_same_size_A", grid_tau)
    lo_s, hi_s = span("slag_full_vs_sub_B", grid_tau)
    out = {
        "constants": {"tau_grid": TAU_GRID, "band_grid": BAND_GRID,
                      "main": {"tau": TAU_MAIN, "band": BAND_MAIN},
                      "K": K, "T_SUM": T_SUM},
        "playback_of_shipped_files": replay,
        "boundary_note": {
            "pair": "diabetes n=300 sub_seed 1 (type A)",
            "issue": ("|d tau| is 0.1 to float precision; the archived flags "
                      "record keep_tau = False, the CSV column rounds to 0.100. "
                      "Counts at tau = 0.10 use the archived flags (15/33); a "
                      "raw <= test on the rounded column would print 16/33."),
            "n_kept_at_0.10_archived_flags": rates(A, 0.10, 1)["n_kept"],
            "n_kept_at_0.10_rounded_csv": int((A.keep_best
                                               & ((A.band_P - A.band_Q).abs() <= 1)
                                               & (A.d_tau <= 0.10)).sum()),
        },
        "main_points": {name: rates(d, TAU_MAIN, BAND_MAIN)
                        for name, d in sets.items()},
        "grid_tau": grid_tau,
        "grid_band": grid_band,
        "by_dataset_A": by_ds,
        "margins": margins,
        "judgement": {
            "public_floor_0.455_range_over_tau": [lo_t, hi_t],
            "slag_0.917_range_over_tau": [lo_s, hi_s],
            "public_floor_stable_ge_0.05_to_0.20": bool(lo_t >= 0.30 and hi_t <= 0.60),
            "slag_stable_ge_0.05_to_0.20": bool(lo_s >= 0.80),
            "tau_threshold_needed_to_flip_slag": 0.10,
            "slag_breakpoints": [t for t in TAU_GRID
                                 if rates(S, t, BAND_MAIN)["n_kept"] < 11],
            "band_tolerance_effect_public_A":
                {str(b): rates(A, TAU_MAIN, b)["n_kept"] for b in BAND_GRID},
        },
    }

    # ---- long CSV ---------------------------------------------------------
    recs = []
    for name, d in sets.items():
        for t in TAU_GRID:
            r = rates(d, t, BAND_MAIN)
            recs.append(dict(pair_set=name, sweep="tau", value=t,
                             band_tol=BAND_MAIN, **r))
        for b in BAND_GRID:
            r = rates(d, TAU_MAIN, b)
            recs.append(dict(pair_set=name, sweep="band", value=b,
                             tau_tol=TAU_MAIN, **r))
    pd.DataFrame(recs).to_csv(
        os.path.join(RES, "tau_band_tolerance_sensitivity.csv"), index=False)

    # ---- appendix table (LaTeX) ------------------------------------------
    def cell(r):
        return f"{r['n_kept']} ({r['rate']:.3f})"

    labels = {"public_same_size_A": "public same-size re-run",
              "public_full_vs_sub_B": "public full-vs-subsample",
              "slag_full_vs_sub_B": "slag full-vs-subsample"}
    n_obs = {"public_same_size_A": 33, "public_full_vs_sub_B": 33,
             "slag_full_vs_sub_B": 12}
    tex = []
    tex.append("% Generated by code/repro_audit/tau_band_tolerance_sensitivity.py")
    tex.append("\\begin{tabular}{l" + "c" * len(TAU_GRID) + "}")
    tex.append("\\toprule")
    tex.append(" & \\multicolumn{%d}{c}{$\\tau$ allowance "
               "$|\\Delta\\tau|\\le$ (band allowance fixed at 1)} \\\\"
               % len(TAU_GRID))
    tex.append("pair set ($n$ pairs) & "
               + " & ".join(f"{t:.2f}" for t in TAU_GRID) + " \\\\")
    tex.append("\\midrule")
    for name in ("public_same_size_A", "public_full_vs_sub_B", "slag_full_vs_sub_B"):
        tex.append(f"{labels[name]} ({n_obs[name]}) & "
                   + " & ".join(cell(grid_tau[name][f"{t:.2f}"]) for t in TAU_GRID)
                   + " \\\\")
    tex.append("\\midrule")
    tex.append(" & \\multicolumn{%d}{c}{band allowance "
               "$|\\Delta\\mathrm{band}|\\le$ (fixed at $\\tau\\le0.10$)} \\\\"
               % len(TAU_GRID))
    tex.append("pair set ($n$ pairs) & "
               + " & ".join(str(b) for b in BAND_GRID)
               + " & \\multicolumn{%d}{c}{} \\\\" % (len(TAU_GRID) - len(BAND_GRID)))
    for name in ("public_same_size_A", "public_full_vs_sub_B", "slag_full_vs_sub_B"):
        tex.append(f"{labels[name]} ({n_obs[name]}) & "
                   + " & ".join(cell(grid_band[name][str(b)]) for b in BAND_GRID)
                   + " & \\multicolumn{%d}{c}{} \\\\"
                   % (len(TAU_GRID) - len(BAND_GRID)))
    tex.append("\\bottomrule")
    tex.append("\\end{tabular}")
    tex_txt = "\n".join(tex)
    open(os.path.join(RES, "tau_band_tolerance_sensitivity.tex"), "w",
         encoding="utf-8").write(tex_txt)

    json.dump(out, open(os.path.join(RES, "tau_band_tolerance_sensitivity.json"),
                        "w", encoding="utf-8"), indent=2, ensure_ascii=False,
              default=float)

    print("playback:", replay)
    for name in sets:
        print(name, "tau grid:",
              {t: grid_tau[name][f"{t:.2f}"]["n_kept"] for t in TAU_GRID})
        print(name, "band grid:",
              {b: grid_band[name][str(b)]["n_kept"] for b in BAND_GRID})
    print("margins:", json.dumps(margins, indent=1))
    print("wrote", RES)


if __name__ == "__main__":
    main()
