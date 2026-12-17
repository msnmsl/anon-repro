# -*- coding: utf-8 -*-
"""Matched-false-reuse (matched-FR) frontier for the distance baseline.

This is the fair-risk control requested in review5 P2 task B: the F1-tuned
distance baseline in ``e3_baselines.py`` uses a threshold chosen to maximize
F1, which yields a joint false-reuse rate (FR) far above the conformal gate's.
Here the distance threshold is instead chosen on the CALIBRATION sources to be
the largest NAMMD cut-off with joint FR = P(pass & S>0) <= a target alpha, and
the resulting test joint FR / retention are averaged over the same 200
source-level resamples.

Protocol (identical to the ``random_grouped`` arm of ``e3_baselines.py``):
  - RNG stream ``RandomState(20261119)``, 200 source-level resamples;
  - the stream is advanced past the first 200 draws (the alpha=0.05 block of
    e3_baselines.py) so the split partition is the alpha=0.10 block used by
    the paper's Table `tab:baselines` (min_p row 0.8245/0.5929/0.7157).
  - joint FR is P(pass & S>0) -- the same quantity as in ``e3_real.py`` and
    the paper's Sec. 6.3 / Appendix F (NOT the conditional P(pass | S>0)).

Targets: 0.000, 0.030, 0.100.  Seed and library versions are fixed; no results
are cached -- the printed numbers are recomputed on every run.

Run (from supplement root):  python code/theory_p1p3/repro/e3_baselines_matched_fr.py
Output: printed table; no file writes (read-only).
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# e3_real_table.csv is shipped in results/ (and mirrored in code/theory_p1p3/results/)
RES = os.path.join(HERE, os.pardir, os.pardir, os.pardir, "results")
TABLE = os.path.join(RES, "e3_real_table.csv")
if not os.path.exists(TABLE):
    TABLE = os.path.join(HERE, os.pardir, "results", "e3_real_table.csv")

N_GROUPED = 200
TARGETS = [0.0, 0.03, 0.10]

df = pd.read_csv(TABLE, encoding="utf-8-sig")
sizes = df.groupby("source").size().to_dict()
names = list(sizes)
n_tot = len(df)


def grouped_splits(rng, n=N_GROUPED):
    """Yield (train, cal, test) exactly as e3_baselines.py grouped arm."""
    for _ in range(n):
        order = rng.permutation(len(sizes))
        nm = [names[i] for i in order]
        cal_s, test_s, fit_s = [], [], []
        for x in nm:
            if sum(sizes[y] for y in cal_s) < 0.2 * n_tot:
                cal_s.append(x)
            elif sum(sizes[y] for y in test_s) < 0.2 * n_tot:
                test_s.append(x)
            else:
                fit_s.append(x)
        train = df[df["source"].isin(fit_s)]
        cal = df[df["source"].isin(cal_s)]
        test = df[df["source"].isin(test_s)]
        if len(cal) < 5 or len(test) < 5 or len(train) < 10:
            continue
        yield train, cal, test


def distance_capped(cal, test, target):
    """Largest NAMMD tau on CAL with joint FR_cal <= target; evaluate on TEST."""
    xc, sc = cal["nammd"].to_numpy(float), cal["S"].to_numpy()
    unsafe_c = sc > 0
    tau_best = -np.inf  # abstain-all is always feasible
    for tau in np.unique(xc):
        if float(np.mean((xc <= tau) & unsafe_c)) <= target + 1e-12:
            tau_best = tau
    xt, st = test["nammd"].to_numpy(float), test["S"].to_numpy()
    passes = xt <= tau_best
    return float(np.mean(passes & (st > 0))), float(np.mean(passes))


def main():
    rng = np.random.RandomState(20261119)
    # advance to the alpha=0.10 block (e3_baselines.py loops alpha first)
    for _ in grouped_splits(rng, N_GROUPED):
        pass
    splits = list(grouped_splits(rng, N_GROUPED))

    # reference row: min_p at alpha=0.10, conditional safe/FR/retention
    sr = []
    for _, _, test in splits:
        s = test["S"].to_numpy()
        p = test["min_p"].fillna(1.0).to_numpy() >= 0.10
        sr.append((p[s <= 0].mean(), p[s > 0].mean(), p.mean()))
    sr = np.array(sr)
    print(f"n_splits={len(splits)}  min_p row (safe, FR, retention) = "
          f"({sr[:,0].mean():.4f}, {sr[:,1].mean():.4f}, {sr[:,2].mean():.4f})")
    print("  [reference: e3_baselines.csv alpha=0.10 random_grouped min_p "
          "= 0.8245 / 0.5929 / 0.7157]")

    print("\nDistance baseline, threshold capped on CAL at joint FR <= target:")
    print(f"{'target':>7s} {'jointFR_test':>13s} {'retention':>10s}")
    for t in TARGETS:
        acc = np.array([distance_capped(c, te, t) for _, c, te in splits])
        print(f"{t:7.3f} {acc[:,0].mean():13.4f} {acc[:,1].mean():10.4f}")
    print("\nGate (e3_real.csv, random_grouped alpha=0.10): "
          "joint FR 0.0153, retention 0.0529")
    print("Distance frontier at FR=0.0153 by linear interpolation between "
          "(0,0) and (0.0657,0.1281): retention ~= 0.030")


if __name__ == "__main__":
    main()
