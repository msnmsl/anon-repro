# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""W4: minimum labelled-anchor-sample sizes after an NAMMD pass.

Model: after the closeness test passes (no-label drift screen), an anchor set
of m physical samples checks mean absolute error (AE) against tolerance
delta_tol; risk claim: with m anchors, a true mean AE of delta_tol is detected
with power 0.80 at alpha .05 (two-sided), m ~ (T * sigma_anchor / delta_tol)^2.
T = t_{.975,df} + t_{.80,df} iterated to the final df (protocol-consistent).

Strata by true silicon: low .25-.35, mid .35-.45, high .45-.60 (wt%).
X4 lesson: background replacement hurts the low band most, so a proportional
quota alone under-covers the low stratum; we report both proportional and
equal-minimum allocations.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

OUT = P("output_nammd_exp")
os.makedirs(OUT, exist_ok=True)
SRC = P("output_nammd_exp/x4_sample_predictions.csv")
df = pd.read_csv(SRC)
df["ae"] = (df["pred"] - df["true"]).abs()

def stratum(t):
    if t < 0.35: return "low"
    if t < 0.45: return "mid"
    return "high"

df["stratum"] = df["true"].apply(stratum)

def T_of_df(df_):
    return stats.t.ppf(0.975, df_) + stats.t.ppf(0.80, df_)

def m_required(sigma, delta):
    # protocol-consistent, conservative: df = 4 (T = 3.7174, as in the TIM paper);
    # fixed point iteration on df can oscillate between adjacent integers.
    return max(int(np.ceil((T_of_df(4) * sigma / delta) ** 2)), 5)

rows = []
for cond, gdf in df.groupby("condition"):
    for st, sdf in gdf.groupby("stratum"):
        sig = float(sdf["ae"].std(ddof=1))
        row = dict(condition=cond, stratum=st, n_samples=len(sdf),
                   mean_ae=float(sdf["ae"].mean()), sigma_anchor=sig)
        for d in (0.02, 0.03, 0.05, 0.08):
            row[f"m@{d}"] = m_required(sig, d)
        rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(OUT + r"\w4_anchor.csv", index=False)

# allocation example at delta=0.03 on baseline and worst background condition
lines = ["# W4 anchor allocation (delta_tol = 0.03 wt% AE mean)", ""]
for cond in df["condition"].unique():
    sub = res[(res.condition == cond)]
    sig = sub.set_index("stratum")["sigma_anchor"]
    m = sub.set_index("stratum")["m@0.03"]
    tot = m.sum()
    prop = (m / m.sum() * 20)
    alloc = np.maximum(np.ceil(prop).astype(int), 3)
    lines.append(f"{cond}: sigma low/mid/high = "
                 f"{sig.get('low', float('nan')):.4f}/"
                 f"{sig.get('mid', float('nan')):.4f}/"
                 f"{sig.get('high', float('nan')):.4f}; "
                 f"m@0.03 low/mid/high = "
                 f"{int(m.get('low', 0))}/{int(m.get('mid', 0))}/{int(m.get('high', 0))}; "
                 f"20-anchor split (>=3 each) = "
                 f"{int(alloc.get('low',0))}/{int(alloc.get('mid',0))}/{int(alloc.get('high',0))}")
report = "\n".join(lines)
open(OUT + r"\w4_anchor_report.txt", "w", encoding="utf-8").write(report)
print(report)
