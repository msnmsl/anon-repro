# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
import pandas as pd
p = P("output_nammd_exp/x1_effective_sample_size.csv")
d = pd.read_csv(p)
d["shift"] = d["shift"].fillna("null")
pw = d[d["shift"] != "null"]
for k in (1, 2, 3, 6):
    g = pw[(pw.k_images == k) & (pw["mode"] == "sample_mean")]
    print("k =", k)
    print(g.pivot_table(index="shift", columns="m_samples", values="power").round(2).to_string())
    print()
print("minimum m for >=80% power (sample_mean)")
for k in (1, 2, 3, 6):
    for sh in pw["shift"].unique():
        g = pw[(pw.k_images == k) & (pw["mode"] == "sample_mean") & (pw["shift"] == sh)].sort_values("m_samples")
        ok = g[g.power >= 0.8]
        mmin = int(ok.m_samples.min()) if len(ok) else "None"
        print(f"  k={k} {sh:20s} m_min={mmin}")
print()
print("Type-I at m=10")
print(d[(d["shift"] == "null") & (d.m_samples == 10)].pivot_table(
    index="k_images", columns="mode", values="typeI").round(3).to_string())
print()
print("Type-I at m=25")
print(d[(d["shift"] == "null") & (d.m_samples == 25)].pivot_table(
    index="k_images", columns="mode", values="typeI").round(3).to_string())
