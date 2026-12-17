# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""Replot X1 power: k=1 vs k=6 to make the image-count effect visible."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = P("output_nammd_exp")
d = pd.read_csv(os.path.join(OUT, "x1_effective_sample_size.csv"))
d["shift"] = d["shift"].fillna("null")
pw = d[d["shift"] != "null"]
shifts = ["background_gray", "color_temp_0.92", "noise_sigma_10", "brightness_1.3"]
modes = ["naive_image", "sample_mean", "cluster_image"]
colors = {"naive_image": "#d95f02", "sample_mean": "#1b9e77", "cluster_image": "#7570b3"}

fig, axes = plt.subplots(2, len(shifts), figsize=(4.2 * len(shifts), 6.2), sharey=True)
for row, k in enumerate((1, 6)):
    for col, sh in enumerate(shifts):
        ax = axes[row, col]
        for mode in modes:
            g = pw[(pw["shift"] == sh) & (pw["k_images"] == k) & (pw["mode"] == mode)]
            ax.plot(g["m_samples"], g["power"], marker="o", ms=4,
                    color=colors[mode], label=mode)
        ax.axhline(0.8, color="k", ls="--", lw=0.7)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("physical samples m")
        if col == 0:
            ax.set_ylabel(f"power (k={k})")
        ax.set_title(f"{sh} | k={k}", fontsize=9)
        if row == 0 and col == 0:
            ax.legend(fontsize=7)
fig.suptitle("X1 power vs physical sample count: k=1 (top) vs k=6 (bottom)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "x1_power_vs_m.png"), dpi=160)
print("saved", os.path.join(OUT, "x1_power_vs_m.png"))
