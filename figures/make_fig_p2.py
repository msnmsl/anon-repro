# -*- coding: utf-8 -*-
"""Regenerate Figure 2: sliced W1 against change in sample-level MAE.

35 perturbations; the unperturbed baseline is the reference point at the
origin and is described in the caption rather than plotted as a family.
Data: theory_p1p3/results/e2_real.csv
Run: python paper_icml2027/figures/make_fig_p2.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
CSV = os.path.join(PROJ, "theory_p1p3", "results", "e2_real.csv")
OUT = os.path.join(HERE, "fig_p2_w1_vs_dmae.pdf")

COLORS = {"background": "tab:red", "geometric": "tab:blue",
          "photometric": "tab:orange", "sensor": "tab:green"}
ORDER = ["background", "geometric", "photometric", "sensor"]


def main():
    d = pd.read_csv(CSV)
    d = d[d["family"] != "reference"]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for fam in ORDER:
        g = d[d["family"] == fam]
        ax.scatter(g["w1_sample"], g["delta_sample_mae"], s=14,
                   color=COLORS[fam], label=fam, linewidths=0)
    ax.set_xlabel("sliced $W_1$ (baseline vs perturbed)", fontsize=7)
    ax.set_ylabel("$\\Delta$ sample MAE", fontsize=7)
    ax.set_title("35 acquisition perturbations", fontsize=8)
    ax.tick_params(labelsize=6.5, length=2)
    ax.legend(fontsize=5.8, frameon=False, handletextpad=0.3, labelspacing=0.2)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
