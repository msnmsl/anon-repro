# -*- coding: utf-8 -*-
"""A. P1 排序证据稳健性：Spearman bootstrap CI + 完整留一表。

只读取 theory_p1p3/results/e1_real.csv，不重跑实验、不改任何既有文件。
口径红线：只评估 predicted_size 与 observed_size 的**排序**（rank ordering），
不宣称 P1 精确预测 MMD 的 size。

Run:  py A_spearman_bootstrap_loo.py
Out:  A1_spearman_bootstrap.csv, A2_leave_one_out.csv, A3_icc_audit.csv,
      A_spearman_loo.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "theory_p1p3" / "results" / "e1_real.csv"
B = 20000
SEED = 20261117

df = pd.read_csv(SRC, encoding="utf-8-sig")
assert len(df) == 9, f"预期 9 个数据集，实际 {len(df)}"
assert df["dataset"].is_unique


def rho_p(sub):
    r, p = stats.spearmanr(sub["predicted_size"], sub["observed_size"])
    return float(r), float(p)


def boot(sub, seed):
    """按 dataset 有放回重抽，报 Spearman rho 的百分位 95% CI。"""
    x = sub["predicted_size"].to_numpy()
    y = sub["observed_size"].to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        xi, yi = x[idx], y[idx]
        if np.unique(xi).size < 2 or np.unique(yi).size < 2:
            out[i] = np.nan
        else:
            out[i] = stats.spearmanr(xi, yi).statistic
    out = out[np.isfinite(out)]
    lo, hi = np.percentile(out, [2.5, 97.5])
    # 双侧 bootstrap p：rho=0 落在 bootstrap 分布中的极端程度
    p_boot = float(min(1.0, 2.0 * min((out <= 0).mean(), (out >= 0).mean())))
    return lo, hi, p_boot, out


scenarios = [
    ("9 datasets (as in paper)", df),
    ("7 = drop two zero-controls (diabetes,yacht)",
     df[~df["dataset"].isin(["diabetes", "yacht"])]),
    ("6 = also drop wine_red",
     df[~df["dataset"].isin(["diabetes", "yacht", "wine_red"])]),
]

rows = []
boot_dist = {}
for j, (name, sub) in enumerate(scenarios):
    r, p = rho_p(sub)
    lo, hi, pb, dist = boot(sub, SEED + j)
    boot_dist[name] = dist
    rows.append({"scenario": name, "n_dataset": len(sub), "spearman_rho": r,
                 "p_value_asymptotic": p, "ci95_lo": lo, "ci95_hi": hi,
                 "p_bootstrap_two_sided": pb, "n_bootstrap_valid": len(dist),
                 "B": B})
    print(f"{name:46s} n={len(sub)} rho={r:.4f} p={p:.5f} CI=[{lo:.3f},{hi:.3f}] p_boot={pb:.4f}")

pd.DataFrame(rows).to_csv(HERE / "A1_spearman_bootstrap.csv", index=False,
                          encoding="utf-8-sig")

# ---- 完整 leave-one-out：9 行，逐行去掉一个数据集 ----
loo = []
r_all, _ = rho_p(df)
for _, dropped in df.iterrows():
    sub = df[df["dataset"] != dropped["dataset"]]
    r, p = rho_p(sub)
    lo, hi, _, _ = boot(sub, SEED + 100 + len(loo))
    loo.append({"dropped_dataset": dropped["dataset"], "n_remaining": len(sub),
                "spearman_rho": r, "p_value_asymptotic": p,
                "ci95_lo": lo, "ci95_hi": hi, "delta_rho_vs_all": r - r_all})
loo_df = pd.DataFrame(loo).sort_values("spearman_rho")
loo_df.to_csv(HERE / "A2_leave_one_out.csv", index=False, encoding="utf-8-sig")
print("\nLOO (sorted by rho):")
print(loo_df[["dropped_dataset", "n_remaining", "spearman_rho",
              "p_value_asymptotic"]].to_string(index=False))

# ---- ICC 口径审计（防止把估计边界写成 ICC=1）----
icc = df[["dataset", "icc_mean", "icc_median", "k_eff", "predicted_size",
          "observed_size"]].copy()
icc["icc_mean_3dp"] = icc["icc_mean"].round(3)
icc["note"] = ""
icc.loc[icc.dataset == "wine_red", "note"] = "icc_mean ~ 1.000（唯一精确饱和）"
icc.loc[icc.dataset.isin(["diabetes", "yacht"]), "note"] = "零控制：ICC=0, k_eff=1"
icc.loc[icc.dataset.isin(["slag", "airfoil", "concrete"]), "note"] = (
    "icc_mean 高但未达 1.0；icc_median 饱和是估计边界，不是 4 个 ICC=1.0")
icc.to_csv(HERE / "A3_icc_audit.csv", index=False, encoding="utf-8-sig")

# ---- 图：bootstrap 分布 + LOO 森林图 ----
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax = axes[0]
d0 = boot_dist[scenarios[0][0]]
ax.hist(d0, bins=60, color="#4C72B0", alpha=0.85)
ax.axvline(rows[0]["spearman_rho"], color="k", lw=1.2, label="point estimate")
ax.axvline(rows[0]["ci95_lo"], color="r", ls="--", lw=1)
ax.axvline(rows[0]["ci95_hi"], color="r", ls="--", lw=1, label="95% percentile CI")
ax.axvline(0, color="gray", lw=0.8)
ax.set_xlabel("Spearman rho (dataset bootstrap, B=%d)" % B)
ax.set_ylabel("frequency")
ax.set_title("A1. P1 ordering, 9 benchmarks")
ax.legend(fontsize=7)

ax = axes[1]
ypos = np.arange(len(loo_df))
ax.errorbar(loo_df["spearman_rho"], ypos,
            xerr=[loo_df["spearman_rho"] - loo_df["ci95_lo"],
                  loo_df["ci95_hi"] - loo_df["spearman_rho"]],
            fmt="o", ms=4, capsize=2, color="#55A868", lw=1)
ax.axvline(r_all, color="k", ls="--", lw=1, label="all 9 rho=%.3f" % r_all)
ax.axvline(0, color="gray", lw=0.8)
ax.set_yticks(ypos)
ax.set_yticklabels(loo_df["dropped_dataset"], fontsize=7)
ax.set_xlabel("Spearman rho after dropping this dataset (95% CI)")
ax.set_title("A2. Leave-one-out (all 9 rows)")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "A_spearman_loo.png", dpi=200)
plt.close(fig)
print("\nsaved:", HERE / "A_spearman_loo.png")
