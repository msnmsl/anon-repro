# -*- coding: utf-8 -*-
"""Review4 P2 Task A: delta sensitivity of epsilon* admit/retention on 35 iron-vision conditions.
Data: icml2027_supplement/results/e2_real.csv (same numbers as output_nammd_exp/x4_domain_error.csv).
Definition follows e4_eps_holdout.py: keep = (delta_sample_mae <= delta);
eps* = min nammd_mean among violators; admit = {nammd_mean <= eps*};
retention = |admit| / 35 (the 0.886 number in Sec. 6.4).
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import P  # noqa: E402

CSV = P("results/e2_real.csv")
OUT = P("results/repro_audit/delta_sens.json")

x = pd.read_csv(CSV, encoding="utf-8-sig")
x = x[x["condition"] != "baseline"].reset_index(drop=True)
assert len(x) == 35 and x["condition"].is_unique

res = {}
for delta in (0.02, 0.03, 0.04):
    keep = (x["delta_sample_mae"].to_numpy() <= delta)
    viol = ~keep
    dist = x["nammd_mean"].to_numpy()
    eps = float(dist[viol].min())
    sel = dist <= eps
    v_idx = np.where(viol)[0]
    bv_dist = x.loc[v_idx[np.argmin(dist[viol])], "condition"]
    bv_dmae_name = str(x.loc[x.loc[viol, "delta_sample_mae"].idxmin(), "condition"])
    # alternative rule: force "all non-violators + min-NAMMD violator" admission
    target = (~viol) | (dist == eps)
    eps_alt = float(dist[target].max())
    sel_alt = dist <= eps_alt
    rho = stats.spearmanr(dist, np.abs(x["delta_sample_mae"].to_numpy()))
    row = dict(
        delta=delta, n_conditions=int(len(x)),
        n_viol=int(viol.sum()), n_keep=int(keep.sum()),
        eps_star=eps,
        min_nammd_violator=str(bv_dist),
        min_dmae_violator=str(bv_dmae_name),
        n_admit=int(sel.sum()), retention=float(sel.mean()),
        n_keep_admitted=int((keep & sel).sum()),
        precision_keep_given_admit=float(keep[sel].mean()),
        n_safe_rejected=int((~viol & ~sel).sum()),
        n_viol_admitted=int((viol & sel).sum()),
        all_safe_admitted=bool((~viol & ~sel).sum() == 0),
        alt_eps_all_safe_plus_boundary=eps_alt,
        alt_n_admit=int(sel_alt.sum()),
        alt_retention=float(sel_alt.mean()),
        spearman_rho=float(rho.statistic), spearman_p=float(rho.pvalue),
        violators=x.loc[viol, ["condition", "delta_sample_mae", "nammd_mean"]]
                   .sort_values("delta_sample_mae", ascending=False).to_dict("records"),
    )
    res[str(delta)] = row
    print(f"delta={delta:.2f}: viol={row['n_viol']} eps*={eps:.6f} "
          f"minNAMMD_viol={bv_dist} minDMAE_viol={bv_dmae_name} "
          f"admit={row['n_admit']} ret={row['retention']:.6f} "
          f"precision={row['precision_keep_given_admit']:.6f} "
          f"safe_rejected={row['n_safe_rejected']} viol_admitted={row['n_viol_admitted']} "
          f"alt(all-safe+boundary): eps={eps_alt:.6f} admit={row['alt_n_admit']} "
          f"ret={row['alt_retention']:.6f} rho={rho.statistic:.4f}")
    print("  violators:", ", ".join(f"{v['condition']}(d={v['delta_sample_mae']:.5f},z={v['nammd_mean']:.4f})"
                                    for v in row["violators"]))

json.dump(res, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved", OUT)
