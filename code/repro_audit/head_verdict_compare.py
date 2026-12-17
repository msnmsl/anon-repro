# -*- coding: utf-8 -*-
"""hot-metal head 对照：frozen-feature ridge verdict vs released two-stream 点预测。

规则来源（逐行核对）：
  code/nammd_exp/w1/e5_irontemp.py: ridge_verdict(), main()
    MAE_P_cv = P 窗内 5 折 CV MAE（λ∈{0.1,1,10,100,1000} 由 CV 选）
    MAE_Q    = mean |pred_Q - label|（Q 窗锚点）
    dMAE     = MAE_Q - MAE_P_cv ; keep@δ = dMAE <= δ, δ∈{3,5,8}
  code/nammd_exp/w1/e6_irontemp_perturb.py: ridge_fit_pred(), main()
    clean P 120 锚 -> 5 折 CV ridge -> 扰动 Q 上 MAE_Q ; dMAE = MAE_Q - MAE_P_cv

官方 pred 只覆盖 val/test 锚点（east 58 / west 17）；P 窗内锚点无官方预测，
且无 loader 可重跑官方模型。因此：
  E5 直接对照 = 在两 head 共有的 Q 锚点上换 pred_model，MAE_P_cv 固定为 ridge
                的 P 内 CV 参考（同一参照系，隔离 Q-head 效应）；同时报告 ridge
                在同子集上的 dMAE，避免把子集效应误判为 head 效应。
  E6 对照 = 在 E6 120 锚点子集中与官方点重合的锚点上估计 head gap，作为一阶
            平移量加到 24 个 dMAE 上（不能逐帧重跑官方模型，属于敏感性分析）。

输出：results/repro_audit/head_verdict_*.{csv,json,txt}
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _paths import P  # noqa: E402

ROOT = os.environ.get("SUPP_ROOT", os.path.dirname(os.path.dirname(HERE)))  # supplement root
PROJ = os.path.dirname(ROOT)  # project root (holds raw output_nammd_exp)
# 原始输出留在项目根，结果副本在补充包 results/ 下
OUT = os.path.join(PROJ, "output_nammd_exp", "irontemp_domain_20261030")
RES = P("results/nammd_exp/irontemp_domain_20261030")
AUD = P("results/repro_audit")
POINTS = os.environ.get("POINTS_ROOT", "external_points")  # optional external official point predictions
DELTAS = (3.0, 5.0, 8.0)
LAMBDAS = [0.1, 1.0, 10.0, 100.0, 1000.0]

os.makedirs(AUD, exist_ok=True)


def load_official():
    rows = []
    for port in ("east", "west"):
        for split in ("val", "test"):
            d = pd.read_csv(f"{POINTS}/{port}/points_{port}_{split}.csv")
            d["port"] = port
            d["split_off"] = split
            rows.append(d)
    off = pd.concat(rows, ignore_index=True)
    off["matched_anchor_time"] = pd.to_datetime(off.matched_anchor_time)
    return off


def ridge_fit_oof(XP, lp):
    """与 e5_irontemp.py::ridge_verdict / e6::ridge_fit_pred 完全同构。"""
    mu, sd = XP.mean(0), XP.std(0) + 1e-8
    Ps = (XP - mu) / sd
    n_comp = max(2, min(32, len(XP) - 1))
    pca = PCA(n_components=n_comp, random_state=0).fit(Ps)
    Pp = pca.transform(Ps)
    kf = KFold(5, shuffle=True, random_state=0)
    best = (None, np.inf)
    for lam in LAMBDAS:
        errs = [mean_absolute_error(lp[va], Ridge(alpha=lam).fit(Pp[tr], lp[tr]).predict(Pp[va]))
                for tr, va in kf.split(Pp)]
        m = float(np.mean(errs))
        if m < best[1]:
            best = (lam, m)
    lam, maep = best
    oof = np.full(len(lp), np.nan)
    for tr, va in kf.split(Pp):
        oof[va] = Ridge(alpha=lam).fit(Pp[tr], lp[tr]).predict(Pp[va])
    head = Ridge(alpha=lam).fit(Pp, lp)

    def predict(XQ):
        return head.predict(pca.transform((XQ - mu) / sd))

    return lam, maep, oof, predict


def mae(pred, y):
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    ok = np.isfinite(pred) & np.isfinite(y)
    if not ok.any():
        return float("nan")
    return float(np.abs(pred[ok] - y[ok]).mean())


def keep_flags(d):
    return {f"keep{int(x)}": int(d <= x) for x in DELTAS}


def main():
    # ---------- 数据合约 ----------
    A = pd.read_csv(f"{OUT}/anchor_table.csv")
    A["matched_anchor_time"] = pd.to_datetime(A.matched_anchor_time)
    A["t"] = pd.to_datetime(A.t)
    assert A.duplicated(["port", "matched_anchor_time"]).sum() == 0
    assert A.duplicated(["port", "t"]).sum() == 0

    pairs = pd.read_csv(f"{RES}/e5_irontemp_pairs.csv")
    pred5 = pd.read_csv(f"{RES}/e5_irontemp_predictions.csv")
    pred5["t"] = pd.to_datetime(pred5.t)
    e6 = pd.read_csv(f"{RES}/e6_irontemp_perturb.csv")
    off = load_official()

    # P5 跨口对的 port 字段含两个口，用 t 反查 anchor_table 得到真实 port
    tmap = A.drop_duplicates("t").set_index("t").port.to_dict()
    pred5["port_true"] = pred5.t.map(tmap)
    assert pred5.port_true.notna().all(), "存在无法定位端口的 ridge 预测锚点"

    # 官方点 -> 帧时间戳 t（锚窗首帧），与 E5/E6 特征完全同源
    off_at = off.merge(A[["port", "matched_anchor_time", "t"]],
                       on=["port", "matched_anchor_time"], how="left", validate="one_to_one")
    assert off_at.t.notna().all(), "官方点无法在 anchor_table 找到对应锚窗"
    assert (np.abs(off_at.label - off_at.label) < 1e-9).all()
    off_cols = off_at.set_index(["port", "t"])[["pred_model", "pred_ct", "label", "matched_anchor_time", "split_off"]]

    # ---------- E5：21 对逐对 head 对照 ----------
    e5_rows = []
    for _, pr in pairs.iterrows():
        pid = int(pr.pair_id)
        q = pred5[pred5.pair_id == pid].copy()
        q = q.merge(off_cols.reset_index(), left_on=["port_true", "t"],
                    right_on=["port", "t"], how="left", suffixes=("", "_off"))
        n_full, n_sub = len(q), int(q.pred_model.notna().sum())
        mae_r_full = mae(q.pred, q.label)
        mae_p = float(pr.MAE_P_cv)
        row = dict(pair_id=pid, family=pr.family, port=pr.port,
                   p_win=pr.p_win, q_win=pr.q_win, nQ=n_full, nQ_official=n_sub,
                   coverage=round(n_sub / n_full, 4),
                   MAE_P_cv_ridge=mae_p,
                   MAE_Q_ridge_full=round(mae_r_full, 4),
                   MAE_Q_ridge_csv=float(pr.MAE_Q))
        if n_sub:
            s = q[q.pred_model.notna()]
            mae_r_sub = mae(s.pred, s.label)
            mae_o = mae(s.pred_model, s.label)
            mae_ct = mae(s.pred_ct, s.label)
            d_r_full = mae_r_full - mae_p
            d_r_sub = mae_r_sub - mae_p
            d_o = mae_o - mae_p
            row.update(MAE_Q_ridge_sub=round(mae_r_sub, 4),
                       MAE_Q_official_sub=round(mae_o, 4),
                       MAE_Q_predct_sub=round(mae_ct, 4),
                       dMAE_ridge_full=round(d_r_full, 4),
                       dMAE_ridge_sub=round(d_r_sub, 4),
                       dMAE_official_sub=round(d_o, 4),
                       head_gap_Q=round(mae_o - mae_r_sub, 4))
            for dl in DELTAS:
                row[f"ridge_full_keep{int(dl)}"] = int(d_r_full <= dl)
                row[f"ridge_sub_keep{int(dl)}"] = int(d_r_sub <= dl)
                row[f"official_keep{int(dl)}"] = int(d_o <= dl)
                row[f"flip{int(dl)}"] = int((d_r_sub <= dl) != (d_o <= dl))
        else:
            row.update({k: np.nan for k in ("MAE_Q_ridge_sub", "MAE_Q_official_sub",
                        "MAE_Q_predct_sub", "dMAE_ridge_sub", "dMAE_official_sub",
                        "head_gap_Q")})
            d_r_full = mae_r_full - mae_p
            row["dMAE_ridge_full"] = round(d_r_full, 4)
            for dl in DELTAS:
                row[f"ridge_full_keep{int(dl)}"] = int(d_r_full <= dl)
                row[f"ridge_sub_keep{int(dl)}"] = np.nan
                row[f"official_keep{int(dl)}"] = np.nan
                row[f"flip{int(dl)}"] = np.nan
        e5_rows.append(row)
    e5 = pd.DataFrame(e5_rows)
    e5.to_csv(f"{AUD}/head_verdict_e5_pairs.csv", index=False, encoding="utf-8-sig")

    # ---------- E5 ridge keep 基线复核（原 CSV，全 21 对） ----------
    base = {f"keep{int(d)}": int((pairs.dMAE <= d).sum()) for d in DELTAS}
    e5_comp = e5[e5.nQ_official > 0].copy()

    # ---------- E6：重建 120 锚点子集，估计 head gap 并平移 ----------
    dfeat = np.load(f"{OUT}/features_east.npz", allow_pickle=True)
    F = pd.DataFrame(dict(t=pd.to_datetime(dfeat["t"]), label=dfeat["label"],
                          split=dfeat["split"], feat=list(dfeat["feat"]))).sort_values("t").reset_index(drop=True)
    # e6_irontemp_perturb.py: step = len(kept)//120 = 317//120 = 2 ; sub = kept[::2][:120]
    step = max(1, len(F) // 120)
    sub = F.iloc[::step][:120].copy()
    assert len(sub) == 120, f"E6 子集重建失败: {len(sub)}"
    XP = np.stack(sub.feat.values)
    lp = sub.label.values
    lam, maep, oof, e6_predict = ridge_fit_oof(XP, lp)
    sub["oof_pred"] = oof
    e6_base_reproduced = round(maep, 3)
    e6_base_orig = round(float(e6.MAE_Q.iloc[0] - e6.dMAE.iloc[0]), 3)  # 8.419
    assert abs(e6_base_orig - e6_base_reproduced) <= 0.002, "E6 CV 基线未复现"

    # E6 的 120 个 clean 锚点全在 6-7 月，官方点只在 8-10 月 => 无直接重合。
    # 用同一个 E6 ridge 头外推到官方锚窗的特征上，估计 head gap（样本外，公平）。
    eoff = off_at[off_at.port == "east"].copy()
    eoff = eoff.merge(F[["t", "label", "feat"]], on="t", how="inner", suffixes=("", "_feat"))
    assert len(eoff) > 0, "E6 head 无法接到官方锚窗特征"
    X_off = np.stack(eoff.feat.values)
    pred_e6head = e6_predict(X_off)
    ov = eoff.copy()
    ov["oof_pred"] = pred_e6head  # 该 head 在官方锚点上是样本外预测
    gap = mae(ov.pred_model, ov.label) - mae(ov.oof_pred, ov.label)
    gap_ct = mae(ov.pred_ct, ov.label) - mae(ov.oof_pred, ov.label)
    e6_rows = []
    for _, r in e6.iterrows():
        d = float(r.dMAE)
        d_off = d + gap
        row = dict(condition=r.condition, seed=int(r.seed), MAE_Q_ridge=float(r.MAE_Q),
                   dMAE_ridge=d, dMAE_official_shift=round(d_off, 4),
                   head_gap_applied=round(gap, 4))
        for dl in DELTAS:
            row[f"ridge_keep{int(dl)}"] = int(d <= dl)
            row[f"official_keep{int(dl)}"] = int(d_off <= dl)
            row[f"flip{int(dl)}"] = int((d <= dl) != (d_off <= dl))
        e6_rows.append(row)
    e6c = pd.DataFrame(e6_rows)
    e6c.to_csv(f"{AUD}/head_verdict_e6_sensitivity.csv", index=False, encoding="utf-8-sig")

    # ---------- sanity：可复现口径 ----------
    sanity_rows = []
    for port in ("east", "west"):
        fo = off_at[off_at.port == port].copy()
        fp = pred5[pred5.port_true == port].copy()
        j = fp.merge(fo[["t", "pred_model", "pred_ct", "label"]], on="t", how="inner",
                     suffixes=("", "_off"))
        if len(j) == 0:
            continue
        # 同一锚点会出现在多个 Q 窗（pair 9/10 的 Q 相同但 P 不同），先按 pair 报告，再取锚点均值
        per_pair = []
        for pid, g in j.groupby("pair_id"):
            er, eo, ect = mae(g.pred, g.label), mae(g.pred_model, g.label), mae(g.pred_ct, g.label)
            per_pair.append(dict(pair_id=int(pid), n=len(g),
                                 MAE_official=round(eo, 4), MAE_ridge=round(er, 4),
                                 delta_ridge_minus_official=round(er - eo, 4)))
        agg = j.groupby("t", as_index=False).agg(pred=("pred", "mean"), label=("label", "first"),
                                                 pred_model=("pred_model", "first"),
                                                 pred_ct=("pred_ct", "first"))
        er, eo, ect = mae(agg.pred, agg.label), mae(agg.pred_model, agg.label), mae(agg.pred_ct, agg.label)
        sanity_rows.append(dict(port=port, n_common=int(len(agg)), n_pair_rows=int(len(j)),
                                per_pair=json.dumps(per_pair, ensure_ascii=False),
                                MAE_official_pred_model=round(eo, 4),
                                MAE_ridge_keep=round(er, 4),
                                MAE_official_pred_ct=round(ect, 4),
                                delta_ridge_minus_official=round(er - eo, 4),
                                delta_ridge_minus_predct=round(er - ect, 4),
                                n_official_all=int(len(fo)),
                                MAE_official_all_anchors=round(mae(fo.pred_model, fo.label), 4)))
    sanity = pd.DataFrame(sanity_rows)
    sanity.to_csv(f"{AUD}/head_verdict_sanity.csv", index=False, encoding="utf-8-sig")

    # ---------- 汇总 ----------
    summ = dict(
        rule=dict(MAE_Q="mean|pred-label| on Q anchors",
                  MAE_P_cv="5-fold CV MAE inside P (ridge head only)",
                  dMAE="MAE_Q - MAE_P_cv", keep="dMAE <= delta, delta in {3,5,8}"),
        official_coverage=dict(east_official_anchors=int((off_at.port == "east").sum()),
                               west_official_anchors=int((off_at.port == "west").sum()),
                               e5_pairs_with_official_Q=int((e5.nQ_official > 0).sum()),
                               e5_pairs_total=len(e5),
                               e5_official_Q_anchors=int(e5.nQ_official.sum()),
                               e5_ridge_Q_anchor_rows=int(e5.nQ.sum())),
        e5_ridge_baseline_keep=base,
        e5_comparable_pairs=e5_comp[["pair_id", "family", "port", "q_win", "nQ", "nQ_official",
                                     "dMAE_ridge_full", "dMAE_ridge_sub", "dMAE_official_sub",
                                     "flip3", "flip5", "flip8"]].to_dict("records"),
        e5_comp_keep=dict(
            ridge_sub={f"keep{int(d)}": int((e5_comp.dMAE_ridge_sub <= d).sum()) for d in DELTAS},
            official={f"keep{int(d)}": int((e5_comp.dMAE_official_sub <= d).sum()) for d in DELTAS},
            flips={f"flip{int(d)}": int(e5_comp[f"flip{int(d)}"].sum()) for d in DELTAS}),
        e6=dict(n=len(e6c), MAE_P_cv_original=e6_base_orig,
                MAE_P_cv_reproduced=e6_base_reproduced,
                ridge_lambda_selected=lam, n_overlap_official=int(len(ov)),
                overlap_MAE_official=round(mae(ov.pred_model, ov.label), 4),
                overlap_MAE_oof_ridge=round(mae(ov.oof_pred, ov.label), 4),
                overlap_MAE_predct=round(mae(ov.pred_ct, ov.label), 4),
                head_gap=round(gap, 4), head_gap_predct=round(gap_ct, 4),
                ridge_keep={f"keep{int(d)}": int(e6c[f"ridge_keep{int(d)}"].sum()) for d in DELTAS},
                official_shift_keep={f"keep{int(d)}": int(e6c[f"official_keep{int(d)}"].sum()) for d in DELTAS},
                flips={f"flip{int(d)}": int(e6c[f"flip{int(d)}"].sum()) for d in DELTAS}),
        sanity=sanity.to_dict("records"),
        claimed_sanity=dict(east=0.47, west=3.92, source="E5E6_域报告 §3/§32, T0 备忘 §6"),
    )
    with open(f"{AUD}/head_verdict_summary.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2)

    lines = [
        "== hot-metal head 对照（ridge vs released point predictions） ==",
        f"E5 21 对中官方 Q 覆盖: {summ['official_coverage']['e5_pairs_with_official_Q']} 对",
        f"E5 ridge keep 基线: {base}",
        "E5 可比对的 Q 锚点子集:",
        e5_comp[["pair_id", "family", "nQ", "nQ_official", "dMAE_ridge_full",
                 "dMAE_ridge_sub", "dMAE_official_sub", "flip3", "flip5", "flip8"]].to_string(index=False),
        f"E5 子集 keep: {summ['e5_comp_keep']}",
        f"E6 ridge CV 基线原值 {e6_base_orig} / 重建 {e6_base_reproduced}, lambda={lam}",
        f"E6 官方重合锚点 n={len(ov)}, MAE_off={summ['e6']['overlap_MAE_official']}, "
        f"MAE_ridge_oof={summ['e6']['overlap_MAE_oof_ridge']}, head_gap={gap:+.3f}",
        f"E6 keep 原: {summ['e6']['ridge_keep']}; 平移后: {summ['e6']['official_shift_keep']}; "
        f"flips: {summ['e6']['flips']}",
        "sanity（可复现口径）:", sanity.to_string(index=False),
        "论文/域报告声称 sanity: east +0.47, west +3.92 (口径未存档, 见报告讨论)",
    ]
    txt = "\n".join(lines)
    with open(f"{AUD}/head_verdict_report.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
