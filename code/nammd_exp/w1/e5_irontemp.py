# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""e5_irontemp.py — iron_temp 域 E5: 时间臂 + 跨口臂 (verdict 迁移分析)

verdict 机器 = 冻结 ImageNet efficientnet_b0 特征(2560-d, 见 irontemp_feat.py)
            + P 内 PCA32 + ridge 头(λ 由 P 内 5 折 CV 选取), MAE 对人工锚点 label。
  MAE_Q   = Q 锚点上 |pred-label| 均值 (最终头)
  MAE_Pcv = P 内 5 折 CV MAE (诚实参考误差)
  dMAE    = MAE_Q - MAE_Pcv,  bootstrap CI 对 Q 锚点重采样
  keep@δ  = dMAE <= δ, δ ∈ {3,5,8} °C
距离      = 锚点级标准化特征 (P,Q) 的 nammd + MMDAgg min_p/exc_max (无再聚合,
            锚点即独立测量事件; 与 slag 的批次聚合不同, 此处组=锚点本身)。

配对族:
  time_adj  同口相邻窗 (east 7d / west 10d, 两侧锚点各 >=8)
  time_gap  同口跨洞/远距对
  cross_port  跨口同期对 (设备+时段复合, 单独标记) + 全程对

输出: output_nammd_exp/irontemp_domain_20261030/
  e5_irontemp_pairs.csv   e5_irontemp_predictions.csv   e5_irontemp_report.txt
"""
import os, sys, zlib
import numpy as np
import pandas as pd

sys.path.insert(0, P("nammd_exp"))
from nammd_core import mmd_nammd_equal, median_sigma
from mmdagg_core import mmdagg_test

OUT = P("output_nammd_exp/irontemp_domain_20261030")
DELTAS = (3.0, 5.0, 8.0)
LAMBDAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
MIN_ANCHORS = 8

def pseed(tag):
    return int(zlib.crc32(tag.encode('utf-8')) % 99991)

# ---------------- 配对构造 ----------------
def windows(start, days, end, port, A):
    out, t0 = [], pd.Timestamp(start)
    while t0 < pd.Timestamp(end):
        t1 = t0 + pd.Timedelta(days=days)
        m = (A.port == port) & (A.t >= t0) & (A.t < t1)
        out.append(dict(port=port, t0=t0, t1=t1, n=int(m.sum())))
        t0 = t1
    return out

def build_pairs(A):
    pairs = []
    ew = windows('2026-06-20', 7, '2026-09-06', 'east', A)
    for i in range(len(ew) - 1):
        a, b = ew[i], ew[i + 1]
        if a['n'] >= MIN_ANCHORS and b['n'] >= MIN_ANCHORS:
            pairs.append(('time_adj', 'east', a, b))
    pairs.append(('time_gap', 'east', ew[2], ew[4]))            # 跨 7/11-18 数据洞
    pairs.append(('time_gap', 'east', ew[0], ew[10]))           # 6/20 周 -> 8/29 周
    pairs.append(('time_gap', 'east', ew[1], ew[10]))
    ww = windows('2026-06-21', 10, '2026-10-17', 'west', A)
    for i in range(len(ww) - 1):
        a, b = ww[i], ww[i + 1]
        if a['n'] >= MIN_ANCHORS and b['n'] >= MIN_ANCHORS:
            pairs.append(('time_adj', 'west', a, b))
    pairs.append(('time_gap', 'west', ww[0], ww[7]))            # 6/21 -> 8/30
    pairs.append(('time_gap', 'west', ww[1], ww[7]))
    cross = [('cross_port', 'east', 'west',
              dict(port='east', t0=pd.Timestamp('2026-07-25'), t1=pd.Timestamp('2026-08-01')),
              dict(port='west', t0=pd.Timestamp('2026-07-21'), t1=pd.Timestamp('2026-07-31'))),
             ('cross_port', 'east', 'west',
              dict(port='east', t0=pd.Timestamp('2026-08-01'), t1=pd.Timestamp('2026-08-08')),
              dict(port='west', t0=pd.Timestamp('2026-07-31'), t1=pd.Timestamp('2026-08-10')))]
    for fam, pp, qq, a, b in cross:
        na = int(((A.port == a['port']) & (A.t >= a['t0']) & (A.t < a['t1'])).sum())
        nb = int(((A.port == b['port']) & (A.t >= b['t0']) & (A.t < b['t1'])).sum())
        if na >= MIN_ANCHORS and nb >= MIN_ANCHORS:
            pairs.append((fam, (pp, qq), a, b))
    Af = dict(port='east', t0=pd.Timestamp('2026-06-20'), t1=pd.Timestamp('2026-09-06'))
    Bf = dict(port='west', t0=pd.Timestamp('2026-06-21'), t1=pd.Timestamp('2026-10-17'))
    pairs.append(('cross_port', ('east', 'west'), Af, Bf))       # 全程对
    return pairs

# ---------------- verdict 机器 ----------------
def ridge_verdict(XP, lp, XQ):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.metrics import mean_absolute_error
    mu, sd = XP.mean(0), XP.std(0) + 1e-8
    Ps = (XP - mu) / sd
    n_comp = max(2, min(32, len(XP) - 1))
    pca = PCA(n_components=n_comp, random_state=0).fit(Ps)
    Pp = pca.transform(Ps)
    kf = KFold(5, shuffle=True, random_state=0)
    best = (None, np.inf)
    for lam in LAMBDAS:
        errs = []
        for tr, va in kf.split(Pp):
            r = Ridge(alpha=lam).fit(Pp[tr], lp[tr])
            errs.append(mean_absolute_error(lp[va], r.predict(Pp[va])))
        m = float(np.mean(errs))
        if m < best[1]:
            best = (lam, m)
    lam, mae_p = best
    head = Ridge(alpha=lam).fit(Pp, lp)
    Qs = pca.transform((XQ - mu) / sd)
    pred_q = head.predict(Qs)
    return mae_p, lam, pred_q

def bootstrap_ci(err, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    bs = [np.abs(rng.choice(err, len(err), replace=True)).mean() for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def distances(XP, XQ, seed):
    mu, sd = np.vstack([XP, XQ]).mean(0), np.vstack([XP, XQ]).std(0) + 1e-8
    P = (XP - mu) / sd
    Q = (XQ - mu) / sd
    m = min(len(P), len(Q))
    sig = median_sigma(P, Q)
    rn = mmd_nammd_equal(P[np.linspace(0, len(P) - 1, m).astype(int)],
                         Q[np.linspace(0, len(Q) - 1, m).astype(int)], sig)
    nammd = rn['nammd'] if isinstance(rn, dict) else rn
    rr = mmdagg_test(P, Q, B1=299, B2=99, n_grid=10, seed=seed)
    return dict(nammd=float(nammd), exc_max=float(rr['exc_max']), min_p=float(rr['min_p']))

# ---------------- 主流程 ----------------
def main():
    A = pd.read_csv(f'{OUT}/anchor_table.csv')
    A['t'] = pd.to_datetime(A['t'])
    F = {p: np.load(f'{OUT}/features_{p}.npz', allow_pickle=True) for p in ['east', 'west']}
    AL = {}
    for p in ['east', 'west']:
        d = F[p]
        al = pd.DataFrame(dict(t=pd.to_datetime(d['t']), label=d['label'],
                               feat=list(d['feat']), split=d['split']))
        # 与 anchor_table 按最近时间对齐 (锚点表 t 来自锚窗帧, 特征表 t 同源)
        AL[p] = al.sort_values('t').reset_index(drop=True)

    def take(port, w):
        al = AL[port if isinstance(port, str) else port[0]]
        m = (al.t >= w['t0']) & (al.t < w['t1'])
        d = al[m]
        return np.stack(d.feat.values), d.label.values, d

    rows, long_pred = [], []
    pairs = build_pairs(A)
    print(f'pairs={len(pairs)}')
    for k, (fam, port, wp, wq) in enumerate(pairs):
        tag = f'{fam}|{port}|{wp["t0"].date()}->{wq["t1"].date()}'
        XP, lp, dp = take(port[0] if isinstance(port, tuple) else port, wp)
        XQ, lq, dq = take(port[1] if isinstance(port, tuple) else port, wq)
        if len(lp) < MIN_ANCHORS or len(lq) < MIN_ANCHORS:
            print(f'  skip {tag}: nP={len(lp)} nQ={len(lq)} (<{MIN_ANCHORS})')
            continue
        mae_p, lam, pred_q = ridge_verdict(XP, lp, XQ)
        err_q = pred_q - lq
        mae_q = float(np.abs(err_q).mean())
        lo, hi = bootstrap_ci(err_q, seed=pseed(tag))
        d = distances(XP, XQ, pseed(tag))
        row = dict(pair_id=k, family=fam, port=str(port),
                   p_win=f'{wp["t0"].date()}~{wp["t1"].date()}', nP=len(lp),
                   q_win=f'{wq["t0"].date()}~{wq["t1"].date()}', nQ=len(lq),
                   MAE_P_cv=round(mae_p, 3), lam=lam,
                   MAE_Q=round(mae_q, 3), CI_lo=round(lo, 3), CI_hi=round(hi, 3),
                   dMAE=round(mae_q - mae_p, 3), **{f'keep{int(x)}': int((mae_q - mae_p) <= x)
                                                    for x in DELTAS}, **{kk: round(vv, 6) for kk, vv in d.items()})
        rows.append(row)
        for j in range(len(lq)):
            long_pred.append(dict(pair_id=k, family=fam, port=str(port), t=dq.t.iloc[j],
                                  label=lq[j], pred=pred_q[j]))
        print(f'  [{k}] {tag}: nP={len(lp)} nQ={len(lq)} MAEp={mae_p:.2f} MAEq={mae_q:.2f} '
              f'dMAE={mae_q-mae_p:+.2f} nammd={d["nammd"]:.4f} min_p={d["min_p"]:.4f}')
    R = pd.DataFrame(rows)
    R.to_csv(f'{OUT}/e5_irontemp_pairs.csv', index=False)
    pd.DataFrame(long_pred).to_csv(f'{OUT}/e5_irontemp_predictions.csv', index=False)

    lines = ['E5 iron_temp 时间臂+跨口臂结果', '=' * 60]
    for fam in ['time_adj', 'time_gap', 'cross_port']:
        s = R[R.family == fam]
        if len(s) == 0:
            continue
        lines.append(f'\n--- {fam} ({len(s)} 对) ---')
        lines.append(s.to_string(index=False))
        for dmet in ['nammd', 'min_p']:
            if len(s) >= 4:
                from scipy.stats import spearmanr
                rho, pv = spearmanr(s[dmet], s.dMAE)
                lines.append(f'  rho({dmet}, dMAE) = {rho:+.3f} (p={pv:.3f}, n={len(s)})')
        lines.append(f'  keep@3/5/8 = {int(s.keep3.sum())}/{len(s)} | {int(s.keep5.sum())}/{len(s)} | {int(s.keep8.sum())}/{len(s)}')
    open(f'{OUT}/e5_irontemp_report.txt', 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines))

if __name__ == '__main__':
    main()
