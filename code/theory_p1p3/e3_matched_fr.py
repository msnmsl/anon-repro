# -*- coding: utf-8 -*-
"""Supplementary: matched-false-reuse frontier, anchor_q vs anchor_only.

The main paired experiment compares at fixed nominal alpha. This script traces
each rule's false-reuse / retention frontier by shifting the decision threshold
by an offset c:

    anchor_q    : reuse iff hhat(z_Q) + q + c <= 0
    anchor_only : reuse iff q_anchor + c <= 0

For a target false-reuse t we take the largest c with FR(c) <= t and record the
resulting retention. anchor_only's FR(c) is a STEP function (all-or-none per
site), so we also report the randomized-threshold benchmark: mixing "abstain"
and "reuse-all" with probability p gives FR = p*P(S>0), retention = p, hence
the best attainable retention at FR=t is t / P(S>0). This is the fairest
matched-FR benchmark for the trivial rule.

RNG stream is replayed exactly as in e3_recal.py (see e3_anchor_only_baseline).
Offsets are used ONLY to trace decision frontiers, not to claim coverage validity.

Run:  <py310> theory_p1p3/e3_matched_fr.py
Output: theory_p1p3/results/e3_matched_fr.csv
"""
import os
import numpy as np
import pandas as pd
from e3_anchor_only_baseline import (HERE, RES, TABLE, FEATS, ALPHAS, KS,
                                     N_REPEATS, SEED, fit_model, quantile_q)

TARGETS = [0.025, 0.05, 0.10]
GRID = np.linspace(-2.0, 4.0, 241)


def frontier(s, upper_arr, offset_grid):
    """Return arrays FR(c), RET(c) evaluated on offset_grid."""
    pos = s > 0
    fr = np.array([np.mean(pos & (upper_arr <= c)) for c in offset_grid])
    ret = np.array([np.mean(upper_arr <= c) for c in offset_grid])
    return fr, ret


def pick(fr, ret, target):
    """Largest offset c with FR(c) <= target (max retention at the cap)."""
    ok = np.where(fr <= target + 1e-12)[0]
    if len(ok) == 0:
        return 0.0, 0.0
    j = ok[-1]
    return float(ret[j]), float(fr[j])


def main():
    df = pd.read_csv(TABLE, encoding="utf-8-sig")
    sources = sorted(df["source"].unique())
    rows = []
    # single global stream exactly as e3_recal.py
    rng = np.random.RandomState(SEED)
    for alpha in ALPHAS:
        for src in sources:
            test_all = df[df["source"] == src]
            pool = df[df["source"] != src]
            if len(test_all) < 4 or len(pool) < 10:
                continue
            model = fit_model(pool, alpha)
            for _ in range(N_REPEATS):
                rng.permutation(len(pool))
            for k in KS:
                if len(test_all) < k + 2:
                    continue
                acc = {m: {t: [] for t in TARGETS} for m in ("anchor_q", "anchor_only")}
                rnd = {t: [] for t in TARGETS}
                for _ in range(N_REPEATS):
                    idx = rng.permutation(len(test_all))
                    anc = test_all.iloc[idx[:k]]
                    test = test_all.iloc[idx[k:]]
                    s_anc = anc["S"].to_numpy(float)
                    s_test = test["S"].to_numpy(float)
                    pred_anc = model.predict(anc[FEATS])
                    q_q = quantile_q(s_anc - pred_anc, alpha)
                    upper_q = model.predict(test[FEATS]) + q_q
                    q_only = quantile_q(s_anc, alpha)
                    upper_only = np.full(len(s_test), q_only)

                    # exact step-frontier: decisions only change at upper values
                    cand_q = np.unique(np.concatenate([upper_q - 1e-12,
                                                       upper_q + 1e-12]))
                    cand_o = np.unique(np.array([q_only - 1e-12, q_only + 1e-12]))
                    fr_q, ret_q = frontier(s_test, upper_q, cand_q)
                    fr_o, ret_o = frontier(s_test, upper_only, cand_o)
                    p_pos = float(np.mean(s_test > 0))
                    for t in TARGETS:
                        rq, fq = pick(fr_q, ret_q, t)
                        ro, fo = pick(fr_o, ret_o, t)
                        acc["anchor_q"][t].append((rq, fq))
                        acc["anchor_only"][t].append((ro, fo))
                        rnd[t].append(min(1.0, t / p_pos) if p_pos > 0 else 0.0)
                for _ in range(N_REPEATS):
                    rng.permutation(len(test_all))

                for t in TARGETS:
                    for m in ("anchor_q", "anchor_only"):
                        arr = np.array(acc[m][t])
                        rows.append({
                            "alpha": alpha, "source": src, "k": k,
                            "target_fr": t, "setting": m,
                            "retention_at_fr": float(arr[:, 0].mean()),
                            "achieved_fr": float(arr[:, 1].mean()),
                            "n_source": len(test_all), "n_repeats": N_REPEATS,
                        })
                    rows.append({
                        "alpha": alpha, "source": src, "k": k,
                        "target_fr": t, "setting": "anchor_only_randomized",
                        "retention_at_fr": float(np.mean(rnd[t])),
                        "achieved_fr": float(t),
                        "n_source": len(test_all), "n_repeats": N_REPEATS,
                    })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "e3_matched_fr.csv"), index=False, encoding="utf-8-sig")
    summ = out.assign(w=lambda d: d.retention_at_fr * d.n_source) \
              .groupby(["alpha", "k", "target_fr", "setting"]).apply(
                  lambda g: pd.Series({
                      "retention_at_fr": g.w.sum() / g.n_source.sum(),
                      "achieved_fr": np.average(g.achieved_fr, weights=g.n_source),
                      "n_sources": len(g)}), include_groups=False).reset_index()
    summ.to_csv(os.path.join(RES, "e3_matched_fr_summary.csv"),
                index=False, encoding="utf-8-sig")
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
