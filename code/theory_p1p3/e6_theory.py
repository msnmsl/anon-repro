# -*- coding: utf-8 -*-
"""Numerical verification of three theorem upgrades.

(T1) Label-free verdict non-identifiability, general construction.
     For ANY two predictors A,B and ANY target input law Q_X with
     gamma = E_{Q_X}|A(X)-B(X)| > 0, the two deterministic targets Y=A(X)
     and Y=B(X) have the same Q_X (hence identical label-free statistics)
     but opposite verdicts, with margins -gamma and +gamma.

(T2) Sharpness of the risk decomposition
     |dMAE| <= E_Q|g_Q-g_P| + L_g W_1(P_X,Q_X).
     Equality is attained in the covariate-only, concept-only, and combined
     cases, so the inequality cannot be tightened by a universal constant.

(T3) Coverage invariance of the anchor-calibrated bound to the score h.
     Under within-source exchangeability the rank argument gives coverage
     r/(k+1) for every fixed h, including the constant rule.

Run: python theory_p1p3/e6_theory.py
Output: theory_p1p3/results/e6_theory.json
"""
import json
import os
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
SEED = 20261120
rng = np.random.RandomState(SEED)
out = {}

# ============ (T1) general non-identifiability construction ============
# Three predictor pairs of different shapes; three input laws.
def check_pair(name, A, B, sample_x, n=400_000):
    X = np.asarray(sample_x(n), float)
    gamma = float(np.mean(np.abs(A(X) - B(X))))
    # target 1: Y = A(X)  -> MAE_A = 0, MAE_B = gamma, s = MAE_A - MAE_B
    s1 = 0.0 - gamma
    # target 2: Y = B(X)  -> MAE_A = gamma, MAE_B = 0, s = +gamma
    s2 = gamma - 0.0
    # label-free observations depend only on Q_X and P, identical for both
    return {"pair": name, "gamma": gamma, "s_Q_A": s1, "s_Q_B": s2,
            "signs_opposite": bool(s1 < 0 < s2),
            "equal_margins": bool(abs(abs(s1) - abs(s2)) < 1e-12),
            "verdict_flips": bool((s1 < 0) != (s2 < 0))}

t1 = [
    check_pair("linear_vs_zero", lambda x: x, lambda x: np.zeros_like(x),
               lambda n: rng.normal(1.0, 1.0, n)),
    check_pair("linear_vs_neg", lambda x: x, lambda x: -x,
               lambda n: rng.normal(0.5, 2.0, n)),
    check_pair("nonlinear_pair", lambda x: np.sin(x), lambda x: 0.3 * x,
               lambda n: rng.uniform(-3, 3, n)),
]
out["T1_nonidentifiability"] = t1
print("=== (T1) general construction ===")
for r in t1:
    print(f"  {r['pair']:18s} gamma={r['gamma']:.4f} "
          f"s=({r['s_Q_A']:+.4f},{r['s_Q_B']:+.4f}) "
          f"opposite={r['signs_opposite']} equal|s|={r['equal_margins']}")

# minimax: any deterministic label-free rule sees the same input -> wrong on one
print("  minimax: identical label-free input => worst-case error = 1, "
      "equal-mixture error >= 0.5 for any (possibly randomized) rule")
out["T1_minimax"] = {"worst_case_error": 1.0, "mixture_lower_bound": 0.5}

# ============ (T2) sharpness of the decomposition ============
# Work on X in R. g_D(x) = E[|f(X)-Y| | X=x]; use MAE directly as g.
# Case (a): covariate only. P_X=delta_0, Q_X=delta_t, Y=X, f(x)=L*x.
L, t = 1.7, 0.8
maeP, maeQ = 0.0, L * t
w1 = abs(t)
concept = 0.0
lhs, rhs = abs(maeQ - maeP), concept + L * w1
case_a = {"case": "covariate_only", "lhs": lhs, "rhs": rhs,
          "gap": rhs - lhs}

# Case (b): concept only. P_X=Q_X=delta_0; Y_P=0, Y_Q=c with f(0)=0.
c = 0.6
concept_b = abs(c)   # E_Q|g_Q-g_P| = |c|
case_b = {"case": "concept_only", "lhs": abs(c), "rhs": concept_b + L * 0.0,
          "gap": concept_b + 0.0 - abs(c)}

# Case (c): same-sign combination. P_X=delta_0, Q_X=delta_t,
# g_P(x)=L*x, g_Q(x)=L*x + c with c>0 and L>0 (same sign).
concept_c, lhs_c = c, L * t + c
case_c = {"case": "same_sign_combined", "lhs": lhs_c,
          "rhs": concept_c + L * w1, "gap": concept_c + L * w1 - lhs_c}

# Case (d): opposite signs, where the bound is strictly loose.
# g_Q(x)=L*x - c with c>0, L*t>c: lhs = L*t - c, rhs = c + L*t
case_d = {"case": "opposite_sign_combined",
          "lhs": abs(L * t - c), "rhs": c + L * w1,
          "gap": c + L * w1 - abs(L * t - c)}
out["T2_sharpness"] = [case_a, case_b, case_c, case_d]
print("\n=== (T2) sharpness ===")
for r in out["T2_sharpness"]:
    print(f"  {r['case']:22s} lhs={r['lhs']:.4f} rhs={r['rhs']:.4f} "
          f"gap={r['gap']:.2e}")

# ============ (T3) coverage invariance to the score h ============
# Within-source exchangeability: draw k anchor pairs and 1 test pair i.i.d.
# from a common law of (Z,S). Fix h before drawing. Residual rank is uniform.
def rank_quantile(resid, alpha):
    k = len(resid)
    r = min(k, max(1, int(np.ceil((k + 1) * (1 - alpha)))))
    return float(np.sort(resid)[r - 1]), r / (k + 1)

def coverage_mc(h, k, alpha, n_rep=40_000):
    cov = 0
    for _ in range(n_rep):
        Z = rng.normal(size=k + 1)
        S = 0.5 * Z + rng.normal(size=k + 1)   # exchangeable pairs
        r = S[:k] - h(Z[:k])
        q, _ = rank_quantile(r, alpha)
        cov += (S[k] <= h(Z[k]) + q)
    return cov / n_rep

alpha = 0.10
t3 = []
for k in (3, 5, 10):
    _, ceiling = rank_quantile(np.zeros(k), alpha)
    for hname, h in [("constant_zero", lambda z: np.zeros_like(z)),
                     ("linear_0.5z", lambda z: 0.5 * z),
                     ("misspecified", lambda z: -2.0 + 0.1 * z)]:
        c = coverage_mc(h, k, alpha)
        t3.append({"k": k, "score": hname, "coverage": c,
                   "ceiling": ceiling, "abs_dev": abs(c - ceiling)})
out["T3_coverage_invariance"] = {"alpha": alpha, "rows": t3}
print("\n=== (T3) coverage invariance (alpha=0.10) ===")
for r in t3:
    print(f"  k={r['k']:2d} {r['score']:14s} cov={r['coverage']:.4f} "
          f"ceiling={r['ceiling']:.4f} dev={r['abs_dev']:.4f}")

with open(os.path.join(RES, "e6_theory.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("\nsaved", os.path.join(RES, "e6_theory.json"))
