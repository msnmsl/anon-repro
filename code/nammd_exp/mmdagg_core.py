# -*- coding: utf-8 -*-
"""MMDAgg multi-bandwidth permutation two-sample test (Schrab et al., JMLR 2023).

Implements Algorithm 1 of "MMD Aggregated Two-Sample Test" with:
  * the adaptive parameter-free bandwidth collection of Section 5.2: a
    geometric grid of N=10 bandwidths discretising [lam_min/2, 2*lam_max],
    where lam_min/lam_max are the min/max cross-sample distances (computed on
    <=250 points per side, per the paper's footnote 7), with uniform weights;
  * permutation calibration (their Section 3.2.1): B1 permutations for the
    per-bandwidth quantiles, an independent set of B2 permutations for the
    bisection level correction (their Step 2), B3 bisection iterations;
  * the unbiased U-statistic MMD^2 as the per-bandwidth statistic.

Deviation from the paper (documented): the absolute floors 0.1 / 0.3 on
lam_min / lam_max assume unit-scale data and are OFF by default (use_floors).
Our inputs are per-feature z-scored, so cross-distances are O(sqrt(d)) and the
floors never bind; for 1-D problems in raw units they would distort the grid.

Fast paths: the pooled squared-distance matrix is built once per test; kernel
matrices are consumed one bandwidth at a time; per-replicate statistics come
from batched membership mat-vecs (K @ M), O(N^2 * B) per bandwidth total.
"""
import numpy as np


def pooled_d2(P):
    """Squared euclidean distance matrix of the rows of P."""
    P = np.asarray(P, dtype=np.float64)
    sq = (P * P).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (P @ P.T)
    np.maximum(D2, 0.0, out=D2)
    np.fill_diagonal(D2, 0.0)
    return D2


def adaptive_bandwidths(X, Y, n_grid=10, use_floors=False, cap=250, rng=None):
    """Section 5.2 bandwidth grid from cross-sample distances.

    Returns (bandwidths, lam_min, lam_max).  Distances are computed on at most
    `cap` points per side (paper footnote 7).
    """
    rng = rng or np.random.default_rng(0)
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    if len(X) > cap:
        Xs = X[np.sort(rng.choice(len(X), cap, replace=False))]
    else:
        Xs = X
    if len(Y) > cap:
        Ys = Y[np.sort(rng.choice(len(Y), cap, replace=False))]
    else:
        Ys = Y
    d2 = ((Xs[:, None, :] - Ys[None, :, :]) ** 2).sum(-1).ravel()
    d = np.sqrt(d2[d2 > 0])  # ignore exact duplicates for the min
    if len(d) == 0:
        return np.full(n_grid, 1.0), 1.0, 1.0
    lam_min, lam_max = float(d.min()), float(d.max())
    if use_floors:  # paper's unit-scale floors (Sec 5.2), off by default
        if lam_min < 0.1:
            lam_min = float(np.percentile(d, 5))
            if lam_min < 0.1:
                lam_min = 0.1
        lam_max = max(lam_max, 0.3)
    elif lam_min <= 0:
        lam_min = float(np.percentile(d, 5)) or 1e-3
    bws = np.geomspace(lam_min / 2.0, 2.0 * lam_max, n_grid)
    return bws, lam_min, lam_max


def _mmd_u_from_blocksums(K, M, m, n):
    """Unbiased MMD^2 for each membership column of M ((N, B) 0/1 float).

    Uses total-sum algebra: with r = K @ M,
      S_AA_incl = sum_i M[i] r[i],  S_AB = sum_i (1-M[i]) r[i],
      S_BB_incl = T - S_AA_incl - 2 S_AB  (T = K.sum()).
    Diagonals of the RBF kernel are 1, so off-diagonal sums subtract m / n.
    """
    r = K @ M
    saa_incl = (M * r).sum(0)
    sab = r.sum(0) - saa_incl
    sbb_incl = K.sum() - saa_incl - 2.0 * sab
    saa = saa_incl - m  # diag(A) = m
    sbb = sbb_incl - n  # diag(B) = n
    return saa / (m * (m - 1.0)) + sbb / (n * (n - 1.0)) - 2.0 * sab / (m * n)


def mmdagg_test(X, Y, alpha=0.05, B1=99, B2=99, B3=30, n_grid=10,
                seed=0, use_floors=False, return_all=False):
    """MMDAgg permutation test of H0: F_X == F_Y (Algorithm 1, JMLR 2023).

    Returns dict with:
      reject   bool            final MMDAgg decision at level `alpha`
      pvals    (n_grid,)       per-bandwidth permutation p-values
      u_hat    float           bisection-corrected level parameter
      mmd_obs  (n_grid,)       unbiased MMD^2 per bandwidth (observed split)
      bws      (n_grid,)       bandwidth grid
      exc_max  float           max over bw of (obs - perm_mean)/perm_sd,
                               a bandwidth-free evidence score (for screening)
      min_p    float           min over bw of the per-bandwidth p-values
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    m, n = len(X), len(Y)
    if m < 2 or n < 2:
        raise ValueError("need >= 2 points per sample")
    pooled = np.vstack([X, Y])
    N = m + n
    D2 = pooled_d2(pooled)

    rng = np.random.default_rng(seed)
    bws, lam_min, lam_max = adaptive_bandwidths(X, Y, n_grid, use_floors, rng=rng)

    # membership matrices: observed partition + B1+B2 random permutations
    B_tot = B1 + B2
    perms = np.argsort(rng.random((B_tot, N)), axis=1)  # each row a permutation
    M_perm = np.zeros((N, B_tot))
    cols = np.broadcast_to(np.arange(B_tot)[:, None], (B_tot, m))
    M_perm[perms[:, :m], cols] = 1.0
    M_obs = np.zeros(N)
    M_obs[:m] = 1.0

    w = 1.0 / n_grid
    mmd_obs = np.empty(n_grid)
    mp_all = np.empty((B_tot, n_grid))
    for j, s in enumerate(bws):
        K = np.exp(-D2 / (2.0 * s * s))
        mmd_obs[j] = _mmd_u_from_blocksums(K, M_obs[:, None], m, n)[0]
        mp_all[:, j] = _mmd_u_from_blocksums(K, M_perm, m, n)
        del K

    p1 = mp_all[:B1]
    p2 = mp_all[B1:]
    pvals = (1.0 + (p1 >= mmd_obs[None, :]).sum(0)) / (B1 + 1.0)

    # sorted pools (B1 permutations + the observed value), per bandwidth
    pool = np.sort(np.vstack([p1, mmd_obs[None, :]]), axis=0)  # (B1+1, n_grid)

    def q_thresh(u):
        """(1 - u*w) empirical quantile of the pool, linearly interpolated.

        The paper uses the ceil-rounded order statistic, which at small B1
        makes the achievable threshold set so coarse that the max over
        bandwidths cannot be levelled near alpha (systematic conservatism,
        verified empirically at B1<=199).  Linear interpolation keeps the
        test within O(1/B1) of the exact permutation level.
        """
        h = np.clip((B1 + 1) * (1.0 - u * w) - 1.0, 0.0, B1)  # 0-based position
        lo_i = np.floor(h).astype(int)
        hi_i = np.minimum(lo_i + 1, B1)
        frac = h - lo_i
        return pool[lo_i, :] * (1.0 - frac) + pool[hi_i, :] * frac

    # Step 2: bisection for the level-correction parameter u_hat
    lo, hi = 0.0, 1.0 / w
    for _ in range(B3):
        u = 0.5 * (lo + hi)
        thr = q_thresh(u)
        rej_b = (p2 > thr[None, :]).any(axis=1)
        if rej_b.mean() <= alpha:
            lo = u
        else:
            hi = u
    u_hat = lo
    thr = q_thresh(u_hat)
    reject = bool((mmd_obs > thr).any())

    pm = mp_all.mean(0)
    ps = mp_all.std(0)
    exc = (mmd_obs - pm) / np.maximum(ps, 1e-300)
    out = dict(reject=reject, pvals=pvals, u_hat=float(u_hat),
               mmd_obs=mmd_obs, bws=bws, lam_min=lam_min, lam_max=lam_max,
               exc_max=float(exc.max()), min_p=float(pvals.min()))
    if return_all:
        out["mp_all"] = mp_all
    return out


def mmdagg_decision(X, Y, alpha=0.05, **kw):
    """Convenience wrapper: returns just the reject flag."""
    return mmdagg_test(X, Y, alpha=alpha, **kw)["reject"]


if __name__ == "__main__":
    # self-check against nammd_core on a Gaussian mean shift
    rng = np.random.default_rng(7)
    A = rng.normal(size=(120, 8))
    B = rng.normal(size=(120, 8)) + 0.35
    r = mmdagg_test(A, B, seed=1)
    print("shift .35:", r["reject"], "exc_max", round(r["exc_max"], 2),
          "min_p", round(r["min_p"], 4))
    r0 = mmdagg_test(rng.normal(size=(120, 8)), rng.normal(size=(120, 8)), seed=1)
    print("H0      :", r0["reject"], "exc_max", round(r0["exc_max"], 2),
          "min_p", round(r0["min_p"], 4))
