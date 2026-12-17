# -*- coding: utf-8 -*-
"""NAMMD core (official-formula implementation, equal sample sizes).

Reference: Zhou et al., "Are Two Datasets Close Enough With Statistical
Significance? A Kernel Distributional Closeness Testing Approach",
arXiv:2507.12843 (ICML 2026).  The h/d influence-function formulas below follow
the authors' official demo `demos/mixture_gaussian_dct.py`.
"""
import numpy as np
from scipy.spatial.distance import pdist


def rbf_kernel(X, Y, sigma):
    """RBF kernel k(x,y)=exp(-||x-y||^2/(2*sigma^2))."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    d2 = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-d2 / (2.0 * sigma ** 2))


def median_sigma(X, Y, factor=1.0):
    """Median heuristic on the pooled sample."""
    Z = np.vstack([np.asarray(X, float), np.asarray(Y, float)])
    d = pdist(Z, metric="euclidean")
    med = float(np.median(d))
    if med <= 0:
        med = 1.0
    return factor * med


def _hd_terms(X, Y, sigma):
    """Internal: per-observation h/d terms and totals (equal n)."""
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    n = len(X)
    if n != len(Y) or n < 4:
        raise ValueError("equal sample size >= 4 required")
    Kxx = rbf_kernel(X, X, sigma)
    Kyy = rbf_kernel(Y, Y, sigma)
    Kxy = rbf_kernel(X, Y, sigma)

    dxx = np.diag(Kxx)
    dyy = np.diag(Kyy)
    dxy = np.diag(Kxy)

    kx_cx = Kxx.sum(axis=1)
    ky_cy = Kyy.sum(axis=1)
    kx_cy = Kxy.sum(axis=1)
    ky_cx = Kxy.sum(axis=0)

    h = ((kx_cx - dxx) + (ky_cy - dyy)
         - (kx_cy - dxy) - (ky_cx - dxy))
    d = 4.0 * (n - 1.0) - (kx_cx - dxx) - (ky_cy - dyy)
    return h, d


def mmd_nammd_equal(X, Y, sigma, eps=1e-12):
    """MMD^2 and NAMMD for two equal-size samples, plus asymptotic SEs.

    Returns dict with mmd, nammd, se_mmd, se_nammd, n.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    n = len(X)
    if n != len(Y) or n < 4:
        raise ValueError("equal sample size >= 4 required")
    h, d = _hd_terms(X, Y, sigma)
    num = h.sum()
    den = d.sum()
    mmd = num / (n * (n - 1.0))
    nammd = num / max(den, eps)
    reg = den / (n * (n - 1.0))

    h_rows = h / (n - 1.0)
    d_rows = d / (n - 1.0)
    se_mmd = 2.0 * np.std(h_rows, ddof=1) / np.sqrt(n)
    infl = (h_rows - nammd * d_rows) / max(reg, eps)
    se_nammd = 2.0 * np.std(infl, ddof=1) / np.sqrt(n)

    return {
        "n": n,
        "mmd": float(mmd),
        "nammd": float(nammd),
        "se_mmd": float(max(se_mmd, eps)),
        "se_nammd": float(max(se_nammd, eps)),
    }


def cluster_robust_se(X, Y, sigma, group_ids_x, group_ids_y, eps=1e-12):
    """Cluster-robust SE analog for repeated images of the same physical sample.

    Aggregates the per-observation influence terms within each sample and uses
    the number of samples (clusters) as the effective n.  For singleton
    clusters this reduces exactly to the official asymptotic SE.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    n = len(X)
    h, d = _hd_terms(X, Y, sigma)
    num, den = h.sum(), d.sum()
    nammd = num / max(den, eps)
    gx = np.asarray(group_ids_x)
    ux = np.unique(gx)
    psi = []
    for s in ux:
        idx = gx == s
        H = h[idx].sum()
        D = d[idx].sum()
        psi.append((H - nammd * D) / max(den, eps))
    psi = np.asarray(psi)
    m = len(psi)
    # singleton-cluster limit reproduces the official 2*std(infl)/sqrt(n) formula
    se = 2.0 * np.sqrt(m) * np.std(psi, ddof=1)
    return float(max(se, eps))


def dct_reject(stat, se, epsilon, alpha, side="greater"):
    """NAMMD-based DCT: reject H0: NAMMD <= epsilon if stat > epsilon + z*se."""
    from scipy.stats import norm
    z = norm.ppf(1.0 - alpha) if side == "greater" else norm.ppf(alpha)
    threshold = epsilon + z * se
    return bool(stat > threshold), float(threshold)


def cluster_bootstrap_nammd_se(X, group_ids, Y, group_ids_y, sigma,
                               n_boot=200, seed=1234):
    """Cluster-robust SE of NAMMD when rows are repeated images of a sample.

    X: (n_x,d) image features of batch; group_ids: sample id per row.
    Y: (n_y,d) image features of calibration; group_ids_y: sample id per row.
    Each bootstrap resamples samples with replacement (keeping all images of a
    sample), then computes NAMMD with equal total sample sizes.
    """
    rng = np.random.RandomState(seed)
    gx = np.asarray(group_ids)
    gy = np.asarray(group_ids_y)
    ux = np.unique(gx)
    uy = np.unique(gy)
    # equal number of samples per side, matching the smaller side
    m = min(len(ux), len(uy))
    vals = []
    for _ in range(n_boot):
        sx = rng.choice(ux, m, replace=True)
        sy = rng.choice(uy, m, replace=True)
        Xb = np.vstack([X[gx == s] for s in sx])
        Yb = np.vstack([Y[gy == s] for s in sy])
        # equal number of rows is not guaranteed across bootstrap draws;
        # truncate to the common row count (all samples have k images, so
        # this is exact when k is constant)
        nb = min(len(Xb), len(Yb))
        vals.append(mmd_nammd_equal(Xb[:nb], Yb[:nb], sigma)["nammd"])
    return float(np.std(vals, ddof=1))
