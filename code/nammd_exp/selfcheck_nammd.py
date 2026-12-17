# -*- coding: utf-8 -*-
"""Self-check of the NAMMD implementation on synthetic Gaussians."""
import numpy as np
from nammd_core import mmd_nammd_equal, median_sigma, rbf_kernel, dct_reject

rng = np.random.RandomState(0)


def official_statistics(X, Y, sigma, eps=1e-12):
    """Direct port of the authors' statistics_from_labels (equal n)."""
    n = len(X)
    Z = np.vstack([X, Y])
    K = rbf_kernel(Z, Z, sigma)
    labels_x = np.arange(n)
    labels_y = np.arange(n, 2 * n)
    count_x = np.bincount(labels_x, minlength=2 * n)
    count_y = np.bincount(labels_y, minlength=2 * n)
    k_x_count_x = K[labels_x] @ count_x
    k_y_count_y = K[labels_y] @ count_y
    k_x_count_y = K[labels_x] @ count_y
    k_y_count_x = K[labels_y] @ count_x
    k_xx_diag = K[labels_x, labels_x]
    k_yy_diag = K[labels_y, labels_y]
    k_xy_diag = K[labels_x, labels_y]
    h_sums = ((k_x_count_x - k_xx_diag) + (k_y_count_y - k_yy_diag)
              - (k_x_count_y - k_xy_diag) - (k_y_count_x - k_xy_diag))
    d_sums = 4.0 * (n - 1.0) - (k_x_count_x - k_xx_diag) - (k_y_count_y - k_yy_diag)
    mmd = h_sums.sum() / (n * (n - 1.0))
    nammd = h_sums.sum() / max(d_sums.sum(), eps)
    return mmd, nammd


print("formula consistency vs official port (should be ~0):")
for n in (10, 25, 50):
    X = rng.randn(n, 5)
    Y = rng.randn(n, 5) + 0.3
    s = median_sigma(X, Y)
    a = mmd_nammd_equal(X, Y, s)
    b = official_statistics(X, Y, s)
    print(f"  n={n}: d_mmd={abs(a['mmd']-b[0]):.2e}  d_nammd={abs(a['nammd']-b[1]):.2e}")

print("\nnull (P=Q) type-I at alpha=0.05:")
d = 10
for n in (10, 20, 50):
    rej = []
    for r in range(400):
        X = rng.randn(n, d)
        Y = rng.randn(n, d)
        s = median_sigma(X, Y)
        st = mmd_nammd_equal(X, Y, s)
        rej.append(dct_reject(st["nammd"], st["se_nammd"], 0.0, 0.05)[0])
    print(f"  n={n}: type-I={np.mean(rej):.3f}")

print("\npower vs shift (n=50, d=10):")
n = 50
for delta in (0.05, 0.1, 0.2, 0.4):
    rej = []
    for r in range(200):
        X = rng.randn(n, d)
        Y = rng.randn(n, d) + delta
        s = median_sigma(X, Y)
        st = mmd_nammd_equal(X, Y, s)
        rej.append(dct_reject(st["nammd"], st["se_nammd"], 0.0, 0.05)[0])
    print(f"  delta={delta}: power={np.mean(rej):.3f}")
