# -*- coding: utf-8 -*-
"""X1: effective sample size and power of the NAMMD acceptance test.

Compares three ways of handling the nested structure:
  naive_image   : all m*k images, asymptotic SE with n=m*k (ignores clustering)
  sample_mean   : mean embedding per physical sample, n=m
  cluster_image : all m*k images, cluster-robust SE over m samples
"""
import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (PROJ, OUT_DIR, load_dataset, build_caches, load_models, to_tensor,
                    extract_resnet_features)
from nammd_core import _hd_terms, median_sigma

os.makedirs(OUT_DIR, exist_ok=True)
ALPHA = 0.05
Z = norm.ppf(1 - ALPHA)
N_TYPEI = 120
N_POWER = 60
MS = [5, 10, 15, 20, 25]
KS = [1, 2, 3, 6]
SHIFTS = ["background_gray", "color_temp_0.92", "noise_sigma_10", "brightness_1.3"]
BANK_PATH = os.path.join(OUT_DIR, "x1_feature_bank.npz")
BANK_CONDITIONS = ["baseline"] + SHIFTS


# ---- perturbation functions (same definitions as X4) ----
def _np(im):
    return np.asarray(im.convert("RGB")).astype(np.float32)


def _pil(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), mode="RGB")


def perturb(im, mk, cond, rng):
    a = _np(im)
    if cond == "baseline":
        return _pil(a)
    if cond == "background_gray":
        mask = np.asarray(mk) > 127
        a = a.copy()
        a[mask] = 128
        return _pil(a)
    if cond == "color_temp_0.92":
        a = a.copy()
        a[..., 0] *= 0.92
        a[..., 2] *= 1.08
        return _pil(a)
    if cond == "noise_sigma_10":
        a = a + rng.normal(0, 10, a.shape)
        return _pil(a)
    if cond == "brightness_1.3":
        return _pil(a * 1.3)
    raise ValueError(cond)


def test_stats(X, Y, sigma, mode, groups_x=None, groups_y=None):
    """Return nammd, se, threshold for one of the three modes."""
    n = len(X)
    h, d = _hd_terms(X, Y, sigma)
    den = d.sum()
    nammd = h.sum() / max(den, 1e-12)
    if mode in ("naive_image", "sample_mean"):
        infl = n * (h - nammd * d) / max(den, 1e-12)
        se = 2.0 * np.std(infl, ddof=1) / np.sqrt(n)
    elif mode == "cluster_image":
        gx = np.asarray(groups_x)
        ux = np.unique(gx)
        psi = []
        for s in ux:
            idx = gx == s
            psi.append((h[idx].sum() - nammd * d[idx].sum()) / max(den, 1e-12))
        psi = np.asarray(psi)
        m = len(psi)
        se = 2.0 * np.sqrt(m) * np.std(psi, ddof=1)
    else:
        raise ValueError(mode)
    se = max(float(se), 1e-12)
    return float(nammd), se, float(Z * se)


# ==================== feature bank for train samples ====================
d = load_dataset()
train_ids = d["train_ids"]
train_names, train_sample = [], []
for s in train_ids:
    train_names += d["names"][s]
    train_sample += [s] * 6
train_sample = np.array(train_sample)
train_paths = [os.path.join(PROJ, "data", "raw", n) for n in train_names]

if os.path.exists(BANK_PATH):
    z = np.load(BANK_PATH, allow_pickle=True)
    bank = {c: z[c] for c in BANK_CONDITIONS}
    print("loaded feature bank", {c: v.shape for c, v in bank.items()})
else:
    print(f"building ROI cache for {len(train_paths)} train images ...")
    roi, full, masks = build_caches(train_paths)
    models_, _w = load_models()
    bank = {}
    for cond in BANK_CONDITIONS:
        rng = np.random.RandomState(1000 + BANK_CONDITIONS.index(cond))
        imgs = [perturb(im, mk, cond, rng) for im, mk in zip(roi, masks)]
        feats = []
        for i in range(0, len(imgs), 16):
            feats.append(extract_resnet_features(models_, to_tensor(imgs[i:i + 16])))
        bank[cond] = np.vstack(feats)
        print(f"  {cond}: {bank[cond].shape}")
    np.savez(BANK_PATH, **bank, sample=train_sample)
    print("saved", BANK_PATH)

# transform: standardize + PCA whiten fitted on baseline train images
sc = StandardScaler().fit(bank["baseline"])
pca = PCA(n_components=64, whiten=True, random_state=42).fit(sc.transform(bank["baseline"]))
print("PCA explained variance sum:", round(float(pca.explained_variance_ratio_.sum()), 4))


def trans(F):
    return pca.transform(sc.transform(F))


bank_t = {c: trans(bank[c]) for c in BANK_CONDITIONS}

# per-sample (6,64) arrays
sample_feats = {c: {} for c in BANK_CONDITIONS}
for c in BANK_CONDITIONS:
    for s in train_ids:
        sample_feats[c][s] = bank_t[c][train_sample == s]

cal_img = bank_t["baseline"]
cal_samp = np.stack([sample_feats["baseline"][s].mean(axis=0) for s in train_ids])
SIGMA_IMG = median_sigma(cal_img, cal_img)
SIGMA_SAMPLE = median_sigma(cal_samp, cal_samp)
print("sigma_img:", round(SIGMA_IMG, 3), "sigma_sample:", round(SIGMA_SAMPLE, 3))


def draw_pair(rng, m, k):
    ids = rng.choice(train_ids, 2 * m, replace=False)
    a, b = ids[:m], ids[m:]
    ka = {s: rng.choice(6, k, replace=False) for s in a}
    kb = {s: rng.choice(6, k, replace=False) for s in b}
    return a, b, ka, kb


def build_xy(cond_a, cond_b, a, b, ka, kb, mode):
    if mode == "sample_mean":
        X = np.stack([sample_feats[cond_a][s][ka[s]].mean(axis=0) for s in a])
        Y = np.stack([sample_feats[cond_b][s][kb[s]].mean(axis=0) for s in b])
        return X, Y, None, None
    X = np.vstack([sample_feats[cond_a][s][ka[s]] for s in a])
    Y = np.vstack([sample_feats[cond_b][s][kb[s]] for s in b])
    gx = np.repeat(np.array(a), ka[a[0]].shape[0])
    gy = np.repeat(np.array(b), kb[b[0]].shape[0])
    return X, Y, gx, gy


def image_mode_result(X, Y, sigma, gx):
    """Return (nammd, naive_se, cluster_se) from one kernel computation."""
    n = len(X)
    h, d = _hd_terms(X, Y, sigma)
    den = d.sum()
    nammd = h.sum() / max(den, 1e-12)
    infl = n * (h - nammd * d) / max(den, 1e-12)
    se_naive = 2.0 * np.std(infl, ddof=1) / np.sqrt(n)
    ux = np.unique(gx)
    psi = np.array([(h[gx == s].sum() - nammd * d[gx == s].sum()) / max(den, 1e-12)
                    for s in ux])
    se_cluster = 2.0 * np.sqrt(len(psi)) * np.std(psi, ddof=1)
    return float(nammd), max(float(se_naive), 1e-12), max(float(se_cluster), 1e-12)


def sample_mode_result(X, Y, sigma):
    return test_stats(X, Y, sigma, "sample_mean")


MODES = ("naive_image", "sample_mean", "cluster_image")
rows = []
for m in MS:
    for k in KS:
        # ---------- Type-I ----------
        rng = np.random.RandomState(100 * m + k)
        acc = {mode: [] for mode in MODES}
        for _ in range(N_TYPEI):
            a, b, ka, kb = draw_pair(rng, m, k)
            Xs, Ys, _, _ = build_xy("baseline", "baseline", a, b, ka, kb, "sample_mean")
            st, se, th = sample_mode_result(Xs, Ys, SIGMA_SAMPLE)
            acc["sample_mean"].append((st, se, th, st > th))
            Xi, Yi, gx, gy = build_xy("baseline", "baseline", a, b, ka, kb, "image")
            st, se_n, se_c = image_mode_result(Xi, Yi, SIGMA_IMG, gx)
            acc["naive_image"].append((st, se_n, Z * se_n, st > Z * se_n))
            acc["cluster_image"].append((st, se_c, Z * se_c, st > Z * se_c))
        for mode in MODES:
            arr = np.array(acc[mode])
            rows.append({"m_samples": m, "k_images": k, "mode": mode, "shift": "null",
                         "typeI": float(arr[:, 3].mean()),
                         "mean_nammd": float(arr[:, 0].mean()),
                         "mean_se": float(arr[:, 1].mean()),
                         "mean_threshold": float(arr[:, 2].mean()),
                         "power": np.nan})
        # ---------- power ----------
        for shift in SHIFTS:
            rng = np.random.RandomState(7000 + 100 * m + 10 * k + SHIFTS.index(shift))
            acc = {mode: [] for mode in MODES}
            for _ in range(N_POWER):
                a, b, ka, kb = draw_pair(rng, m, k)
                Xs, Ys, _, _ = build_xy("baseline", shift, a, b, ka, kb, "sample_mean")
                st, se, th = sample_mode_result(Xs, Ys, SIGMA_SAMPLE)
                acc["sample_mean"].append(st > th)
                Xi, Yi, gx, gy = build_xy("baseline", shift, a, b, ka, kb, "image")
                st, se_n, se_c = image_mode_result(Xi, Yi, SIGMA_IMG, gx)
                acc["naive_image"].append(st > Z * se_n)
                acc["cluster_image"].append(st > Z * se_c)
            for mode in MODES:
                rows.append({"m_samples": m, "k_images": k, "mode": mode, "shift": shift,
                             "typeI": np.nan, "mean_nammd": np.nan, "mean_se": np.nan,
                             "mean_threshold": np.nan,
                             "power": float(np.mean(acc[mode]))})
        print(f"  m={m:2d} k={k} done")

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT_DIR, "x1_effective_sample_size.csv"),
           index=False, encoding="utf-8-sig")

# ==================== summary + figures ====================
ti = out[out["shift"] == "null"]
print("\n=== Type-I (alpha=0.05) ===")
print(ti.pivot_table(index=["m_samples", "k_images"], columns="mode", values="typeI")
      .round(3).to_string())

pw = out[out["shift"] != "null"]
print("\n=== Power at k=6 ===")
print(pw[pw["k_images"] == 6]
      .pivot_table(index=["shift", "m_samples"], columns="mode", values="power")
      .round(3).to_string())

# figure: type-I vs k at m=20
plt.figure(figsize=(6, 4))
for mode, g in ti[ti["m_samples"] == 20].groupby("mode"):
    plt.plot(g["k_images"], g["typeI"], marker="o", label=mode)
plt.axhline(0.05, color="k", ls="--", lw=0.8)
plt.xlabel("images per sample (k)")
plt.ylabel("Type-I rejection rate")
plt.title("X1 Type-I vs k (m=20 samples)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "x1_typeI_vs_k.png"), dpi=160)
plt.close()

# figure: power vs m at k=6, per shift
fig, axes = plt.subplots(1, len(SHIFTS), figsize=(4 * len(SHIFTS), 3.6), sharey=True)
for ax, shift in zip(axes, SHIFTS):
    for mode, g in pw[(pw["shift"] == shift) & (pw["k_images"] == 6)].groupby("mode"):
        plt.sca(ax)
        plt.plot(g["m_samples"], g["power"], marker="o", label=mode)
    ax.set_title(shift, fontsize=9)
    ax.set_xlabel("physical samples m")
    ax.axhline(0.8, color="k", ls="--", lw=0.7)
axes[0].set_ylabel("power")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "x1_power_vs_m.png"), dpi=160)
plt.close()
print("\nsaved:", os.path.join(OUT_DIR, "x1_effective_sample_size.csv"))
