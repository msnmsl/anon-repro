# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""E2 real: 36 acquisition-condition perturbations on the iron test set.

Computes label-free distances (sliced W1, MMD) between baseline and perturbed
features, then tests the P2 prediction: distance should track error inflation
only in covariate-dominated families.

Run: python theory_p1p3/e2_real.py
Outputs: theory_p1p3/results/e2_real.csv, e2_real_distance.png
"""
import io
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
sys.path.insert(0, P("nammd_exp"))
from common import (PROJ, OUT_DIR, load_dataset, build_caches, load_models,
                    to_tensor, extract_resnet_features)  # noqa: E402

RNG = np.random.RandomState(20261109)
X4_CSV = os.path.join(PROJ, "output_nammd_exp", "x4_domain_error.csv")


def _np(im):
    return np.asarray(im.convert("RGB")).astype(np.float32)


def _pil(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), mode="RGB")


def cond_brightness(a, m, p):
    return np.clip(a * p, 0, 255), m


def cond_contrast(a, m, p):
    mu = a.mean()
    return np.clip(mu + (a - mu) * p, 0, 255), m


def cond_gamma(a, m, p):
    lut = ((np.arange(256) / 255.0) ** p * 255.0).astype(np.uint8)
    return lut[np.clip(a, 0, 255).astype(np.uint8)].astype(np.float32), m


def cond_saturation(a, m, p):
    gray = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])[..., None]
    return np.clip(gray + (a - gray) * p, 0, 255), m


def cond_colortemp(a, m, p):
    a = a.copy()
    a[..., 0] *= p
    a[..., 2] *= (2.0 - p)
    return np.clip(a, 0, 255), m


def cond_noise(a, m, p):
    return np.clip(a + RNG.normal(0, p, a.shape), 0, 255), m


def cond_jpeg(a, m, p):
    buf = io.BytesIO()
    _pil(a).save(buf, format="JPEG", quality=int(p))
    buf.seek(0)
    return _np(Image.open(buf)), m


def cond_blur(a, m, p):
    return _np(_pil(a).filter(ImageFilter.GaussianBlur(radius=p))), m


def cond_downscale(a, m, p):
    im = _pil(a)
    s = max(8, int(224 * p))
    im = im.resize((s, s), Image.BICUBIC).resize((224, 224), Image.BICUBIC)
    return _np(im), m


def cond_rotate(a, m, p):
    im = _pil(a).rotate(p, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    mm = m.rotate(p, resample=Image.NEAREST, fillcolor=255)
    return _np(im), mm


def cond_zoom(a, m, p):
    im = _pil(a)
    s = int(224 / p)
    box = ((224 - s) // 2, (224 - s) // 2, (224 - s) // 2 + s, (224 - s) // 2 + s)
    return (_np(im.crop(box).resize((224, 224), Image.BICUBIC)),
            m.crop(box).resize((224, 224), Image.NEAREST))


def cond_shift(a, m, p):
    im = _pil(a)
    dx = int(224 * p)
    canvas = Image.new("RGB", (224, 224), (255, 255, 255))
    canvas.paste(im, (dx, dx))
    mm = Image.new("L", (224, 224), 255)
    mm.paste(m, (dx, dx))
    return _np(canvas), mm


def cond_background(a, m, p):
    bg = np.zeros_like(a)
    if p == "gray":
        bg[:] = 128
    elif p == "darkgray":
        bg[:] = 80
    else:
        yy, xx = np.mgrid[0:224, 0:224]
        base = 115 + 18 * np.sin(xx / 18.0) + 12 * np.cos(yy / 23.0)
        bg = np.repeat(base[..., None], 3, axis=2)
        bg += RNG.normal(0, 6, bg.shape)
        bg = np.clip(bg, 0, 255)
    mask = np.asarray(m) > 127
    out = a.copy()
    out[mask] = bg[mask]
    return out, m


def build_conditions():
    c = [("baseline", "reference", "none", None)]
    for p in (0.85, 1.15, 1.30):
        c.append((f"brightness_{p}", "photometric", p, cond_brightness))
    for p in (0.85, 1.15, 1.30):
        c.append((f"contrast_{p}", "photometric", p, cond_contrast))
    for p in (0.85, 1.15):
        c.append((f"gamma_{p}", "photometric", p, cond_gamma))
    for p in (0.92, 1.08):
        c.append((f"color_temp_{p}", "photometric", p, cond_colortemp))
    for p in (0.70, 1.30):
        c.append((f"saturation_{p}", "photometric", p, cond_saturation))
    for p in (5, 10, 20):
        c.append((f"noise_sigma_{p}", "sensor", p, cond_noise))
    for p in (70, 50, 30):
        c.append((f"jpeg_q_{p}", "sensor", p, cond_jpeg))
    for p in (1, 2, 4):
        c.append((f"blur_radius_{p}", "sensor", p, cond_blur))
    for p in (0.75, 0.50, 0.25):
        c.append((f"downscale_{p}", "sensor", p, cond_downscale))
    for p in (-10, -5, 5, 10):
        c.append((f"rotate_{p}", "geometric", p, cond_rotate))
    for p in (1.10, 1.20):
        c.append((f"zoom_{p}", "geometric", p, cond_zoom))
    for p in (0.03, 0.06):
        c.append((f"shift_{p}", "geometric", p, cond_shift))
    for p in ("gray", "darkgray", "steel"):
        c.append((f"background_{p}", "background", p, cond_background))
    return c


def sliced_w1(X, Y, n_proj=200, seed=0):
    rng = np.random.RandomState(seed)
    d = X.shape[1]
    vals = []
    for _ in range(n_proj):
        v = rng.randn(d)
        v /= np.linalg.norm(v) + 1e-12
        vals.append(stats.wasserstein_distance(X @ v, Y @ v))
    return float(np.mean(vals))


def rbf_mmd2(X, Y):
    Z = np.vstack([X, Y])
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2)
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    sigma2 = med
    K = np.exp(-d2 / (2 * sigma2))
    n, m = len(X), len(Y)
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return float(Kxx.mean() + Kyy.mean() - 2 * Kxy.mean())


d = load_dataset()
test_ids = d["test_ids"]
names, ids = [], []
for s in test_ids:
    names += d["names"][s]
    ids += [s] * 6
ids = np.asarray(ids)
paths = [os.path.join(PROJ, "data", "raw", n) for n in names]
print("building test cache ...")
roi, _full, masks = build_caches(paths)
models_, _w = load_models()

# baseline features
t0 = to_tensor(roi)
F0 = extract_resnet_features(models_, t0)
# sample-mean baseline
us = sorted(set(ids.tolist()))
F0s = np.stack([F0[ids == s].mean(0) for s in us])

rows = []
for cname, family, param, fn in build_conditions():
    if cname == "baseline":
        F = F0
    else:
        imgs = []
        for im, mk in zip(roi, masks):
            a, _mm = fn(_np(im), mk, param)
            imgs.append(_pil(a))
        F = extract_resnet_features(models_, to_tensor(imgs))
    Fs = np.stack([F[ids == s].mean(0) for s in us])
    rows.append({"condition": cname, "family": family,
                 "w1_img": sliced_w1(F0, F),
                 "mmd_img": rbf_mmd2(F0, F),
                 "w1_sample": sliced_w1(F0s, Fs),
                 "mmd_sample": rbf_mmd2(F0s, Fs)})
    print(f"{cname:22s} W1={rows[-1]['w1_img']:.4f} MMD={rows[-1]['mmd_img']:.5f}")

dist = pd.DataFrame(rows)
err = pd.read_csv(X4_CSV, encoding="utf-8-sig")
df = dist.merge(err[["condition", "family", "sample_mae", "delta_sample_mae", "nammd_mean"]],
                on=["condition", "family"], how="left")
df.to_csv(os.path.join(RES, "e2_real.csv"), index=False, encoding="utf-8-sig")

print("\ncorrelations with signed delta MAE:")
for fam, g in df[df.condition != "baseline"].groupby("family"):
    print(f"  {fam:12s} n={len(g):2d} "
          f"W1 r={stats.pearsonr(g.w1_img, g.delta_sample_mae)[0]:+.3f} "
          f"rho={stats.spearmanr(g.w1_img, g.delta_sample_mae)[0]:+.3f} | "
          f"MMD r={stats.pearsonr(g.mmd_img, g.delta_sample_mae)[0]:+.3f} | "
          f"NAMMD r={stats.pearsonr(g.nammd_mean, g.delta_sample_mae)[0]:+.3f}")

g = df[df.condition != "baseline"]
print(f"\noverall W1: r={stats.pearsonr(g.w1_img, g.delta_sample_mae)[0]:+.3f}, "
      f"rho={stats.spearmanr(g.w1_img, g.delta_sample_mae)[0]:+.3f}")
print(f"overall MMD: r={stats.pearsonr(g.mmd_img, g.delta_sample_mae)[0]:+.3f}, "
      f"rho={stats.spearmanr(g.mmd_img, g.delta_sample_mae)[0]:+.3f}")
print(f"overall NAMMD: r={stats.pearsonr(g.nammd_mean, g.delta_sample_mae)[0]:+.3f}, "
      f"rho={stats.spearmanr(g.nammd_mean, g.delta_sample_mae)[0]:+.3f}")

plt.figure(figsize=(6.2, 4.6))
for fam, gg in g.groupby("family"):
    plt.scatter(gg.w1_img, gg.delta_sample_mae, label=fam, s=32)
plt.axhline(0, color="k", lw=0.6)
plt.xlabel("sliced W1 (baseline vs perturbed, 512-d)")
plt.ylabel("delta sample MAE")
plt.title("E2 real: 36 perturbations")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(RES, "e2_real_distance.png"), dpi=170)
plt.close()
print("saved", os.path.join(RES, "e2_real.csv"))
