# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""C2ST extended to all 35 acquisition-condition perturbations (iron-vision).

Why: the published pilot (e3_c2st_pilot.py) could use only four conditions,
because x1_feature_bank.npz stores only those four. This script rebuilds the
feature bank for every condition defined in nammd_exp/x4_perturbations.py on
the same 59 training samples (354 ROI images), reuses the stored bank for the
five deterministic conditions it already contains, and re-derives one of them
to prove the pipeline is faithful.

C2ST is scored twice per condition:
  auc_image   : 5-fold stratified CV over images (same protocol as the pilot)
  auc_grouped : 5-fold GroupKFold over the six-image physical sample, which is
                the split the pilot explicitly could not do.

Outputs:
  theory_p1p3/results/x1_feature_bank_full.npz
  theory_p1p3/results/e3_c2st_full.csv
"""
import io
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GroupKFold, StratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, P("nammd_exp"))
from common import (PROJ, build_caches, extract_resnet_features,  # noqa: E402
                   load_dataset, load_models, to_tensor)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
BANK_IN = os.path.join(PROJ, "output_nammd_exp", "x1_feature_bank.npz")
BANK_OUT = os.path.join(RES, "x1_feature_bank_full.npz")
OUT_CSV = os.path.join(RES, "e3_c2st_full.csv")

rng_global = np.random.RandomState(2026)


# ==================== perturbation functions (verbatim from X4) ====================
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
    noise = rng_global.normal(0, p, a.shape)
    return np.clip(a + noise, 0, 255), m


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
    else:  # steel-like texture
        yy, xx = np.mgrid[0:224, 0:224]
        base = 115 + 18 * np.sin(xx / 18.0) + 12 * np.cos(yy / 23.0)
        bg = np.repeat(base[..., None], 3, axis=2)
        bg += rng_global.normal(0, 6, bg.shape)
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


def key(name):
    """npz key safe for keyword expansion."""
    return name.replace(".", "p").replace("-", "m")


CONDS = build_conditions()
print(f"{len(CONDS)} conditions ({len(CONDS) - 1} perturbations + baseline)")

# ==================== images: the same 59 train samples as the stored bank ====================
d = load_dataset()
train_ids = d["train_ids"]
train_names, train_sample = [], []
for s in train_ids:
    train_names += d["names"][s]
    train_sample += [s] * 6
train_sample = np.array(train_sample)
train_paths = [os.path.join(PROJ, "data", "raw", n) for n in train_names]
print(f"train images: {len(train_paths)} from {len(train_ids)} samples")

if os.path.exists(BANK_OUT):
    z = np.load(BANK_OUT, allow_pickle=True)
    bank = {c: z[key(c)] for c, _f, _p, _fn in CONDS}
    print("loaded full bank", {k: v.shape for k, v in list(bank.items())[:2]})
else:
    print("building ROI cache ...")
    roi, _full, masks = build_caches(train_paths)
    models_, _w = load_models()

    bank = {}
    # reuse the stored bank where the condition is deterministic and identical
    zs = np.load(BANK_IN, allow_pickle=True)
    reuse = {"baseline": "baseline", "background_gray": "background_gray",
             "color_temp_0.92": "color_temp_0.92",
             "noise_sigma_10": "noise_sigma_10",
             "brightness_1.3": "brightness_1.3"}

    t0 = time.time()
    for ci, (name, family, param, fn) in enumerate(CONDS):
        if name in reuse and reuse[name] in zs.files:
            bank[name] = zs[reuse[name]]
            print(f"  [{ci:2d}/{len(CONDS)}] {name:20s} reused {bank[name].shape}")
            continue
        if fn is None:
            bank[name] = zs["baseline"]
            continue
        # a fresh RandomState per condition keeps the noise/steel draws fixed
        np.random.seed(1000 + ci)
        globals()["rng_global"] = np.random.RandomState(1000 + ci)
        outs = [fn(_np(im), mk, param) for im, mk in zip(roi, masks)]
        imgs = [_pil(a) for a, _m in outs]
        feats = []
        for i in range(0, len(imgs), 24):
            feats.append(extract_resnet_features(models_, to_tensor(imgs[i:i + 24])))
        bank[name] = np.vstack(feats)
        print(f"  [{ci:2d}/{len(CONDS)}] {name:20s} {bank[name].shape} "
              f"({time.time() - t0:.0f}s)")

    # faithfulness check: recompute a deterministic condition and compare
    chk = "brightness_1.3"
    globals()["rng_global"] = np.random.RandomState(2026)
    outs = [cond_brightness(_np(im), mk, 1.3) for im, mk in zip(roi, masks)]
    imgs = [_pil(a) for a, _m in outs]
    fresh = np.vstack([extract_resnet_features(models_, to_tensor(imgs[i:i + 24]))
                       for i in range(0, len(imgs), 24)])
    dmax = float(np.abs(fresh - zs[chk]).max())
    print(f"  faithfulness check {chk}: max|fresh-stored| = {dmax:.3e}")
    if dmax > 1e-4:
        raise SystemExit("pipeline mismatch, aborting")

    np.savez(BANK_OUT, **{key(k): v for k, v in bank.items()}, sample=train_sample)
    print("saved", BANK_OUT)


# ==================== C2ST ====================
rows = []
base = bank["baseline"]
for name, family, param, fn in CONDS:
    if name == "baseline":
        continue
    X = np.vstack([base, bank[name]])
    y = np.r_[np.zeros(len(base)), np.ones(len(bank[name]))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    p_img = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    auc_img = roc_auc_score(y, p_img)

    clf2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    gcv = GroupKFold(n_splits=5)
    groups = np.r_[train_sample, train_sample]
    p_grp = cross_val_predict(clf2, X, y, cv=gcv, groups=groups,
                              method="predict_proba")[:, 1]
    auc_grp = roc_auc_score(y, p_grp)

    rows.append({"condition": name, "family": family, "param": str(param),
                 "auc_image": auc_img, "auc_grouped": auc_grp,
                 "n_per_side": len(base)})
    print(f"{name:20s} {family:12s} AUC_image={auc_img:.4f} AUC_grouped={auc_grp:.4f}")

pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print("saved", OUT_CSV)
