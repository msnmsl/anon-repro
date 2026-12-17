# -*- coding: utf-8 -*-
"""X4: rank acquisition-condition perturbations by error impact and NAMMD."""
import io
import os
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (PROJ, OUT_DIR, load_dataset, build_caches, load_models, load_scaler,
                    to_tensor, predict_members, inverse_labels, extract_resnet_features,
                    metrics_from_arrays)
from nammd_core import mmd_nammd_equal, median_sigma, dct_reject

os.makedirs(OUT_DIR, exist_ok=True)
rng_global = np.random.RandomState(2026)


# ==================== perturbation functions (224x224 RGB) ====================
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


# ==================== run ====================
d = load_dataset()
test_ids = d["test_ids"]
names, ids = [], []
for s in test_ids:
    names += d["names"][s]
    ids += [s] * 6
paths = [os.path.join(PROJ, "data", "raw", n) for n in names]
print("building test ROI cache ...")
roi, full, masks = build_caches(paths)
models_, w = load_models()
scaler = load_scaler()

# calibration features from the cached all-image features (train only)
z = np.load(os.path.join(OUT_DIR, "features_all.npz"))
all_feats, all_samples = z["features"], z["sample"]
train_set = set(d["train_ids"])
train_mask = np.array([s in train_set for s in all_samples])
F_train = all_feats[train_mask]
sc_f = StandardScaler().fit(F_train)
pca = PCA(n_components=64, whiten=True, random_state=42).fit(sc_f.transform(F_train))
print("PCA explained variance (sum):", pca.explained_variance_ratio_.sum().round(4))

trans = lambda F: pca.transform(sc_f.transform(F))
cal_sample_ids = sorted(train_set)
cal_feat = {}
for s in cal_sample_ids:
    cal_feat[s] = trans(all_feats[all_samples == s]).mean(axis=0)
cal_X = np.stack([cal_feat[s] for s in cal_sample_ids])
# fixed kernel bandwidth from calibration sample features (reference-sample selection)
SIGMA = median_sigma(cal_X, cal_X)
print("fixed sigma:", round(SIGMA, 4))

# fixed calibration subsets (11 samples, same as test batch size)
rng_sub = np.random.RandomState(77)
cal_subsets = [rng_sub.choice(len(cal_sample_ids), 11, replace=False) for _ in range(50)]

conditions = build_conditions()
print(f"conditions: {len(conditions)}")

rows, sample_rows = [], []
baseline_sample_mae = None
for ci, (cname, family, param, fn) in enumerate(conditions):
    cond_imgs, cond_masks = [], []
    for im, mk in zip(roi, masks):
        if cname == "baseline":
            cond_imgs.append(im)
            cond_masks.append(mk)
        else:
            a, mm = fn(_np(im), mk, param)
            cond_imgs.append(_pil(a))
            cond_masks.append(mm)
    preds, feats = [], []
    for i in range(0, len(cond_imgs), 16):
        t = to_tensor(cond_imgs[i:i + 16])
        pm = predict_members(models_, t)
        raw = {k: inverse_labels(v, scaler) for k, v in pm.items()}
        preds += list(sum(w[j] * raw[k] for j, k in enumerate(models_)))
        feats.append(extract_resnet_features(models_, t))
    feats = np.vstack(feats)
    df = pd.DataFrame({"sample": ids, "true": [d["group_label"][s] for s in ids], "pred": preds})
    sdf = df.groupby("sample").agg(true=("true", "first"), pred=("pred", "mean")).reset_index()
    m_img = metrics_from_arrays(df["true"], df["pred"])
    m_sam = metrics_from_arrays(sdf["true"], sdf["pred"])
    if cname == "baseline":
        baseline_sample_mae = m_sam["mae"]

    # NAMMD: sample-mean PCA features vs fixed calibration subsets
    feat_by_sample = {}
    F = trans(feats)
    for j, s in enumerate(ids):
        feat_by_sample.setdefault(s, []).append(F[j])
    test_X = np.stack([np.mean(feat_by_sample[s], axis=0) for s in test_ids])

    nammds, mmds, rejects = [], [], []
    for sub in cal_subsets:
        X = cal_X[sub]
        Y = test_X
        st = mmd_nammd_equal(X, Y, SIGMA)
        nammds.append(st["nammd"])
        mmds.append(st["mmd"])
        rejects.append(dct_reject(st["nammd"], st["se_nammd"], 0.0, 0.05)[0])
    nammd = float(np.mean(nammds))
    rows.append({"condition": cname, "family": family, "param": str(param),
                 "img_mae": m_img["mae"], "sample_mae": m_sam["mae"],
                 "delta_sample_mae": m_sam["mae"] - baseline_sample_mae,
                 "sample_rmse": m_sam["rmse"], "sample_max_ae": m_sam["max_ae"],
                 "sample_bias": m_sam["bias"], "sample_p03": m_sam["p03"],
                 "sample_p06": m_sam["p06"],
                 "nammd_mean": nammd, "nammd_sd": float(np.std(nammds)),
                 "mmd_mean": float(np.mean(mmds)),
                 "reject_rate_eps0": float(np.mean(rejects))})
    for _, r in sdf.iterrows():
        sample_rows.append({"condition": cname, "sample": int(r["sample"]),
                            "true": r["true"], "pred": r["pred"]})
    print(f"[{ci+1:2d}/{len(conditions)}] {cname:22s} sampleMAE={m_sam['mae']:.4f} "
          f"dMAE={m_sam['mae']-baseline_sample_mae:+.4f} NAMMD={nammd:.4f}")

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT_DIR, "x4_domain_error.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(sample_rows).to_csv(os.path.join(OUT_DIR, "x4_sample_predictions.csv"),
                                 index=False, encoding="utf-8-sig")

# ==================== figures ====================
rank = out[out["condition"] != "baseline"].copy()
rank["abs_delta"] = rank["delta_sample_mae"].abs()
rank = rank.sort_values("delta_sample_mae", ascending=False)
plt.figure(figsize=(9, max(5, 0.28 * len(rank))))
plt.barh(rank["condition"][::-1], rank["delta_sample_mae"][::-1])
plt.axvline(0, color="k", lw=0.8)
plt.xlabel("Delta sample MAE vs baseline")
plt.title("X4 acquisition-condition impact (deployed v3 ensemble)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "x4_factor_ranking.png"), dpi=160)
plt.close()

plt.figure(figsize=(6, 5))
for fam, g in out.groupby("family"):
    plt.scatter(g["nammd_mean"], g["sample_mae"], label=fam, s=32)
plt.xlabel("NAMMD (sample-mean deep features)")
plt.ylabel("sample-level MAE")
plt.legend(fontsize=8)
plt.title("X4 NAMMD vs measured error")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "x4_nammd_vs_mae.png"), dpi=160)
plt.close()

print("\nTop 10 by delta sample MAE:")
print(rank.head(10)[["condition", "family", "delta_sample_mae", "nammd_mean"]].to_string(index=False))
print("\nCorrelation NAMMD vs sample MAE (excluding baseline):")
print("  Pearson r =", round(float(np.corrcoef(rank["nammd_mean"], rank["sample_mae"])[0, 1]), 3))
print("  Spearman r =", round(float(pd.Series(rank["nammd_mean"]).corr(
    pd.Series(rank["sample_mae"].values), method="spearman")), 3))
print("saved:", os.path.join(OUT_DIR, "x4_domain_error.csv"))
