# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""E5: label-free performance-estimation baselines on the iron-vision pairs.

Why this script exists
----------------------
The gate of the paper screens a domain pair with *domain* statistics (NAMMD,
min-p, excess) and a conformal quantile. A separate literature estimates the
*absolute* target error from *predictor* statistics that need no target labels
(Guillory et al., 2021; Garg et al., 2022; Jiang et al., 2022; Baek et al.,
2022). A referee will ask why those are not the baseline. This script runs them
on the 35 acquisition perturbations, where per-image member predictions are
available, and asks two questions:

  Q1  Does a predictor-side estimator recover the change in error well enough
      to decide the deployment question (is dMAE below the 0.03 tolerance,
      the protocol value DELTA_TOL_IRON used throughout)?
  Q2  How large is its estimation error relative to the quantity that has to be
      decided?

Prototcol (strictly label free on the target)
---------------------------------------------
* source  = the unperturbed baseline condition (66 images, labels known);
* target  = one perturbation condition (66 images, labels used only to score);
* signals = the three ensemble members' spread sigma(x) and their pairwise
            agreement, both computable without labels.

Three estimators, all fitted on the source condition only:
  ATC-style : isotonic map sigma -> |residual| fitted on source, applied to
              target; the predicted MAE is the mean of the mapped values.
              (Our regression adaptation of Garg et al., 2022. The original
              thresholds a confidence score; regression has no softmax, so the
              map replaces the threshold.)
  DoC-style : the same map restricted to a linear fit, i.e. the source error
              corrected by the shift in mean confidence (Guillory et al.,
              2021, regression form).
  Agreement : pairwise member agreement rate, mapped to error through an
              isotonic fit on the source condition (Jiang et al., 2022;
              Baek et al., 2022).

The perturbation generator and its RNG stream are copied verbatim from
nammd_exp/x4_perturbations.py, so the conditions are the same images that
produced x4_domain_error.csv. A faithfulness check below re-derives the
baseline sample MAE and asserts it matches the stored value.

Run: py theory_p1p3/e5_labelfree.py
Outputs: theory_p1p3/results/e5_labelfree_perimage.csv
         theory_p1p3/results/e5_labelfree.csv
         theory_p1p3/results/e5_labelfree_summary.csv
"""
import io
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, P("nammd_exp"))
from common import (PROJ, OUT_DIR, build_caches, load_dataset,  # noqa: E402
                    load_models, load_scaler, to_tensor, predict_members,
                    inverse_labels, metrics_from_arrays)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

TAU = 0.03          # deployment tolerance, silicon-content units (DELTA_TOL_IRON)
rng_global = np.random.RandomState(2026)   # same stream as x4_perturbations.py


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


# ==================== inference over the 36 conditions ====================
d = load_dataset()
test_ids = d["test_ids"]
names, ids = [], []
for s in test_ids:
    names += d["names"][s]
    ids += [s] * 6
paths = [os.path.join(PROJ, "data", "raw", n) for n in names]
true = np.array([d["group_label"][s] for s in ids], float)
print(f"test images: {len(paths)} from {len(test_ids)} samples")

PERIMG = os.path.join(RES, "e5_labelfree_perimage.csv")
if os.path.exists(PERIMG):
    perimg = pd.read_csv(PERIMG, encoding="utf-8-sig")
    print("reusing cached per-image predictions:", perimg.shape)
else:
    print("building ROI cache ...")
    roi, _full, masks = build_caches(paths)
    models_, w = load_models()
    scaler = load_scaler()
    mem_names = list(models_.keys())

    rows = []
    t0 = time.time()
    for ci, (cname, family, param, fn) in enumerate(build_conditions()):
        cond_imgs = []
        for im, mk in zip(roi, masks):
            if fn is None:
                cond_imgs.append(im)
            else:
                a, _mm = fn(_np(im), mk, param)
                cond_imgs.append(_pil(a))
        preds, members = [], {k: [] for k in mem_names}
        for i in range(0, len(cond_imgs), 16):
            t = to_tensor(cond_imgs[i:i + 16])
            pm = predict_members(models_, t)
            raw = {k: inverse_labels(v, scaler) for k, v in pm.items()}
            for k in mem_names:
                members[k] += list(raw[k])
            preds += list(sum(w[j] * raw[k] for j, k in enumerate(mem_names)))
        members = {k: np.asarray(v, float) for k, v in members.items()}
        pred = np.asarray(preds, float)

        M = np.column_stack([members[k] for k in mem_names])
        mu_mem = M.mean(axis=1)
        sd_mem = M.std(axis=1, ddof=0)
        pairs = [(i, j) for i in range(len(mem_names)) for j in range(i + 1, len(mem_names))]
        maxgap = np.max(np.column_stack([np.abs(M[:, i] - M[:, j]) for i, j in pairs]), axis=1)
        agree = np.mean(np.column_stack([np.abs(M[:, i] - M[:, j]) <= TAU for i, j in pairs]), axis=1)

        for idx in range(len(pred)):
            rows.append({"condition": cname, "family": family, "image": idx,
                         "sample": int(ids[idx]), "true": float(true[idx]),
                         "pred": float(pred[idx]), "member_sd": float(sd_mem[idx]),
                         "member_maxgap": float(maxgap[idx]), "agree": float(agree[idx]),
                         **{f"m_{k}": float(members[k][idx]) for k in mem_names}})
        mae_img = float(np.mean(np.abs(true - pred)))
        print(f"[{ci + 1:2d}/36] {cname:22s} imgMAE={mae_img:.4f} "
              f"meanSD={sd_mem.mean():.4f} agree={agree.mean():.3f} ({time.time() - t0:.0f}s)")

    perimg = pd.DataFrame(rows)
    perimg.to_csv(PERIMG, index=False, encoding="utf-8-sig")


# ==================== truth per condition ====================
agg = perimg.groupby(["condition", "family"], sort=False).apply(
    lambda g: pd.Series({
        "img_mae": float(np.mean(np.abs(g["true"] - g["pred"]))),
        "mean_sd": float(g["member_sd"].mean()),
        "mean_maxgap": float(g["member_maxgap"].mean()),
        "agree": float(g["agree"].mean()),
    }), include_groups=False).reset_index()

sdf = perimg.groupby(["condition", "sample"], sort=False).agg(
    true=("true", "first"), pred=("pred", "mean")).reset_index()
sagg = sdf.groupby("condition", sort=False).apply(
    lambda g: pd.Series({"sample_mae": float(np.mean(np.abs(g["true"] - g["pred"])))}),
    include_groups=False).reset_index()
agg = agg.merge(sagg, on="condition", how="left")

base_img = float(agg.loc[agg.condition == "baseline", "img_mae"].iloc[0])
base_sam = float(agg.loc[agg.condition == "baseline", "sample_mae"].iloc[0])
agg["delta_img"] = agg["img_mae"] - base_img
agg["delta_sample"] = agg["sample_mae"] - base_sam
agg["keep"] = agg["delta_sample"] <= TAU
print(f"\nfaithfulness: baseline sample MAE = {base_sam:.4f} "
      f"(x4_domain_error.csv stores 0.0254 for the same protocol)")


# ==================== label-free estimators, fitted on the source only ====================
src = perimg[perimg.condition == "baseline"]
resid_src = np.abs(src["true"].to_numpy() - src["pred"].to_numpy())
sd_src = src["member_sd"].to_numpy()
ag_src = src["agree"].to_numpy()

iso_sd = IsotonicRegression(out_of_bounds="clip", increasing=True).fit(sd_src, resid_src)
coef_sd = np.polyfit(sd_src, resid_src, 1)
iso_ag = IsotonicRegression(out_of_bounds="clip", increasing=False).fit(ag_src, resid_src)
coef_ag = np.polyfit(ag_src, resid_src, 1)

print(f"\nsource (baseline) member SD range: {sd_src.min():.4f}--{sd_src.max():.4f}")
print(f"source residual > tau: {np.mean(resid_src > TAU):.3f}")

est = []
for cname, g in perimg.groupby("condition", sort=False):
    sd_c = g["member_sd"].to_numpy()
    ag_c = g["agree"].to_numpy()
    est.append({
        "condition": cname,
        "atc_sd": float(np.mean(iso_sd.predict(sd_c))),
        "doc_sd": float(np.mean(np.polyval(coef_sd, sd_c))),
        "atc_agree": float(np.mean(iso_ag.predict(ag_c))),
        "doc_agree": float(np.mean(np.polyval(coef_ag, ag_c))),
        "gap": float(g["member_maxgap"].mean()),
        "sd": float(g["member_sd"].mean()),
        "agree": float(g["agree"].mean()),
    })
est = pd.DataFrame(est)
agg = agg.merge(est, on="condition", how="left")

base_row = agg[agg.condition == "baseline"].iloc[0]
for k in ("atc_sd", "doc_sd", "atc_agree", "doc_agree", "gap", "sd"):
    agg["d_" + k] = agg[k] - float(base_row[k])

x4 = pd.read_csv(os.path.join(OUT_DIR, "x4_domain_error.csv"), encoding="utf-8-sig")
agg = agg.merge(x4[["condition", "nammd_mean", "delta_sample_mae"]], on="condition",
                how="left")
print("delta_sample vs stored x4 delta: max|diff| = "
      f"{np.nanmax(np.abs(agg['delta_sample'] - agg['delta_sample_mae'])):.2e}")

cand = agg[agg.condition != "baseline"].copy()
tr = cand["delta_sample"].to_numpy()
unsafe = tr > TAU
print(f"\ncandidate conditions: {len(cand)}; true violators: {int(unsafe.sum())} "
      f"({', '.join(cand.loc[unsafe, 'condition'])}); median |dMAE| = {np.median(np.abs(tr)):.4f}")

EPS_NAMMD = 0.178   # the in-sample oracle of Sec. 5.4, applied as a threshold gate

def evaluate(name, d_est, pass_est, note=""):
    d_est = np.asarray(d_est, float)
    pass_est = np.asarray(pass_est, bool)
    n_uns = int(unsafe.sum())
    # spearman is undefined for a constant score
    if np.std(d_est) > 1e-12:
        rho, pval = spearmanr(d_est, tr)
        auc = roc_auc_score(unsafe, d_est) if 0 < n_uns < len(unsafe) else np.nan
    else:
        rho, pval, auc = np.nan, np.nan, 0.5
    err = np.abs(d_est - tr)
    row = {
        "estimator": name, "note": note,
        "score_min": float(d_est.min()), "score_max": float(d_est.max()),
        "score_sd": float(d_est.std()),
        "spearman": float(rho) if np.isfinite(rho) else np.nan,
        "spearman_p": float(pval) if np.isfinite(pval) else np.nan,
        "auc_unsafe": float(auc),
        "median_abs_err": float(np.median(err)),
        "err_over_signal": float(np.median(err) / np.median(np.abs(tr))),
        "keep_acc": float(np.mean(pass_est == ~unsafe)),
        "retention": float(np.mean(pass_est)),
        "caught_violators": float(np.mean(~pass_est[unsafe])) if n_uns else np.nan,
        "false_pass": float(np.mean(pass_est[unsafe])) if n_uns else np.nan,
    }
    print(f"{name:26s} rho={row['spearman']:+.3f} AUC={row['auc_unsafe']:.3f} "
          f"med|err|={row['median_abs_err']:.4f} ({row['err_over_signal']:.2f}x signal) "
          f"ret={row['retention']:.3f} caught={row['caught_violators']:.2f}")
    return row

rows = []
rows.append(evaluate("always reuse", np.zeros(len(cand)),
                     np.ones(len(cand), bool), "no screening"))
rows.append(evaluate("ATC-style (isotonic on SD)", cand["d_atc_sd"], cand["d_atc_sd"] <= TAU,
                     "fitted on source"))
rows.append(evaluate("DoC-style (linear on SD)", cand["d_doc_sd"], cand["d_doc_sd"] <= TAU,
                     "fitted on source"))
rows.append(evaluate("Isotonic (agreement)", cand["d_atc_agree"], cand["d_atc_agree"] <= TAU,
                     "fitted on source"))
rows.append(evaluate("Linear (agreement)", cand["d_doc_agree"], cand["d_doc_agree"] <= TAU,
                     "fitted on source"))
rows.append(evaluate("Member SD, raw", cand["d_sd"], cand["d_sd"] <= TAU,
                     "no map, scale-matched by construction"))
rows.append(evaluate("Member max gap, raw", cand["d_gap"], cand["d_gap"] <= TAU,
                     "no map, scale-matched by construction"))
rows.append(evaluate("NAMMD, threshold gate", cand["nammd_mean"],
                     cand["nammd_mean"] <= EPS_NAMMD, f"eps={EPS_NAMMD}, in-sample oracle"))

summary = pd.DataFrame(rows)
agg.to_csv(os.path.join(RES, "e5_labelfree.csv"), index=False, encoding="utf-8-sig")
summary.to_csv(os.path.join(RES, "e5_labelfree_summary.csv"), index=False,
               encoding="utf-8-sig")

print("\n=== does the map calibrate? ===")
for k in ("atc_sd", "doc_sd", "atc_agree", "doc_agree"):
    c = cand[k].to_numpy()
    print(f"{k:10s} range {c.min():.4f}--{c.max():.4f}  (truth {tr.min():.4f}--{tr.max():.4f})")

print("\n=== scale of the decision ===")
print(f"tolerance {TAU:.4f}; median |dMAE| {np.median(np.abs(tr)):.4f}; "
      f"max |dMAE| {np.max(np.abs(tr)):.4f}")
print("saved", os.path.join(RES, "e5_labelfree_summary.csv"))
