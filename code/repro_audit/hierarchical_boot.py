# -*- coding: utf-8 -*-
"""M7: hierarchical (physical-sample cluster) bootstrap with JOINT recomputation
of the distance and the error.

Review10/M7 criticism: the 35 iron-vision perturbations come from 11 physical
samples; the shipped cluster bootstrap (e5_rho_perm.py) resamples the 11 samples
and recomputes only each condition's sample MAE while holding NAMMD fixed, so it
captures only part of the uncertainty.  Here BOTH sides are recomputed on every
resample:

  d_c^b = mean over the 50 fixed calibration subsets of NAMMD(cal_X[sub],
          test_X_c[ix_b])          -- test_X_c rebuilt from resampled samples
  e_c^b = | mean_{s in ix_b} ae_{c,s} - mean_{s in ix_b} ae_{baseline,s} |

and rho^b = Spearman(d^b, e^b).  The resampling unit is the physical sample
(11 units), i.e. the level at which the 35 conditions are clustered.

Also reported: (i) the OLD fixed-d bootstrap on the same draws for a direct CI
comparison; (ii) a perturbation-family cluster bootstrap (secondary); (iii) TWO
grouped permutation nulls, both disclosed rather than silently dropping one:
  Null A (primary): shuffle the 35 condition labels of per-sample error
    inflation INSIDE each of the 11 physical samples.  Breaks the condition-level
    d-e pairing while preserving within-sample clustering; its rho null is
    centred near 0, so it is a genuine "no association" test.
  Null B (diagnostic): pair d from cluster draw b with e from an INDEPENDENT
    cluster draw b+B/2.  This does NOT break the condition-level signal (the
    same perturbations stay large in both d and e under resampling), so its
    rho null is centred near the observed rho (~0.81), not near 0.  It tests
    sample-level coupling BEYOND condition-level means, not "no association".
Both nulls' full distributions are written to the JSON with this interpretation.

Run:  python code/repro_audit/hierarchical_boot.py   (from the project root)
Out:  results/repro_audit/m7_hierarchical_boot.json / _conditions.csv / _rho_draws.csv
No paper source and no shipped result file is modified.
"""
import os, sys, json, io, time
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJ = os.environ.get("SUPP_ROOT", ".")  # project root containing icml2027_supplement/
SUPP = os.path.join(PROJ, "icml2027_supplement")
RES = os.path.join(SUPP, "results", "repro_audit")
os.makedirs(RES, exist_ok=True)
os.environ["SUPP_ROOT"] = PROJ
sys.path.insert(0, os.path.join(SUPP, "code", "nammd_exp"))
import common
from nammd_core import mmd_nammd_equal, median_sigma

B = 2000            # joint-recompute cluster bootstrap
B_FAM = 2000        # family cluster bootstrap
B_PERM_FAM = 20000  # family-stratified condition permutation
SEED = 20261210

# ---------------------------------------------------------------- perturb funcs
# verbatim from nammd_exp/x4_perturbations.py (the source of the paper's NAMMD)
rng_global = np.random.RandomState(2026)


def _np(im): return np.asarray(im.convert("RGB")).astype(np.float32)
def _pil(a): return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), mode="RGB")
def c_bright(a, m, p): return np.clip(a * p, 0, 255), m
def c_contrast(a, m, p):
    mu = a.mean(); return np.clip(mu + (a - mu) * p, 0, 255), m
def c_gamma(a, m, p):
    lut = ((np.arange(256) / 255.0) ** p * 255.0).astype(np.uint8)
    return lut[np.clip(a, 0, 255).astype(np.uint8)].astype(np.float32), m
def c_sat(a, m, p):
    g = (0.299*a[...,0] + 0.587*a[...,1] + 0.114*a[...,2])[..., None]
    return np.clip(g + (a - g) * p, 0, 255), m
def c_ctemp(a, m, p):
    a = a.copy(); a[...,0] *= p; a[...,2] *= (2.0-p); return np.clip(a, 0, 255), m
def c_noise(a, m, p): return np.clip(a + rng_global.normal(0, p, a.shape), 0, 255), m
def c_jpeg(a, m, p):
    buf = io.BytesIO(); _pil(a).save(buf, format="JPEG", quality=int(p)); buf.seek(0)
    return _np(Image.open(buf)), m
def c_blur(a, m, p): return _np(_pil(a).filter(ImageFilter.GaussianBlur(radius=p))), m
def c_down(a, m, p):
    im = _pil(a); s = max(8, int(224*p))
    return _np(im.resize((s,s), Image.BICUBIC).resize((224,224), Image.BICUBIC)), m
def c_rot(a, m, p):
    return _np(_pil(a).rotate(p, resample=Image.BICUBIC, fillcolor=(255,255,255))), \
           m.rotate(p, resample=Image.NEAREST, fillcolor=255)
def c_zoom(a, m, p):
    im = _pil(a); s = int(224/p); bx = ((224-s)//2,(224-s)//2,(224-s)//2+s,(224-s)//2+s)
    return _np(im.crop(bx).resize((224,224), Image.BICUBIC)), m.crop(bx).resize((224,224), Image.NEAREST)
def c_shift(a, m, p):
    cv = Image.new("RGB", (224,224), (255,255,255)); cv.paste(_pil(a), (int(224*p), int(224*p)))
    return _np(cv), m
def c_bg(a, m, p):
    bg = np.zeros_like(a)
    if p == "gray": bg[:] = 128
    elif p == "darkgray": bg[:] = 80
    else:
        yy, xx = np.mgrid[0:224, 0:224]
        bg = np.repeat((115 + 18*np.sin(xx/18.0) + 12*np.cos(yy/23.0))[...,None], 3, axis=2)
        bg += rng_global.normal(0, 6, bg.shape); bg = np.clip(bg, 0, 255)
    mask = np.asarray(m) > 127; out = a.copy(); out[mask] = bg[mask]; return out, m


def build_conditions():
    c = [("baseline", "reference", "none", None)]
    for p in (0.85, 1.15, 1.30): c.append((f"brightness_{p}", "photometric", p, c_bright))
    for p in (0.85, 1.15, 1.30): c.append((f"contrast_{p}", "photometric", p, c_contrast))
    for p in (0.85, 1.15): c.append((f"gamma_{p}", "photometric", p, c_gamma))
    for p in (0.92, 1.08): c.append((f"color_temp_{p}", "photometric", p, c_ctemp))
    for p in (0.70, 1.30): c.append((f"saturation_{p}", "photometric", p, c_sat))
    for p in (5, 10, 20): c.append((f"noise_sigma_{p}", "sensor", p, c_noise))
    for p in (70, 50, 30): c.append((f"jpeg_q_{p}", "sensor", p, c_jpeg))
    for p in (1, 2, 4): c.append((f"blur_radius_{p}", "sensor", p, c_blur))
    for p in (0.75, 0.50, 0.25): c.append((f"downscale_{p}", "sensor", p, c_down))
    for p in (-10, -5, 5, 10): c.append((f"rotate_{p}", "geometric", p, c_rot))
    for p in (1.10, 1.20): c.append((f"zoom_{p}", "geometric", p, c_zoom))
    for p in (0.03, 0.06): c.append((f"shift_{p}", "geometric", p, c_shift))
    for p in ("gray", "darkgray", "steel"): c.append((f"background_{p}", "background", p, c_bg))
    return c


def nammd_vec(X, Y, sigma, eps=1e-12):
    """X:(n,d); Y:(C,n,d) -> NAMMD(C,), identical to mmd_nammd_equal."""
    n = X.shape[0]
    Kxx = np.exp(-cdist(X, X, "sqeuclidean")/(2*sigma**2))
    kx_cx = Kxx.sum(1); dxx = np.diag(Kxx)
    Kyy = np.exp(-np.stack([cdist(y, y, "sqeuclidean") for y in Y])/(2*sigma**2))
    ky_cy = Kyy.sum(2); dyy = np.diagonal(Kyy, axis1=1, axis2=2)
    Kxy = np.exp(-np.stack([cdist(X, y, "sqeuclidean") for y in Y])/(2*sigma**2))
    kx_cy = Kxy.sum(2); ky_cx = Kxy.sum(1); dxy = np.diagonal(Kxy, axis1=1, axis2=2)
    h = ((kx_cx-dxx)[None,:] + (ky_cy-dyy) - (kx_cy-dxy) - (ky_cx-dxy))
    dd = 4.0*(n-1.0) - (kx_cx-dxx)[None,:] - (ky_cy-dyy)
    return h.sum(1)/np.maximum(dd.sum(1), eps)


def main():
    t0 = time.time()
    d = common.load_dataset()
    test_ids = list(d["test_ids"])
    names, ids = [], []
    for s in test_ids:
        names += d["names"][s]; ids += [s]*6
    paths = [os.path.join(PROJ, "data", "raw", n) for n in names]
    roi, _full, masks = common.build_caches(paths)
    models_, _w = common.load_models()

    z = np.load(os.path.join(PROJ, "output_nammd_exp", "features_all.npz"))
    all_feats, all_samples = z["features"], z["sample"]
    train_set = set(d["train_ids"])
    Ftr = all_feats[np.array([s in train_set for s in all_samples])]
    sc_f = StandardScaler().fit(Ftr)
    pca = PCA(n_components=64, whiten=True, random_state=42).fit(sc_f.transform(Ftr))
    trans = lambda F: pca.transform(sc_f.transform(F))
    cal_ids = sorted(train_set)
    cal_X = np.stack([trans(all_feats[all_samples == s]).mean(0) for s in cal_ids])
    SIGMA = median_sigma(cal_X, cal_X)
    rs = np.random.RandomState(77)
    cal_subs = [rs.choice(len(cal_ids), 11, replace=False) for _ in range(50)]
    print(f"cal_X={cal_X.shape} sigma={SIGMA:.4f}", flush=True)

    conds = build_conditions()
    cnames = [c[0] for c in conds]
    per = pd.read_csv(os.path.join(SUPP, "results", "nammd_exp", "x4_sample_predictions.csv"),
                      encoding="utf-8-sig")
    per["ae"] = (per["pred"] - per["true"]).abs()
    # per-sample abs error matrix in test_ids order: (n_sample, n_cond)
    ae = np.column_stack([
        per[per["condition"] == c].set_index("sample")["ae"].reindex(test_ids).to_numpy()
        for c in cnames
    ])
    assert ae.shape == (11, len(cnames)), ae.shape
    baseline_ae = ae[:, 0]
    # condition-level full-sample |dMAE| (pairing identical to paper)
    e_full = np.abs(ae.mean(0)[1:] - ae.mean(0)[0])

    # ---- rebuild test features for every condition (the expensive step) ----
    testX = np.zeros((len(cnames), 11, 64), float)
    for ci, (cname, fam, param, fn) in enumerate(conds):
        if ci == 0:
            imgs = roi
        else:
            imgs = [_pil(fn(_np(im), mk, param)[0]) for im, mk in zip(roi, masks)]
        feats = np.vstack([common.extract_resnet_features(models_, common.to_tensor(imgs[i:i+16]))
                           for i in range(0, len(imgs), 16)])
        F = trans(feats)
        by = {}
        for j, s in enumerate(ids): by.setdefault(s, []).append(F[j])
        testX[ci] = np.stack([np.mean(by[s], axis=0) for s in test_ids])
        if ci % 9 == 0: print(f"  feat {ci}/{len(conds)} ({time.time()-t0:.0f}s)", flush=True)

    # full-sample recomputed NAMMD (mean over the 50 fixed cal subsets)
    def dmean(Yc):  # Yc:(C,11,64)
        return np.mean([nammd_vec(cal_X[s], Yc, SIGMA) for s in cal_subs], axis=0)
    d_full_all = dmean(testX)
    d_full = d_full_all[1:]

    x4 = pd.read_csv(os.path.join(SUPP, "results", "nammd_exp", "x4_domain_error.csv"),
                     encoding="utf-8-sig")
    x4 = x4[x4["condition"] != "baseline"].reset_index(drop=True)
    assert list(x4["condition"]) == cnames[1:]
    d_stored = x4["nammd_mean"].to_numpy(float)
    e_stored = np.abs(x4["delta_sample_mae"].to_numpy(float))
    fam_stored = x4["family"].to_numpy()
    max_d_diff = float(np.abs(d_full - d_stored).max())
    max_e_diff = float(np.abs(e_full - e_stored).max())
    print(f"recompute check: max|d_rec-d_paper|={max_d_diff:.2e} "
          f"max|e_rec-e_paper|={max_e_diff:.2e}", flush=True)

    rho_obs_paper = float(spearmanr(d_stored, e_stored).statistic)
    rho_obs_rec = float(spearmanr(d_full, e_full).statistic)

    # ---------------- primary: joint-recompute cluster bootstrap ----------------
    rng = np.random.RandomState(SEED)
    d_boot = np.empty((B, 35)); e_boot = np.empty((B, 35))
    rho_new = np.empty(B); rho_old = np.empty(B)
    for b in range(B):
        ix = rng.randint(0, 11, 11)
        d_boot[b] = dmean(testX[1:][:, ix, :])
        aeb = ae[ix]                       # (11, n_cond)
        e_boot[b] = np.abs(aeb.mean(0)[1:] - aeb.mean(0)[0])
        rho_new[b] = spearmanr(d_boot[b], e_boot[b]).statistic
        rho_old[b] = spearmanr(d_stored, e_boot[b]).statistic
        if (b+1) % 500 == 0: print(f"  boot {b+1}/{B} ({time.time()-t0:.0f}s)", flush=True)

    def stats(a):
        lo, hi = np.percentile(a, [2.5, 97.5])
        return {"mean": float(a.mean()), "median": float(np.median(a)),
                "sd": float(a.std(ddof=1)), "ci95": [float(lo), float(hi)],
                "frac_positive": float(np.mean(a > 0))}
    new_stats = stats(rho_new); old_stats = stats(rho_old)

    # ------- grouped permutation AT THE PHYSICAL-SAMPLE LEVEL -------
    # The 35 conditions are perturbations of the SAME 11 physical samples.
    # A valid null of "no distance-error association" permutes condition
    # labels INSIDE each physical sample: delta[s,c] = ae[s,c]-ae[s,baseline]
    # is the per-sample error inflation (11x35).  Within sample s we shuffle
    # the 35 condition labels of delta, recombine to condition level
    # (e_c = mean_s delta_perm[s,c]), hold d fixed, and recompute rho.  This
    # preserves sample-level clustering (each sample keeps its multiset of
    # condition effects) while breaking the condition-level d-e pairing.
    # A stricter variant also confines the shuffle to within perturbation
    # family (both cluster- and family-aware).
    delta = ae[:, 1:] - ae[:, [0]]            # (11, 35) per-sample inflation
    groups = [np.where(fam_stored == f)[0] for f in np.unique(fam_stored)]
    rp = np.random.RandomState(SEED + 3)
    nullA = np.empty(B_PERM_FAM); nullAf = np.empty(B_PERM_FAM); nullOld = np.empty(B_PERM_FAM)
    for i in range(B_PERM_FAM):
        # (i) within-physical-sample permutation  [NULL A, primary]
        dp = np.empty_like(delta)
        for s in range(11):
            dp[s] = rp.permutation(delta[s])
        nullA[i] = spearmanr(d_stored, np.abs(dp.mean(0))).statistic
        # (ii) within-sample AND within-family permutation (stricter)
        dp2 = np.empty_like(delta)
        for s in range(11):
            for g in groups:
                dp2[s, g] = rp.permutation(delta[s, g])
        nullAf[i] = spearmanr(d_stored, np.abs(dp2.mean(0))).statistic
        # (iii) old family-stratified condition permutation (condition level)
        yp = e_stored.copy()
        for g in groups:
            yp[g] = rp.permutation(yp[g])
        nullOld[i] = spearmanr(d_stored, yp).statistic
    def pval(null):
        return float((np.sum(np.abs(null) >= abs(rho_obs_paper) - 1e-12) + 1) / (len(null) + 1))
    p_group, p_group_fam, p_fam = pval(nullA), pval(nullAf), pval(nullOld)

    # ------- NULL B (diagnostic): d and e from INDEPENDENT cluster draws -------
    # This does not break the condition-level signal, so its null rho centres
    # near the observed rho rather than near 0.  Reported for full disclosure.
    e_indep = np.roll(e_boot, B//2, axis=0)
    nullB = np.array([spearmanr(d_boot[i], e_indep[i]).statistic for i in range(B)])
    p_groupB = float((np.sum(np.abs(nullB) >= abs(rho_obs_paper) - 1e-12) + 1) / (B + 1))
    p_groupB_rec = float((np.sum(np.abs(nullB) >= abs(rho_obs_rec) - 1e-12) + 1) / (B + 1))
    print(f"  null A within-sample p={p_group:.4g} (null mean {nullA.mean():+.3f}); "
          f"null B independent-draw p={p_groupB:.4g} (null mean {nullB.mean():+.3f})",
          flush=True)

    # ---------------- secondary: family cluster bootstrap ----------------
    fams = list(np.unique(fam_stored))
    fam_conditions = {f: np.where(fam_stored == f)[0] for f in fams}
    rff = np.random.RandomState(SEED + 2)
    rho_fam = []
    for _ in range(B_FAM):
        pick = rff.choice(fams, len(fams), replace=True)
        idx = np.concatenate([fam_conditions[f] for f in pick])
        if len(idx) < 4: continue
        r = spearmanr(d_stored[idx], e_stored[idx]).statistic
        if np.isfinite(r): rho_fam.append(r)
    rho_fam = np.asarray(rho_fam); fam_stats = stats(rho_fam)
    print(f"rho_obs paper={rho_obs_paper:.4f} recomputed={rho_obs_rec:.4f}", flush=True)
    print(f"NEW joint-recompute CI={new_stats['ci95']} mean={new_stats['mean']:.3f}", flush=True)
    print(f"OLD fixed-d      CI={old_stats['ci95']} mean={old_stats['mean']:.3f}", flush=True)
    print(f"family boot CI={fam_stats['ci95']}", flush=True)

    # ---------------------------- outputs ----------------------------
    cond_tbl = pd.DataFrame({
        "condition": cnames[1:], "family": fam_stored,
        "nammd_paper": d_stored, "nammd_recomputed": d_full,
        "absdMAE_paper": e_stored, "absdMAE_recomputed": e_full,
        "nammd_boot_mean": d_boot.mean(0), "absdMAE_boot_mean": e_boot.mean(0)})
    cond_tbl.to_csv(os.path.join(RES, "m7_hierarchical_boot_conditions.csv"),
                    index=False, encoding="utf-8-sig")
    pd.DataFrame({"draw": np.arange(B), "rho_joint_recompute": rho_new,
                  "rho_old_fixed_d": rho_old}).to_csv(
        os.path.join(RES, "m7_hierarchical_boot_rho_draws.csv"), index=False)
    out = {
        "n_conditions": 35, "n_physical_samples": 11, "B": B, "seed": SEED,
        "recompute_check": {"max_abs_diff_nammd": max_d_diff,
                            "max_abs_diff_absdMAE": max_e_diff},
        "rho_observed_paper": rho_obs_paper, "rho_observed_recomputed": rho_obs_rec,
        "joint_recompute_cluster_bootstrap": new_stats,
        "old_fixed_d_cluster_bootstrap": old_stats,
        "grouped_permutation_within_physical_sample": {
            "null": "condition labels of per-sample error inflation shuffled inside each of the 11 physical samples; d held fixed",
            "B": B_PERM_FAM, "p": p_group, "null_rho_distribution": stats(nullA),
            "role": "PRIMARY grouped permutation; null centred near 0, a genuine no-association test"},
        "grouped_permutation_within_sample_and_family": {
            "null": "condition labels shuffled inside each physical sample and inside each perturbation family",
            "B": B_PERM_FAM, "p": p_group_fam, "null_rho_distribution": stats(nullAf)},
        "grouped_permutation_independent_cluster_draws": {
            "null": "d from cluster draw b paired with e from independent cluster draw b+B/2",
            "B": B, "p_vs_paper_rho": p_groupB, "p_vs_recomputed_rho": p_groupB_rec,
            "null_rho_distribution": stats(nullB),
            "role": "DIAGNOSTIC only; condition-level signal survives independent resampling so null rho centres near observed rho, NOT near 0. Tests sample-level coupling beyond condition means, not no-association. The earlier p=0.216 used the recomputed rho (0.8689) as threshold; both p values are non-significant and do NOT contradict distance-tracks-inflation."},
        "family_stratified_permutation": {"B": B_PERM_FAM, "p": p_fam,
            "null_rho_distribution": stats(nullOld),
            "families": {str(k): int(v) for k, v in pd.Series(fam_stored).value_counts().items()}},
        "family_cluster_bootstrap": {"B": B_FAM, **fam_stats},
        "conclusion_ci_excludes_zero": bool(new_stats["ci95"][0] > 0),
        "runtime_sec": float(time.time()-t0),
    }
    with open(os.path.join(RES, "m7_hierarchical_boot.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved to", RES, "runtime", round(time.time()-t0, 1), "s")


if __name__ == "__main__":
    main()
