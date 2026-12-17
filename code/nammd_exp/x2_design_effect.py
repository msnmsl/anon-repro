# -*- coding: utf-8 -*-
"""X2: design effect / effective sample size for the nested 81x2x3 structure."""
import os
import numpy as np
import pandas as pd
from common import (PROJ, OUT_DIR, load_dataset, build_caches, load_models, to_tensor,
                    extract_resnet_features)

os.makedirs(OUT_DIR, exist_ok=True)
CACHE = os.path.join(OUT_DIR, "features_all.npz")
d = load_dataset()

if os.path.exists(CACHE):
    z = np.load(CACHE)
    feats, sample_ids, image_names = z["features"], z["sample"], z["image_name"]
    print("loaded feature cache", feats.shape)
else:
    image_paths = d["image_paths"]
    print(f"building caches for {len(image_paths)} images ...")
    roi, full, masks = build_caches(image_paths)
    models_, w = load_models()
    feats = []
    for i in range(0, len(roi), 16):
        t = to_tensor(roi[i:i + 16])
        feats.append(extract_resnet_features(models_, t))
        if (i // 16) % 10 == 0:
            print(f"  features {i}/{len(roi)}")
    feats = np.vstack(feats)
    sample_ids = np.array([d["name2group"][os.path.basename(p)] for p in image_paths])
    image_names = np.array([os.path.basename(p) for p in image_paths])
    np.savez(CACHE, features=feats, sample=sample_ids, image_name=image_names)
    print("saved", CACHE, feats.shape)

# section/photo indices from the consecutive 6-image ordering
section = np.array([(i % 6) // 3 for i in range(len(feats))])
photo = np.array([(i % 6) % 3 for i in range(len(feats))])

# standardize each feature dimension globally (equal weight across dims)
F = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-8)


def nested_anova(F, sample_ids, section, photo):
    """Multivariate nested ANOVA; returns variance components (traces)."""
    grand = F.mean(axis=0)
    ss_sample = ss_section = ss_photo = 0.0
    for s in np.unique(sample_ids):
        idx_s = np.where(sample_ids == s)[0]
        mu_s = F[idx_s].mean(axis=0)
        ss_sample += len(idx_s) * np.sum((mu_s - grand) ** 2)
        for sec in np.unique(section[idx_s]):
            idx_sec = idx_s[section[idx_s] == sec]
            mu_sec = F[idx_sec].mean(axis=0)
            ss_section += len(idx_sec) * np.sum((mu_sec - mu_s) ** 2)
            for i in idx_sec:
                ss_photo += np.sum((F[i] - mu_sec) ** 2)
    df_sample = len(np.unique(sample_ids)) - 1
    df_section = len(np.unique(sample_ids)) * (len(np.unique(section)) - 1)
    df_photo = len(F) - len(np.unique(sample_ids)) * len(np.unique(section))
    ms_sample = ss_sample / df_sample
    ms_section = ss_section / df_section
    ms_photo = ss_photo / df_photo
    k_sec, k_pho = 2, 3
    var_photo = max(ms_photo, 0.0)
    var_section = max((ms_section - ms_photo) / k_pho, 0.0)
    var_sample = max((ms_sample - ms_section) / (k_sec * k_pho), 0.0)
    total = var_sample + var_section + var_photo
    icc = var_sample / total if total > 0 else 0.0
    return {"var_sample": var_sample, "var_section": var_section,
            "var_photo": var_photo, "icc": icc,
            "share_sample": var_sample / total if total > 0 else 0,
            "share_section": var_section / total if total > 0 else 0,
            "share_photo": var_photo / total if total > 0 else 0}


va = nested_anova(F, sample_ids, section, photo)
print("\nfeature-based nested ANOVA (standardized 512-d):")
print(va)

# per-dimension ICC distribution
per_dim = []
for j in range(F.shape[1]):
    r = nested_anova(F[:, [j]], sample_ids, section, photo)
    per_dim.append(r["icc"])
per_dim = np.array(per_dim)
print(f"per-dim ICC: mean={per_dim.mean():.3f}, median={np.median(per_dim):.3f}, "
      f"p10={np.percentile(per_dim,10):.3f}, p90={np.percentile(per_dim,90):.3f}")

rows = []
for k in (1, 2, 3, 6):
    icc = va["icc"]
    deff = 1.0 + (k - 1) * icc
    rows.append({"source": "feature_nested_anova", "subset": "all_industrial",
                 "icc": icc, "k_images_per_sample": k, "design_effect": deff,
                 "effective_samples_per_physical_sample": k / deff,
                 "variance_sample": va["var_sample"], "variance_section": va["var_section"],
                 "variance_photo": va["var_photo"],
                 "share_sample_pct": va["share_sample"] * 100,
                 "share_section_pct": va["share_section"] * 100,
                 "share_photo_pct": va["share_photo"] * 100})

# prediction-based components from Tier 1 metrology
mp = os.path.join(PROJ, "output_tier1", "metrology_variance.csv")
if os.path.exists(mp):
    mv = pd.read_csv(mp)
    for _, r in mv.iterrows():
        if pd.isna(r.get("占比_样间(%)")):
            continue
        sh_s = float(r["占比_样间(%)"]) / 100.0
        sh_c = float(r["占比_截面间(%)"]) / 100.0
        sh_p = float(r["占比_照片间(%)"]) / 100.0
        icc = sh_s / (sh_s + sh_c + sh_p)
        for k in (1, 2, 3, 6):
            deff = 1.0 + (k - 1) * icc
            rows.append({"source": "prediction_variance_" + str(r["口径"]),
                         "subset": str(r["划分"]), "icc": icc,
                         "k_images_per_sample": k, "design_effect": deff,
                         "effective_samples_per_physical_sample": k / deff,
                         "variance_sample": float(r["方差_样间"]),
                         "variance_section": float(r["方差_截面间"]),
                         "variance_photo": float(r["方差_照片间"]),
                         "share_sample_pct": sh_s * 100, "share_section_pct": sh_c * 100,
                         "share_photo_pct": sh_p * 100})

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT_DIR, "x2_design_effect.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame({"dim": np.arange(len(per_dim)), "icc": per_dim}).to_csv(
    os.path.join(OUT_DIR, "x2_feature_icc_by_dim.csv"), index=False)

print("\n=== design effect summary ===")
for src in out["source"].unique():
    r = out[(out["source"] == src) & (out["k_images_per_sample"] == 6)].iloc[0]
    print(f"{src:45s} ICC={r['icc']:.3f} k=6 DEFF={r['design_effect']:.2f} "
          f"n_eff={r['effective_samples_per_physical_sample']:.2f}")
print("\ntest set: 66 images -> effective independent units:",
      round(66 / out[(out["source"].str.startswith("prediction")) &
                     (out["k_images_per_sample"] == 6)].iloc[0]["design_effect"], 2))
print("saved:", os.path.join(OUT_DIR, "x2_design_effect.csv"))
