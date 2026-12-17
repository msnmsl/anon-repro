# -*- coding: utf-8 -*-
"""Sanity check: split, model loading, ensemble inference vs v3 CSV."""
import os
import numpy as np
import pandas as pd
from common import (PROJ, OUT_DIR, load_dataset, build_caches, load_models, load_scaler,
                    to_tensor, predict_members, inverse_labels, extract_resnet_features,
                    metrics_from_arrays)

os.makedirs(OUT_DIR, exist_ok=True)
d = load_dataset()
print("split:", len(d["train_ids"]), len(d["val_ids"]), len(d["test_ids"]))
print("test labels:", sorted(d["group_label"][s] for s in d["test_ids"]))
print("test samples:", d["test_ids"])

test_ids = d["test_ids"]
names, ids = [], []
for s in test_ids:
    names += d["names"][s]
    ids += [s] * 6
paths = [os.path.join(PROJ, "data", "raw", n) for n in names]
roi, full, masks = build_caches(paths)
models_, w = load_models()
scaler = load_scaler()

all_pred, all_feat = [], []
for i in range(0, len(roi), 16):
    t = to_tensor(roi[i:i + 16])
    pm = predict_members(models_, t)
    raw = {k: inverse_labels(v, scaler) for k, v in pm.items()}
    ens = sum(w[j] * raw[k] for j, k in enumerate(models_))
    all_pred += list(ens)
    all_feat.append(extract_resnet_features(models_, t))
feats = np.vstack(all_feat)

df = pd.DataFrame({"image_name": names, "sample": ids,
                   "true": [d["group_label"][s] for s in ids], "pred": all_pred})
sdf = df.groupby("sample").agg(true=("true", "first"), pred=("pred", "mean")).reset_index()
print("sample-level:", metrics_from_arrays(sdf["true"], sdf["pred"]))
print("image-level:", metrics_from_arrays(df["true"], df["pred"]))

ref = pd.read_csv(os.path.join(PROJ, "output_group_split_v3", "v3_ensemble_best_predictions.csv"))
ref = ref.set_index("image_name").loc[df["image_name"]]
diff = np.abs(ref["pred"].values - df["pred"].values)
print(f"vs v3 csv: mean|diff|={diff.mean():.6f}, max|diff|={diff.max():.6f}")

np.savez(os.path.join(OUT_DIR, "sanity_test_features.npz"),
         features=feats, sample=np.array(ids), image_name=np.array(names),
         pred=np.array(all_pred), true=np.array(df["true"]))
print("saved sanity features")
