# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""Shared utilities for the NAMMD dataset-expansion pilot experiments."""
import os
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

PROJ = P("")
DATA_ROOT = os.path.join(PROJ, "data")
V3_DIR = os.path.join(PROJ, "output_group_split_v3")
OUT_DIR = os.path.join(PROJ, "output_nammd_exp")
K = 6
SEED = 42
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CPU_THREADS = 8

# v3 report: val sample MAE of the three deployed members
MEMBER_VAL_MAE = {"resnet34": 0.0187, "shufflenet_v2": 0.0357, "efficientnet_b3": 0.0302}


# ==================== split (identical to v1/v3) ====================
def build_sample_groups(image_paths, labels):
    n = len(image_paths)
    if n % K != 0:
        raise ValueError(f"{n} images is not a multiple of {K}")
    groups = []
    for g in range(n // K):
        idx = list(range(g * K, (g + 1) * K))
        cnt = Counter(round(float(labels[i]), 6) for i in idx)
        mode_val, _ = cnt.most_common(1)[0]
        groups.append({"group": g, "idx": idx,
                       "images": [os.path.basename(image_paths[i]) for i in idx],
                       "label": float(mode_val), "mixed": len(cnt) > 1,
                       "label_detail": dict(sorted(cnt.items()))})
    return groups


def split_groups(groups, seed=SEED):
    rng = np.random.RandomState(seed)
    order = sorted(range(len(groups)), key=lambda i: (groups[i]["label"], i))
    shuffled, i = [], 0
    while i < len(order):
        j = i
        while j < len(order) and groups[order[j]]["label"] == groups[order[i]]["label"]:
            j += 1
        block = order[i:j]
        rng.shuffle(block)
        shuffled.extend(block)
        i = j
    train, val, test = [], [], []
    for pos, gi in enumerate(shuffled):
        r = pos % 7
        if r == 5:
            val.append(gi)
        elif r == 6:
            test.append(gi)
        else:
            train.append(gi)
    return sorted(train), sorted(val), sorted(test)


def load_dataset():
    df = pd.read_csv(os.path.join(DATA_ROOT, "labels.csv"))
    image_paths = [os.path.join(DATA_ROOT, "raw", n) for n in df["image_name"]]
    labels = df["silicon_content"].values.astype(float)
    groups = build_sample_groups(image_paths, labels)
    train_ids, val_ids, test_ids = split_groups(groups, SEED)
    name2group, group_label = {}, {}
    names, paths_by_sample, idx_by_sample = {}, {}, {}
    for g in groups:
        sid = g["group"]
        group_label[sid] = g["label"]
        names[sid] = g["images"]
        paths_by_sample[sid] = [image_paths[i] for i in g["idx"]]
        idx_by_sample[sid] = g["idx"]
        for nm in g["images"]:
            name2group[nm] = sid
    return {
        "groups": groups, "train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids,
        "name2group": name2group, "group_label": group_label, "names": names,
        "paths_by_sample": paths_by_sample, "idx_by_sample": idx_by_sample,
        "image_paths": image_paths, "labels": labels,
    }


# ==================== ROI (identical to v2/v3) ====================
def detect_roi(img, thr=200, min_frac=0.02, margin=0.06):
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    mask = a.min(axis=2) < thr
    h, w = mask.shape
    cols = mask.sum(axis=0) > h * min_frac
    rows = mask.sum(axis=1) > w * min_frac
    if cols.sum() < 10 or rows.sum() < 10:
        return None
    x0, x1 = int(np.argmax(cols)), w - 1 - int(np.argmax(cols[::-1]))
    y0, y1 = int(np.argmax(rows)), h - 1 - int(np.argmax(rows[::-1]))
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if bw < 0.15 * w or bh < 0.15 * h or (bw > 0.98 * w and bh > 0.98 * h):
        return None
    mx, my = int(bw * margin), int(bh * margin)
    return (max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my))


def pad_to_square(img, fill=255):
    w, h = img.size
    s = max(w, h)
    canvas = Image.new(img.mode, (s, s), (fill,) * (3 if img.mode == "RGB" else 1))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def roi_and_mask(img, size=224):
    """Return ROI square image and a 224x224 white-background mask (255=bg)."""
    a = np.asarray(img.convert("RGB"))
    white = (a.min(axis=2) >= 200).astype(np.uint8) * 255
    r = detect_roi(img)
    box = r if r is not None else (0, 0, img.size[0], img.size[1])
    crop = img.crop(box)
    mask = Image.fromarray(white, mode="L").crop(box)
    sq = pad_to_square(crop)
    sqm = pad_to_square(mask, fill=255)
    return (sq.resize((size, size), Image.BICUBIC),
            sqm.resize((size, size), Image.NEAREST))


def full_resize(img, size=224):
    return img.convert("RGB").resize((size, size), Image.BICUBIC)


def build_caches(paths, size=224):
    roi, full, masks = [], [], []
    t0 = time.time()
    for p in paths:
        im = Image.open(p).convert("RGB")
        r, m = roi_and_mask(im, size)
        roi.append(r)
        masks.append(m)
        full.append(full_resize(im, size))
    print(f"  cached {len(paths)} images in {time.time()-t0:.1f}s")
    return roi, full, masks


# ==================== models ====================
class ResNet34Reg(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet34(weights=None)
        self.features = nn.Sequential(*list(base.children())[:-2])
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(0.24),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Linear(128, 1))

    def forward_features(self, x):
        f = self.features(x)
        return self.global_pool(f).flatten(1)

    def forward(self, x):
        return self.regressor(self.forward_features(x))


class ShuffleV2Reg(nn.Module):
    def __init__(self):
        super().__init__()
        b = models.shufflenet_v2_x1_0(weights=None)
        in_f = b.fc.in_features
        b.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, 128),
                             nn.ReLU(inplace=True), nn.Linear(128, 1))
        self.b = b

    def forward(self, x):
        return self.b(x)


class EffNetB3Reg(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.efficientnet_b3(weights=None)
        in_f = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(in_f, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, x):
        return self.backbone(x)


def load_models():
    torch.set_num_threads(CPU_THREADS)
    models_ = {}
    specs = [("resnet34", "model_A1_roi_noCons.pth", ResNet34Reg),
             ("shufflenet_v2", "model_shufflenet_v2_s42.pth", ShuffleV2Reg),
             ("efficientnet_b3", "model_efficientnet_b3_s42.pth", EffNetB3Reg)]
    for key, fn, cls in specs:
        ck = torch.load(os.path.join(V3_DIR, fn), map_location="cpu", weights_only=False)
        m = cls()
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        m.to(memory_format=torch.channels_last)
        models_[key] = m
        print(f"  loaded {key}: {fn} (use_roi={ck.get('use_roi')})")
    w = np.array([1.0 / MEMBER_VAL_MAE[k] for k in models_])
    w = w / w.sum()
    print("  ensemble weights:", {k: round(float(x), 3) for k, x in zip(models_, w)})
    return models_, w


def load_scaler():
    return joblib.load(os.path.join(V3_DIR, "scaler.pkl"))


# ==================== tensors / inference ====================
_tf = transforms.Compose([transforms.ToTensor(),
                          transforms.Normalize(MEAN, STD)])


def to_tensor(imgs):
    return torch.stack([_tf(im) for im in imgs]).contiguous(memory_format=torch.channels_last)


def inverse_labels(p_scaled, scaler):
    return scaler.inverse_transform(np.asarray(p_scaled).reshape(-1, 1)).flatten()


def predict_members(models_, tensors):
    out = {}
    with torch.no_grad():
        for k, m in models_.items():
            out[k] = m(tensors).numpy().reshape(-1)
    return out


def extract_resnet_features(models_, tensors):
    with torch.no_grad():
        return models_["resnet34"].forward_features(tensors).numpy()


def sample_mean_features(feats, sample_ids):
    df = pd.DataFrame(feats)
    df["sample"] = sample_ids
    return df.groupby("sample").mean().values, np.array(sorted(df["sample"].unique()))


def metrics_from_arrays(true, pred):
    t, p = np.asarray(true, float), np.asarray(pred, float)
    ae = np.abs(t - p)
    return {"n": len(t), "mae": float(ae.mean()),
            "rmse": float(np.sqrt(np.mean((t - p) ** 2))),
            "max_ae": float(ae.max()), "bias": float(np.mean(p - t)),
            "p03": float((ae <= 0.03).mean() * 100),
            "p06": float((ae <= 0.06).mean() * 100)}
