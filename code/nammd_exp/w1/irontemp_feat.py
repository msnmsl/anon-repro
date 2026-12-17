# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""irontemp_feat.py — iron_temp 域锚点级特征提取 (E5/E6 共用)

对每个锚点(人工测温点)取其 ±60s 窗口内至多 8 帧(均匀采样)，
用 torchvision efficientnet_b0(ImageNet 预训练, 冻结)分别提取 ir/pano 的
1280 维池化特征, 拼接为 2560 维, 取窗口均值作为该锚点的特征向量。

输入:
  $SUPP_DATA/irontemp/{east,west}/regression/train_dataset.csv
  $SUPP_DATA/irontemp/{east,west}/regression/test_dataset_anchor_window.csv
输出:
  output_nammd_exp/irontemp_domain_20261030/features_{port}.npz
    feat [N,2560] float32 / label [N] / t [N] datetime64 / n_frames [N]
固定种子: crc32 派生, 重跑一致。
"""
import sys, os, zlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


SEED = zlib.crc32(b'irontemp-feat') % 99991
torch.manual_seed(SEED); np.random.seed(SEED)
BASE = P("external/irontemp")
OUT = P("output_nammd_exp/irontemp_domain_20261030")
MAX_FRAMES_PER_ANCHOR = 8
DEV = 'cpu'

def resolve(p, port):
    """CSV 内路径可能指向原始采集机器, 统一重映射到本地;
    找不到直接报错, 禁止静默置零."""
    q = str(p).replace('\\', '/')
    if os.path.exists(q):
        return q
    if 'regression' in q:
        tail = q.split('regression', 1)[1].lstrip('/')
        cand = f'{BASE}/{port}/regression/{tail}'
        if os.path.exists(cand):
            return cand
    return None

TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def build_backbone():
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier = nn.Identity()          # forward -> pooled 1280-d
    m.eval()
    return m.to(DEV)

@torch.no_grad()
def embed_paths(model, paths, desc):
    feats = []
    bs = 32
    for i in range(0, len(paths), bs):
        batch = []
        for p in paths[i:i+bs]:
            batch.append(TF(Image.open(p).convert('RGB')))
        x = torch.stack(batch).to(DEV)
        f = model(x).float().cpu().numpy()
        feats.append(f)
        if (i // bs) % 20 == 0:
            print(f'  {desc} {i+len(batch)}/{len(paths)}', flush=True)
    return np.concatenate(feats, 0)

def anchor_frames(df, rng):
    """按锚点分组, 每锚点均匀采样至多 MAX_FRAMES 帧."""
    out = []
    for mat, g in df.groupby('matched_anchor_time'):
        g = g.sort_values('timestamp')
        if len(g) > MAX_FRAMES_PER_ANCHOR:
            idx = np.linspace(0, len(g) - 1, MAX_FRAMES_PER_ANCHOR).round().astype(int)
            g = g.iloc[idx]
        out.append((mat, g['label'].iloc[0], g['timestamp'].iloc[0],
                    g['ir_img_path'].tolist(), g['pano_img_path'].tolist()))
    return out

def run_port(port, model, rng):
    tr = pd.read_csv(f'{BASE}/{port}/regression/train_dataset.csv')
    te = pd.read_csv(f'{BASE}/{port}/regression/test_dataset_anchor_window.csv')
    tr['split'], te['split'] = 'train', 'test'
    df = pd.concat([tr, te], ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    anchors = anchor_frames(df, rng)
    kept, dropped = [], 0
    for a in anchors:
        ir_ok = [resolve(p, port) for p in a[3]]
        pano_ok = [resolve(p, port) for p in a[4]]
        if all(x is not None for x in ir_ok) and all(x is not None for x in pano_ok):
            kept.append((a[0], a[1], a[2], ir_ok, pano_ok))
        else:
            dropped += 1
    print(f'[{port}] anchors={len(anchors)} kept={len(kept)} dropped(图不全)={dropped}')
    anchors = kept
    ir_paths = [p for a in anchors for p in a[3]]
    pano_paths = [p for a in anchors for p in a[4]]
    f_ir = embed_paths(model, ir_paths, f'{port}-ir')
    f_pano = embed_paths(model, pano_paths, f'{port}-pano')
    # 每锚点: 窗口帧特征均值 -> 拼接 2560
    feat = np.zeros((len(anchors), 2560), np.float32)
    k = 0
    for j, a in enumerate(anchors):
        n = len(a[3])
        feat[j] = np.concatenate([f_ir[k:k+n].mean(0), f_pano[k:k+n].mean(0)])
        k += n
    labels = np.array([a[1] for a in anchors], np.float64)
    times = pd.to_datetime([a[2] for a in anchors]).values
    cut = pd.Timestamp('2026-08-17' if port == 'east' else '2026-09-26')
    split = np.array(['train' if pd.Timestamp(a[2]) < cut else 'test' for a in anchors])
    np.savez_compressed(f'{OUT}/features_{port}.npz', feat=feat, label=labels,
                        t=times, split=split, n_frames=np.array([len(a[3]) for a in anchors]))
    print(f'[{port}] saved features_{port}.npz  {feat.shape}')

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    model = build_backbone()
    for port in ['east', 'west']:
        run_port(port, model, rng)
    print('DONE')
