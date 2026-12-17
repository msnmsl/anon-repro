# -*- coding: utf-8 -*-
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import P  # noqa: E402
"""e6_irontemp_perturb.py — iron_temp 域 E6: 强制扰动臂 (ε* 保底)

P  = east 全程干净锚点(均匀抽 120 个) 的 ir+pano 特征(干净)
Q  = 同批锚点的红外流扰动版本(全景保持干净, 物理语义=IR 相机镜头/增益退化)
条件网格(12) × 种子(3, 仅噪声类条件有效):
  exposure {0.7,1.3} / blur σ{1,2,3} / noise σ{5,10,15} / jpeg {30,50}
  gamma {0.7,1.4} / contrast {0.7,1.3}
verdict = 干净 P 上 5 折 CV 的 ridge 头(λ 内选) → 扰动特征上的 MAE;
距离    = 干净 P vs 扰动 Q 的 nammd / MMDAgg min_p。
输出: e6_irontemp_perturb.csv + e6_irontemp_report.txt
"""
import os, sys, zlib
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

sys.path.insert(0, P("nammd_exp"))
from nammd_core import mmd_nammd_equal, median_sigma
from mmdagg_core import mmdagg_test
from irontemp_feat import resolve

BASE = P("external/irontemp")
OUT = P("output_nammd_exp/irontemp_domain_20261030")
N_ANCHORS, MAX_FRAMES = 120, 8
DEV = 'cpu'
TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                         transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def pseed(tag):
    return int(zlib.crc32(tag.encode('utf-8')) % 99991)

def build_backbone():
    import torch.nn as nn
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier = nn.Identity()
    m.eval()
    return m.to(DEV)

def perturb(img, cond, rng):
    kind, par = cond
    if kind == 'exposure':
        img = ImageEnhance.Brightness(img).enhance(par)
    elif kind == 'blur':
        img = img.filter(ImageFilter.GaussianBlur(par))
    elif kind == 'noise':
        arr = np.asarray(img).astype(np.float32)
        arr += rng.normal(0, par, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    elif kind == 'jpeg':
        import io
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=int(par))
        img = Image.open(buf).convert('RGB')
    elif kind == 'gamma':
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = np.power(arr, par)
        img = Image.fromarray((arr * 255).astype(np.uint8))
    elif kind == 'contrast':
        img = ImageEnhance.Contrast(img).enhance(par)
    elif kind == 'dust':
        # 镜头积灰: 半透明灰色椭圆斑(中心偏上, 尺寸随 par)
        from PIL import ImageDraw
        ov = Image.new('RGBA', img.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        w, h = img.size
        dr.ellipse([w*0.30, h*0.10, w*(0.30+0.4*par+0.2), h*(0.10+0.3*par+0.15)],
                   fill=(120, 115, 105, int(160*par)))
        img = Image.alpha_composite(img.convert('RGBA'), ov).convert('RGB')
    elif kind == 'occlude':
        # 中心遮挡: 黑色矩形覆盖中心 par 比例区域
        from PIL import ImageDraw
        dr = ImageDraw.Draw(img)
        w, h = img.size
        dr.rectangle([w*(0.5-par/2), h*(0.5-par/2), w*(0.5+par/2), h*(0.5+par/2)], fill=0)
    return img

@torch.no_grad()
def embed_ir(model, flat_paths, cond, seed):
    """flat_paths: 拍平的 ir 帧路径; 仅 ir 扰动. 返回 [总帧数, 1280]."""
    rng = np.random.default_rng(pseed(f'{cond}-{seed}'))
    feats = []
    for i in range(0, len(flat_paths), 32):
        batch = []
        for ir_path in flat_paths[i:i+32]:
            try:
                img = Image.open(ir_path).convert('RGB')
                img = perturb(img, cond, rng)
                batch.append(TF(img))
            except Exception:
                batch.append(torch.zeros(3, 224, 224))
        x = torch.stack(batch).to(DEV)
        feats.append(model(x).float().cpu().numpy())
    return np.concatenate(feats, 0)

def ridge_fit_pred(XP, lp, XQ):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.metrics import mean_absolute_error
    mu, sd = XP.mean(0), XP.std(0) + 1e-8
    Ps = (XP - mu) / sd
    n_comp = max(2, min(32, len(XP) - 1))
    pca = PCA(n_components=n_comp, random_state=0).fit(Ps)
    Pp = pca.transform(Ps)
    kf = KFold(5, shuffle=True, random_state=0)
    best = (None, np.inf)
    for lam in [0.1, 1.0, 10.0, 100.0, 1000.0]:
        errs = [mean_absolute_error(lp[va], Ridge(alpha=lam).fit(Pp[tr], lp[tr]).predict(Pp[va]))
                for tr, va in kf.split(Pp)]
        m = float(np.mean(errs))
        if m < best[1]:
            best = (lam, m)
    head = Ridge(alpha=best[0]).fit(Pp, lp)
    return float(best[1]), head.predict(pca.transform((XQ - mu) / sd))

def main():
    import torch.nn as nn2
    model = build_backbone()
    tr = pd.read_csv(f'{BASE}/east/regression/train_dataset.csv')
    te = pd.read_csv(f'{BASE}/east/regression/test_dataset_anchor_window.csv')
    tr['split'], te['split'] = 'train', 'test'
    df = pd.concat([tr, te], ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    # 与 irontemp_feat 完全一致的锚点/帧采样
    rng0 = np.random.default_rng(pseed('irontemp-feat'))
    anchors = []
    for mat, g in df.groupby('matched_anchor_time'):
        g = g.sort_values('timestamp')
        if len(g) > MAX_FRAMES:
            idx = np.linspace(0, len(g) - 1, MAX_FRAMES).round().astype(int)
            g = g.iloc[idx]
        anchors.append((mat, g['label'].iloc[0], g['timestamp'].iloc[0],
                        g['ir_img_path'].tolist(), g['pano_img_path'].tolist()))
    # 过滤图不全的锚点, 再均匀抽 120
    kept, dropped = [], 0
    for a in anchors:
        ir_ok = [resolve(p, 'east') for p in a[3]]
        pano_ok = [resolve(p, 'east') for p in a[4]]
        if all(x is not None for x in ir_ok) and all(x is not None for x in pano_ok):
            kept.append((a[0], a[1], a[2], ir_ok, pano_ok))
        else:
            dropped += 1
    print(f'anchors={len(anchors)} kept={len(kept)} dropped={dropped}')
    anchors = kept
    # 均匀抽 120 锚点
    step = max(1, len(anchors) // N_ANCHORS)
    sub = anchors[::step][:N_ANCHORS]
    labels = np.array([a[1] for a in sub], float)
    flat_ir = [p for a in sub for p in a[3]]
    flat_pano = [p for a in sub for p in a[4]]
    print(f'anchors={len(sub)} frames_ir={len(flat_ir)}')

    @torch.no_grad()
    def embed_clean(paths):
        fs = []
        for i in range(0, len(paths), 32):
            batch = []
            for p in paths[i:i+32]:
                try:
                    batch.append(TF(Image.open(p).convert('RGB')))
                except Exception:
                    batch.append(torch.zeros(3, 224, 224))
            fs.append(model(torch.stack(batch).to(DEV)).float().cpu().numpy())
        return np.concatenate(fs, 0)

    f_ir = embed_clean(flat_ir)
    f_pano = embed_clean(flat_pano)
    feat_clean = np.zeros((len(sub), 2560), np.float32)
    k = 0
    for j, a in enumerate(sub):
        n = len(a[3])
        feat_clean[j] = np.concatenate([f_ir[k:k+n].mean(0), f_pano[k:k+n].mean(0)])
        k += n
    mae_p, _ = ridge_fit_pred(feat_clean, labels, feat_clean[:1])
    print(f'MAE_P_cv(clean) = {mae_p:.3f}')

    CONDS = ([('exposure', 0.5), ('exposure', 0.7), ('exposure', 1.3), ('exposure', 1.5),
              ('blur', 2), ('blur', 4), ('blur', 6),
              ('noise', 10), ('noise', 20), ('noise', 40),
              ('jpeg', 20), ('jpeg', 40), ('gamma', 0.6), ('gamma', 1.6),
              ('contrast', 0.6), ('contrast', 1.4), ('dust', 0.5), ('occlude', 0.4)])
    SEEDS = [0, 1, 2]
    rows = []
    for kind, par in CONDS:
        for seed in SEEDS:
            if kind not in ('noise',) and seed > 0:
                continue  # 确定性条件只跑一次
            f_ir_c = embed_ir(model, flat_ir, (kind, par), seed)
            f_pano_c = embed_ir(model, flat_pano, (kind, par), seed)
            feat_q = np.zeros((len(sub), 2560), np.float32)
            k = 0
            for j, a in enumerate(sub):
                n = len(a[3])
                feat_q[j] = np.concatenate([f_ir_c[k:k+n].mean(0), f_pano_c[k:k+n].mean(0)])
                k += n
            _, pred_q = ridge_fit_pred(feat_clean, labels, feat_q)
            err = pred_q - labels
            mae_q = float(np.abs(err).mean())
            mu, sd = np.vstack([feat_clean, feat_q]).mean(0), np.vstack([feat_clean, feat_q]).std(0) + 1e-8
            P = (feat_clean - mu) / sd
            Q = (feat_q - mu) / sd
            sig = median_sigma(P, Q)
            m2 = min(len(P), len(Q))
            rn = mmd_nammd_equal(P[:m2], Q[:m2], sig)
            nammd = rn['nammd'] if isinstance(rn, dict) else rn
            rr = mmdagg_test(P, Q, B1=299, B2=99, n_grid=10, seed=pseed(f'{kind}-{par}-{seed}'))
            rows.append(dict(condition=f'{kind}_{par}', seed=seed, nQ=len(sub),
                             MAE_Q=round(mae_q, 3), dMAE=round(mae_q - mae_p, 3),
                             nammd=round(float(nammd), 6), exc_max=round(float(rr['exc_max']), 4),
                             min_p=round(float(rr['min_p']), 5)))
            print(f'  {kind}_{par} s{seed}: MAE={mae_q:.2f} dMAE={mae_q-mae_p:+.2f} '
                  f'nammd={nammd:.4f} min_p={rr["min_p"]:.4f}', flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(f'{OUT}/e6_irontemp_perturb.csv', index=False)
    lines = [f'E6 扰动臂: MAE_P_cv(clean)={mae_p:.3f}, {len(R)} 条件实例', '=' * 60, R.to_string(index=False)]
    from scipy.stats import spearmanr
    rho, pv = spearmanr(R.nammd, R.dMAE)
    lines.append(f'\nrho(nammd, dMAE) = {rho:+.3f} (p={pv:.4f}, n={len(R)})')
    rho2, pv2 = spearmanr(R.min_p, R.dMAE)
    lines.append(f'rho(min_p, dMAE) = {rho2:+.3f} (p={pv2:.4f}, n={len(R)})')
    for d in (3, 5, 8):
        lines.append(f'keep@{d} = {int((R.dMAE <= d).sum())}/{len(R)}')
    open(f'{OUT}/e6_irontemp_report.txt', 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines[-6:]))

if __name__ == '__main__':
    main()
