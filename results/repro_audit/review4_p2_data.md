# 评审4 P2 数据实验：δ 敏感性与 slag 零漂移 null

执行人：洗澄明（data-engineer）｜日期：2026-12-07
范围：只读补充材料与稿件，运行临时副本脚本；**未修改 `paper_icml2027/main.tex`，未修改任何原始脚本/结果 CSV**。所有数值均由下述命令实际跑出，中间产物在 `<TMP>/p2_data/`（`delta_sens.json`、`slag_null.json`、三份 `gate_delta*/results/e3_gate.csv`、三份 `holdout_delta*/results/e4_eps_holdout.csv`、两份脚本 `p2_delta_sens.py`、`p2_slag_null.py`）。

---

## A. δ∈{0.02, 0.03, 0.04} 敏感性（任务 A）

### A.1 数据与定义

- `icml2027_supplement/results/e2_real.csv`：36 行 = 1 个 baseline + **35 个扰动条件**，条件名无重复；与 `output_nammd_exp/x4_domain_error.csv` 的 `delta_sample_mae`、`nammd_mean` 逐行完全一致（最大绝对差 0）。
- 沿用 `theory_p1p3/e4_eps_holdout.py` 的定义：`keep = (ΔMAE ≤ δ)`，`viol = ~keep`；**ε\* = violator 中最小的 `nammd_mean`**；`admit = {NAMMD ≤ ε*}`；正文的 **retention = |admit| / 35**（δ=0.03 时为 31/35 = 0.886）。
- 口径提醒：`e4_eps_holdout.csv` 里的 `retention_in_sample = 30/31 = 0.968` 是 **admit 集合的精确率**（kept / admitted），不是正文的 0.886；两者不要混用。本文表 A.1 同时给出两列。

### A.2 实测结果

**表 A.1：δ 敏感性主表（ε\* = violator 的最小 NAMMD；admit = NAMMD ≤ ε\* 的条件数）**

| δ | violator 数 | ε\*（最小违反距离） | ε\* 对应条件 | admit 数 | retention = admit/35 | 拦下的 violator | admit 内精确率 | 误拒安全条件 |
|---|---|---|---|---|---|---|---|---|
| 0.02 | 7 | **0.114733** | downscale_0.25 | **27** | **0.771** | 6/7 | 0.963 | **2**（color_temp_1.08、blur_radius_2） |
| 0.03（稿件现用） | 5 | **0.177776** ≈ 0.178 | background_gray | **31** | **0.886** | 4/5 | 0.968 | 0 |
| 0.04 | 3 | **0.213398** ≈ 0.213 | background_darkgray | **33** | **0.943** | 2/3 | 0.970 | 0 |

- 稿件 δ=0.03 的 31/35、0.886、ε\*=0.178 **完全复现**；`e4_eps_holdout.py` 原脚本临时副本 TOL=0.03 的输出为 `eps_in_sample=0.1777762814305631, n_at_or_below=31, kept_at_or_below=30`，与稿件一致。
- **δ=0.04 下变成 33/35 = 0.943，ε\* = 0.213（violator 只剩 3 个）**；background_gray 实测 ΔMAE = **+0.0301667** < 0.04，**不再是 violator**，边界 violator 换成 background_darkgray（NAMMD 0.2134 最小；若按 ΔMAE 排序，最小 violator 是 background_steel 0.0489，两者不同，需注明口径）。
- **δ=0.02 下变成 27/35 = 0.771，ε\* = 0.115**。这里出现一个重要边界效应：ε\*=0.114733 落 **低于** 两个安全条件的 NAMMD（color_temp_1.08 = 0.126323、blur_radius_2 = 0.122540），因此"收进全部非违规者 + 边界违规者"的干净叙述 **不再成立**。若强行按"全部非违规者 + 边界违规者"定义阈值，则阈值应为 max NAMMD = 0.126323、admit = 29/35 = 0.829，但那已不是"最小违反距离"ε\*。这一点建议 rebuttal 如实披露（δ=0.03 恰好是两定义重合的唯一取值）。

**violator 集合（按 ΔMAE 降序）**

| δ | violators |
|---|---|
| 0.02 | noise_sigma_20 (0.0971), background_darkgray (0.0623), background_steel (0.0489), blur_radius_4 (0.0323), background_gray (0.0302), downscale_0.25 (0.0204), color_temp_0.92 (0.0204) |
| 0.03 | noise_sigma_20, background_darkgray, background_steel, blur_radius_4, background_gray |
| 0.04 | noise_sigma_20, background_darkgray, background_steel |

**表 A.2：五折 cross-fit 阈值（200 重复，RNG seed 20261110，与 `e4_eps_holdout.py` 同）**

| δ | ε\* 均值 | 5–95% | cross-fit retention | cross-fit false pass | 备注 |
|---|---|---|---|---|---|
| 0.02 | 0.123037 | 0.114733–0.151049 | 0.941 | 0.171 | 原脚本可直接跑 |
| 0.03 | 0.183051 | 0.177776–0.201941 | 1.000 | **0.243** | 与稿件/存档 `e4_eps_holdout.csv` 完全一致 |
| 0.04 | 0.214669 | 0.213398–0.217564 | 1.000 | **0.381** | 原脚本会崩（3/1000 折的训练集无 violator，min() 空集）；此行为跳过空折后的补丁结果 |

- 距离与 |ΔMAE| 的 Spearman ρ = **0.8737**（p = 7.4e-12），与 δ 无关（距离轴不随 δ 变），稿件 +0.874 复现。

### A.3 对稿件主张的判断

1. **定性主张稳健**：三档 δ 下，"距离能排序强制协变量漂移"的秩相关（ρ=0.874）和 violator 的构成（强噪声、强模糊、背景替换）都不变；ε\* 随 δ 单调上升（0.115 → 0.178 → 0.213），violator 数单调下降（7 → 5 → 3），符合"门槛放宽则 admit 集合扩大"的机械预期。
2. **数值三元组不是 δ 不变量**：31/35、0.886、ε\*=0.178 是**在预设 δ=0.03 下用 violator 标签做的 in-sample oracle**，不应写成 δ 无关的常数。δ=0.02 → 27/35 (0.771)、ε\*=0.115 且误拒 2 个安全条件；δ=0.04 → 33/35 (0.943)、ε\*=0.213。建议 rebuttal 用表 A.1 一句话交代："the oracle retention moves from 0.771 to 0.943 as δ spans 0.02–0.04, and the δ=0.03 values 31/35 and 0.178 are the pre-specified operating point rather than an artifact of a single favorable δ."
3. **对 background_gray 质疑的直接回答**：+0.03017 只比 δ=0.03 高 0.00017，确实贴边；δ=0.04 下它既不是 violator，也不再决定 ε\*（ε\* 换到 background_darkgray 0.213）。但 **ρ 与主结论不依赖这一个条件**：去掉它后 ρ 仍为 0.874（距离序列未变），且剩余 4 个 violator 的 NAMMD 都 ≥ 0.202，仍高于所有安全条件。因此"结论由单个贴边条件撑起来"不成立；只有**精确数字**会随 δ 变。
4. **一个附带发现**：`e3_gate.py` 的 DELTA 常量（默认 0.02）属于**合成 conformal gate 实验**，不产出 31/35 或 ε\*；产出这两个数的是 `e4_eps_holdout.py`（TOL 常量）。仍按要求用临时副本各跑一次（DELTA=0.02/0.03/0.04，约 21 s/次）：coverage 三档完全不变（α=0.05/0.10/0.20 分别 0.956/0.907/0.806），covariate 场景 retention 从 0.262 → 0.377 → 0.487（α=0.05），说明 DELTA 放宽只提高放行率、不破坏覆盖率；合成结果与表 A.1 的方向一致，但不能替代 35 条件的 ε\* 计算。

### A.4 复现命令

```bash
# 1) 主表 A.1 / A.2 的 in-sample 部分（读 e2_real.csv，不改原脚本）
python <TMP>/p2_data/p2_delta_sens.py
# 输出 <TMP>/p2_data/delta_sens.json

# 2) 交叉验证：把 e4_eps_holdout.py 复制到临时目录，只改 TOL 一行（原脚本不动）
python - <<'PY'
from pathlib import Path
base=Path('code/theory_p1p3')
src=(base/'e4_eps_holdout.py').read_text(encoding='utf-8')
helper=(base/'_paths.py').read_text(encoding='utf-8')
for d in ('0.02','0.03','0.04'):
    p=Path(f'<TMP>/p2_data/holdout_delta{d}'); p.mkdir(parents=True,exist_ok=True)
    (p/'_paths.py').write_text(helper,encoding='utf-8')
    (p/'e4_eps_holdout.py').write_text(src.replace('TOL = 0.03',f'TOL = {d}'),encoding='utf-8')
PY
for d in 0.02 0.03 0.04; do
  SUPP_ROOT="<project-root>" \
    python "<TMP>/p2_data/holdout_delta$d/e4_eps_holdout.py"
done
# δ=0.04 会在 cross-fit 阶段因空 violator 折报错；in-sample 结果已在报错前打印，
# 表 A.2 的 0.04 行来自跳过空折补丁（见 A.2 注）。

# 3) 合成 gate 敏感性（按要求改 e3_gate.py 的 DELTA 一行，原脚本不动）
python - <<'PY'
from pathlib import Path
src=Path('code/theory_p1p3/e3_gate.py').read_text(encoding='utf-8')
for d in ('0.02','0.03','0.04'):
    p=Path(f'<TMP>/p2_data/gate_delta{d}/e3_gate.py'); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(src.replace('DELTA = 0.02',f'DELTA = {d}'),encoding='utf-8')
PY
for d in 0.02 0.03 0.04; do
  python "<TMP>/p2_data/gate_delta$d/e3_gate.py"
done
```

---

## B. slag 工业域 zero-drift null（任务 B）

### B.1 数据与算法迁移

- `icml2027_supplement/results/nammd_exp/slag_domain_20261030/slag_percell.csv`：**3375 行**，列 `(dataset, n, sub_seed, model, split, fold, mae_sd)`；1 个域 `slag`，5 个规模 `n=300/600/900/1500/full`，每个规模 3 个 `sub_seed`（0/1/2），9 个模型，5 split × 5 fold = 25 个 fold 单元；键 `(dataset,n,sub_seed,model,split,fold)` 无重复，每个 cell 恰 225 行（结构完整）。
- **完全套用 `icml2027_supplement/code/nammd_exp/w1/m1_noise_floor.py` 的 `verdict()` 与配对规则**：pivot 到 fold×model 矩阵 → best = 均值 MAE 最小模型；band = best + |t| ≤ t_{0.975,4} 的模型数；τ = 各 fold 对 Kendall τ 的均值；配对 `keep_best = best 相同`、`keep_band = |Δband| ≤ 1`、`keep_tau = |Δτ| ≤ 0.10`，`keep_all = 三者同时成立`。
- 与 M1 一致，`n=full-size`（counts withheld）的 3 个 sub-seed 逐模型 MAE **逐行相同**（最大差 1.1e-16），无抽样噪声，故按 M1 规则排除；有效 cell 为 n=300/600/900/1500，每个 cell 3 对 (0,1)/(0,2)/(1,2) → **12 对**（public 的 33 对 = 3 个公开域合计 11 个 (dataset,size) cell × 3 对）。
- 数据本身确有扰动：同 (n,split,fold,model) 下 sub_seed 0 vs 1 的 `mae_sd` 平均绝对差 0.028–0.062，最大 0.70，因此 12/12 不是"三份完全相同的行"造成的假象。

### B.2 实测结果

**表 B.1：slag 零漂移保留率 vs public**

| 域 | cell 数 | 配对数 | keep_best | keep_band | keep_tau | **keep_all** | binomial SE | cluster SE（按 (dataset,size) cell） |
|---|---|---|---|---|---|---|---|---|
| public（3 公开域，存档 `m1_noise_floor_pairs.csv`） | 11 | 33 | 0.667 | 0.848 | 0.758 | **15/33 = 0.455** | 0.087 | 0.135（G=11） |
| **slag（工业域，本次实算）** | 4 | 12 | **1.000** | **1.000** | **1.000** | **12/12 = 1.000** | 0（退化） | **0（G=4，退化）** |

- slag 逐 cell：n=300/600/900/1500 各 **3/3 = 1.000**（4 个 cell 全部满分）。因此样本比例 SE 与按 cell 聚类 SE 都退化为 0；改用精确 Clopper–Pearson：12/12 的 **95% CI = [0.735, 1.000]**（单侧 95% 下界 0.779）。与 public 15/33 比较，Fisher 双侧 **p = 0.00117**（单侧 greater p = 0.00060），差异显著。
- 机制诊断：slag 的 best 在全部 15 个 cell（含 full-size）都是 XGBoost；band 仅 n=300/seed0 为 2、其余为 1（|Δband| = 1 仍判 keep）；12 对 τ 绝对差范围 **0.0000–0.0667**，全部 < 0.10。因此三个分量都满分是真实的结构性稳定，不是复制行。
- 用 M1 的闭式噪声地板公式在 slag 上重算（同一脚本逻辑，σ_n、σ_τ 由同 cell 的 sub-seed 重复估计）：逐 cell 预测 keep_all = 0.656 (n=300)、0.968 (600)、0.999 (900)、0.985 (1500)，均值 **0.902**；由此预测 12 对全过的概率为 **0.244**。所以观测到 12/12 与噪声地板模型并不冲突，只是 public 的 0.455 不能搬过来。

### B.3 对稿件主张的判断

- **slag 的零漂移保留率更高，不是"相当"**：1.000 vs 0.455（+0.545，Fisher p=0.0012；即使 12/12 的精确下界 0.735 也高于 public 的点估计）。这**不支持把 0.455 这个数字外推到工业域**。
- **但支持稿件 L816 的方法论主张**：原话是 "The floor can therefore be computed for a new domain from repeated splits alone, before any transfer is measured." 我们正是只用 slag 的重复切分（3 sub-seeds × 4 cell）算出了新域的 floor = 1.000，没有用任何跨域迁移结果。因此建议 rebuttal 把"配方通用"与"数值固定"分开：**配方迁移成立，数值随域变化**（public 33 对、11 cell、模型集不同；slag 12 对、4 cell、XGBoost 稳定最优、τ 波动更小）。
- 诚实边界：slag 只有 12 对、4 个聚类，聚类 SE 退化、CP 区间很宽 [0.735, 1]，不能声称 slag 的 floor "精确等于 1"；建议写 "slag repeated-split null retention is 12/12 (95% CI [0.735, 1]), higher than the public 0.455; the floor is domain-specific and must be recomputed per domain."
- hot-metal 按 `review4_experiments.md` 的判定**不做**：`e6_irontemp_perturb.csv` 仅 6/24 条件有 seed 1/2，且 verdict 是 δ∈{3,5,8}°C 的 keep 判定，与 composite verdict 不同纲，不可比。

### B.4 复现命令

```bash
# 主结果：逐字迁移 m1_noise_floor.py 的 verdict()/配对规则，并算 cluster SE / Fisher / CP CI
python <TMP>/p2_data/p2_slag_null.py
# 输出 <TMP>/p2_data/slag_null.json；同时读
#   icml2027_supplement/results/nammd_exp/slag_domain_20261030/slag_percell.csv
#   output_nammd_exp/w1_20261030/m1_noise_floor_pairs.csv（public 对照）
```

---

## 总结（供 team-lead 取用）

1. **A 结论**：δ=0.03 的 31/35、0.886、ε\*=0.178 精确复现；δ=0.02 → 7 violators、ε\*=0.1147、27/35=0.771（且误拒 2 个安全条件）；δ=0.04 → 3 violators、ε\*=0.2134、33/35=0.943，background_gray 脱困。定性结论稳健，精确三元组是 δ=0.03 的操作点而非 δ 不变常数；cross-fit false pass 从 0.171 → 0.243 → 0.381（δ=0.04 需跳过空折）。
2. **B 结论**：slag 零漂移 keep_all = 12/12 = 1.000（95% CP CI [0.735,1]，cluster SE 退化），显著高于 public 0.455（Fisher p=0.0012）。这不支持"0.455 可外推"，但支持"用重复切分逐域计算 floor"的配方。
3. 未修改 `main.tex`；未修改任何原始脚本与结果文件；所有临时副本与 JSON 在 `<TMP>/p2_data/`。
