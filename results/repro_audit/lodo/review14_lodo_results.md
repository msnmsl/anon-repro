# Review-14 结果：LODO 域外验证 + 传播参数不确定性

> 洗澄明（data-engineer）｜纯重分析，未重训任何模型，未改 `main.tex`。
> 脚本：`icml2027_supplement/results/repro_audit/lodo/lodo_recipe.py`
> 全部数值/逐 cell CI：`.../lodo/results.json`、`lodo_cells.csv`、`lodo_bootstrap_cells.csv`、`lodo_by_dataset.csv`

## 0. 实测耗时（主理人要求先测）
端到端 **7.3 s**（原 expansion4 sweep 为 1853 s ≈ 31 min）。verdict 重建 0.43 s，LODO 拟合/预测 <0.1 s，bootstrap 3 个 scope × B=5000 约 6 s。**确认是重分析，几分钟内完成。**

## 1. 复现校验（关键前提）
严格照 `m1_noise_floor_verdict_source.py:37-122` 重建：σ_n(n) = cell 内 3 sub-seed 的 MAE SD 按 n 档 pooled RMS ÷ c4(0.8862)；d12 = 3 seed 平均 MAE 排序后第 2−第 1；p_band = 3 个 band 两两相差≤1 的比例；p_best=Φ(d12/(√2σ_n))，p_τ=2Φ(0.1/(√2σ_τ,n))−1，p_joint = 三者乘积。
在原 3 集上逐 cell 与 shipped `m1_noise_floor_cells.csv` 对比，**d12/σ_n/σ_τ/p_best/p_band/p_tau/p_joint 全部 max|diff| = 0**，pooled = **0.4315**（原稿 0.430/0.431），实测 0.4545。复现无误。

LODO 设计：留出集不参与任何参数拟合。σ 按其余 6 集同 n 档 pooled RMS；**band 通道**用其余集拟合线性概率模型 p_band ~ a + b·(d12/σ_n)（并给常数率版作稳健性）；τ 通道解析、无需拟合。

## 2. 样本内 vs LODO（实测保留率 keep_all）
7 集样本内：**预测 0.3659，实测 0.5200（差 −0.154）**；原 3 集样本内 0.4315 vs 0.4545（差 −0.023）。注意：扩展到 7 集后样本内本身就低估 0.154，LODO 误差须在此基线上解读。

### LODO 逐集表（7 集，LPM band 校准）
| 留出集 | 预测 | 实测 | 差(预测−实测) | 绝对误差 | 对数 |
|---|---|---|---|---|---|
| concrete | 0.351 | 0.583 | −0.233 | 0.233 | 12 |
| airfoil | 0.478 | 0.667 | −0.188 | 0.188 | 12 |
| diabetes | 0.213 | 0.000 | +0.213 | 0.213 | 9 |
| energy | 0.306 | 0.833 | −0.528 | 0.528 | 12 |
| realestate | 0.243 | 0.111 | +0.132 | 0.132 | 9 |
| wine_red | 0.411 | 0.500 | −0.089 | 0.089 | 12 |
| yacht | 0.367 | 0.778 | −0.410 | 0.410 | 9 |

**MAE = 0.256**（bootstrap over 7 集 CI [0.159, 0.370]），**偏差 = −0.158（系统性低估）**。常数 band 版 MAE = 0.277，结论不变。原 3 集 LODO MAE = 0.214（CI [0.136,0.320]，偏差 ≈0）；5 分歧集 LODO MAE = 0.188（CI [0.132,0.245]）。

**判定**：LODO 误差（0.256）大于样本内差（0.154）约 1.7 倍，**同一量级但更大且系统性低估**。recipe **没有可靠的域外预测力**——它能复现"零漂移噪声下限"的量级，但跨集转移时把保留率压低。

## 3. 传播参数不确定性（B=5000，3 sub-seed 有放回重抽）
恒等重抽验证：重算 p_joint 与点估计 max|diff| = 0（确认重算逻辑正确）。3 样本 SD 重抽存在 √(2/3) 向下偏，故同时报 naive 与偏差校正（σ×√(3/2)）两版。

| scope | 点估计 | 实测 | naive 95% CI | 校正 95% CI | 是否覆盖实测 |
|---|---|---|---|---|---|
| 全 7 集 | 0.366 | 0.520 | [0.385, 0.512] | [0.332, 0.454] | **否** |
| 原 3 集 | 0.432 | 0.455 | [0.436, 0.610] | [0.376, 0.561] | **是** |
| 5 分歧集 | 0.330 | 0.407 | [0.344, 0.475] | [0.295, 0.424] | 是 |

**关键诚实判定（与预期相反，如实报告）**：
- **原稿 scope（3 集）**：CI **覆盖**观察值 → 原稿"样本内吻合"（0.431 vs 0.455）**完全落在 3-subseed 参数不确定性内**，因此该吻合可能只是"参数噪声下的必然"，**不能当作 recipe 结构正确性的独立证据**。
- **扩展 7 集 scope**：CI **不覆盖**观察值（0.520 高于上界）→ 7 集上的系统性低估**不能**用 sub-seed 噪声解释，是真实的域异质性。
- 逐 cell：25 个 cell 中 naive CI 仅覆盖 5/25（20%）、校正后 4/25（16%）。但 cell 观察值仅 3 对（0/⅓/⅔/1），本身极噪，低覆盖率部分是观测噪声所致，勿过度解读。

## 4. 诚实边界
**4.1 energy/yacht 是否污染参数拟合**：它们确是 LODO 误差最大两集（0.528、0.410），且一模型碾压。但**没有污染对其余集的参数拟合**：把训练池从 6 集缩到 4 集后，5 个分歧集中有 4 个的预测反而更差（concrete 误差 0.233→0.277、airfoil 0.188→0.243、wine_red 0.089→0.138），仅 diabetes/realestate 略好。"5 集版 MAE 更低（0.188 vs 0.256）"来自**剔除了 recipe 最失败的两集**，而非去污染。即使用 5 集训练去预测 energy/yacht，预测仍为 0.301/0.336 vs 实测 0.833/0.778——失败是域本身使然。

**4.2 样本量**：仅 7 个顶层集、每折训练 6 集、25 个 cell。LODO MAE 的 bootstrap CI 宽达 [0.159, 0.370]。结论强度只能到"在这 7 集上 recipe 域外预测呈系统性低估、量级与样本内相当但更大"；**不能**外推为对更广数据集总体的精度承诺。这是可行性检查（feasibility check），非验证性研究。

## 5. 可入稿英文
**LODO（域外验证）**：
> Leave-one-dataset-out validation indicates that the noise-floor recipe does not transfer reliably across domains. Re-fitting the recipe on the remaining six datasets and predicting each held-out dataset yields a mean absolute error of 0.256 in the composite keep rate (0.188 when restricted to the five datasets with genuine ranking disagreement), against an in-sample discrepancy of 0.154. The errors are of the same order of magnitude as the in-sample fit but systematically negative (bias −0.158), indicating consistent under-prediction rather than chance-level calibration. We therefore treat the recipe as a characterization of the zero-drift noise floor within a domain, not as a calibrated out-of-domain predictor.

**参数不确定性（诚实边界）**：
> Propagating sub-seed estimation noise by resampling the three sub-seeds per cell (B = 5,000) and recomputing σ_n, σ_τ,d12 and p_band gives a 95% interval of [0.385, 0.512] for the pooled predicted keep rate on seven datasets, which does not cover the observed 0.520; on the original three-dataset scope, however, the interval [0.436, 0.610] does cover the observed 0.455. The reported in-sample agreement is thus compatible with parameter uncertainty and should not be read as independent evidence for the recipe. Moreover, with only seven top-level datasets (six per LODO fold), this exercise is a feasibility check rather than a definitive out-of-domain validation.
