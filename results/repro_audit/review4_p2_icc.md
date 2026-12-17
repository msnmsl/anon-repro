# Review4 P2 —— ICC 负值截断/上界饱和敏感性核查（严复核）

**范围声明**：全程只读原稿与补充包；**未修改 `paper_icml2027/main.tex`、未修改 `e1_real.py`、未修改 `e1_real.csv`**。不截断版用临时副本跑完即删。所有数值均由 `python`（numpy 2.1.3 / pandas 2.2.3 / scipy 1.15.3）从九份原始数据实算，未抄估计值。

---

## 1. 实现与数据确认

`icml2027_supplement/code/theory_p1p3/e1_real.py` L43–65：

```python
var_b = np.maximum((ms_b - ms_w) / max(n0, 1e-12), 0.0)   # L63：负估计截 0
icc   = var_b / (var_b + ms_w + 1e-12)                     # L64：方差比 → 上界自然趋 1
```

- **下界截断**是显式代码：`(MS_b − MS_w)/n0 < 0` 时置 0。
- **上界饱和 1 不是显式 clip**：`ms_w → 0`（组内完全同质）时 `icc → var_b/(var_b+1e-12) ≈ 1 − 1e-12/var_b`。实测九个 dataset 的 `ms_w` 中位数在 slag/airfoil/concrete/energy/wine_red 上为 `1e-30 ~ 1e-35` 量级，故 ICC 逼近 1 是方差比边界，不是人为封顶。
- `e1_real.csv` 九行确有 `icc_mean` 与 `icc_median` 两列；脚本只对 `icc_mean` 算 `DEFF`/`predicted_size`（L98–99），`icc_median` 只是被记录、未用于 headline。

**复算校验**：按 L45–63 逐维重算，`icc_mean`/`icc_median` 与 CSV 九行逐项一致（最大差 `2.8e-17`）；按 L68–81 重算 `predicted_size` 与 CSV 一致；`Spearman(pred, obs)=0.8992`、`Pearson=0.7621` 与正文 L131 的 0.899/0.762 对上。数据链无问题。

---

## 2. 就地敏感性：两种 ICC 口径（mean / median）

正文公式 `DEFF = 1+(k_eff−1)·ρ`、`c_bias=(n_arm−DEFF)/(n_arm−1)`、`n_arm=0.5N`（`e1_real.py` L68–81）。把 `icc_median` 代入同一公式，得到四种口径的 DEFF 与 predicted size（全量数值见 `review4_p2_icc_full.csv`）：

| dataset | k_eff | DEFF mean(截断,基准) | DEFF median(截断) | DEFF mean(不截断) | DEFF median(不截断) |
|---|---:|---:|---:|---:|---:|
| slag | 17.05 | 14.371 | 17.045 | 14.269 | 17.045 |
| iron | 6.00 | 1.891 | 1.680 | 1.822 | 1.680 |
| airfoil | 14.18 | 12.004 | 14.179 | 12.004 | 14.179 |
| concrete | 2.41 | 2.231 | 2.407 | 2.217 | 2.407 |
| energy | 64.00 | 42.486 | 64.000 | 42.153 | 64.000 |
| realestate | 34.50 | 6.468 | 1.838 | 6.468 | 1.838 |
| wine_red | 1.18 | 1.177 | 1.177 | 1.177 | 1.177 |
| diabetes | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 |
| yacht | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 |

**DEFF ordering（降序）**：

- mean（基准/不截断，两者完全相同）：`energy > slag > airfoil > realestate > concrete > iron > wine_red > diabetes = yacht`
- median（截断/不截断，两者完全相同）：`energy > slag > airfoil > concrete > realestate > iron > wine_red > diabetes = yacht`

唯一差别是 **realestate 与 concrete 在第 4/5 位互换**（相邻一位）。`Spearman(DEFF_mean, DEFF_median)=+0.9832`（p=2.0e−6）；`Spearman(pred_mean, pred_median)=+0.9832`。前三名（energy/slag/airfoil）、末四名（iron/wine_red/diabetes/yacht）、以及"六组 inflated 远大于两个零对照"的核心格局全部不变。

**对观测 size 的 ordering（headline）**：

| 口径 | Spearman(pred, obs) 九行 | Spearman 七行(去零对照) | Pearson 九行 |
|---|---:|---:|---:|
| icc_mean 截断（基准，正文） | **0.8992** (p=9.7e−4) | **0.8469** (p=0.0162) | 0.7621 |
| icc_median 截断 | 0.9160 (p=5.2e−4) | 0.8829 (p=8.5e−3) | 0.7497 |
| icc_mean 不截断 | **0.8992** (p=9.7e−4) | **0.8469** (p=0.0162) | 0.7575 |
| icc_median 不截断 | 0.9160 (p=5.2e−4) | 0.8829 (p=8.5e−3) | 0.7497 |

基准口径精确复现正文的 **0.899 / 0.847**；换 median 后相关系数**不降反升**（0.899→0.916，0.847→0.883），取负截断后**数值几乎不动**（0.899→0.899、0.847→0.847）。四口径的 Spearman 全部落在 `[0.847, 0.916]`，方向一致。注：此处只重算 Spearman，未重做正文的 dataset-level bootstrap（`p_boot=0.050`、CI `[-0.067,1.000]`）；"borderline" 的定性边界按正文保留，尤其七行 median 的 0.883 仍不应仅凭渐近 p=0.0085 升格为显著。

---

## 3. 不截断版：临时副本重跑

临时副本仅把 L63 改为 `var_b = (ms_b - ms_w)/max(n0, 1e-12)`，输出改临时文件名，跑完删除。结果与第 2 节 "不截断" 列逐位一致；脚本自报 `Spearman(pred, obs) = 0.899 (p=0.001)`，与基准 0.899 相同。

**原始（未截断）`var_b < 0` 的维度数**：

| dataset | 负 var_b 维度 / 总维度 | 占比 | icc_mean 截断→不截断 | DEFF 截断→不截断 |
|---|---:|---:|---:|---:|
| slag | 1 / 6 | 16.7% | 0.83333 → 0.82697 | 14.371 → 14.269 |
| iron | 110 / 512 | 21.5% | 0.17822 → 0.16438 | 1.891 → 1.822 |
| airfoil | 0 / 5 | 0% | 0.83495 → 0.83495 | 12.004 → 12.004 |
| concrete | 1 / 8 | 12.5% | 0.87500 → 0.86534 | 2.231 → 2.217 |
| energy | 3 / 9 | 33.3% | 0.65851 → 0.65322 | 42.486 → 42.153 |
| realestate | 0 / 7 | 0% | 0.16322 → 0.16322 | 6.468 → 6.468 |
| wine_red | 0 / 11 | 0% | ≈1 → ≈1 | 1.177 → 1.177 |
| diabetes | 0 / 10 | 0% | 0 → 0（未计算） | 1 → 1 |
| yacht | 0 / 6 | 0% | 0 → 0（未计算） | 1 → 1 |

**对 team-lead 假设的一处更正**：负 `var_b` **并非只出现在零对照**，而是出现在 slag/iron/concrete/energy 这些 N>G 的 grouped 数据上；相反，diabetes/yacht 因 `N==G`（`k_eff=1`），`icc_per_dim` 在 L48–49 直接返回零向量、根本没算方差分量，且 `DEFF ≡ 1` 与 ρ 无关——所以截断在这两行**本来就是 no-op**，与 team-lead 预期的机制不同，但"截断不影响这两行 DEFF"的结论仍成立。

**影响量级**：负维只使 `icc_mean` 下降 0.005–0.014，`DEFF` 下降 ≤3.7%（iron 最大）；`Spearman(DEFF_mean截断, DEFF_mean不截断)=+1.0000`，排序逐位相同。`icc_median` 在四种口径下全部相同——负维从未落在中位数位置。九行 DEFF 全部 ≥1，**没有出现 DEFF<1**。

---

## 4. 理论论证（可入 rebuttal）

1. **ICC 按定义非负**。单因素随机效应模型 `X_ij = μ + a_i + ε_ij`，`a_i~N(0,σ²_b)`、`ε_ij~N(0,σ²_w)`，`ρ = σ²_b/(σ²_b+σ²_w) ≥ 0`；矩估计 `(MS_b−MS_w)/n0` 的期望为 `σ²_b ≥ 0`，但单次抽样可实现为负（真 ρ≈0 或 G 小时尤甚）。负方差估计落在参数空间之外，不是有效 ICC 值。
2. **截 0 是标准边界解，不是为结论挑参数**。在约束 `σ²_b ≥ 0` 下的 MLE/ANOVA 惯例就是把越界的矩估计压到边界 0（R `psych::ICC`、Stata `loneway`、混合模型边界拟合同此）。本文用 mean-difference DEFF 公式，负 ρ 会让 `DEFF<1`，等于宣称"分组切分比 iid 更精确"，与方差分解矛盾、无统计意义；截 0 恢复了 `DEFF ≥ 1`。
3. **上界饱和同样是边界而非 clip**。`ρ→1` 对应组内方差趋 0（完美组间分离），是合法边界；wine_red 的 `icc_mean = icc_median = 0.999999999999` 且 `k_eff=1.18`，故 `DEFF=1.177`，饱和对 headline 量级几乎无贡献。slag/airfoil/concrete/energy 的 median 饱和会抬高 median 口径 DEFF，但第 2 节显示 ordering 反而略强。
4. **实证闭环**：截 0 与不截断的 DEFF ordering Spearman=1.0000；mean 与 median 口径 Spearman=0.9832（仅相邻一位互换）；对观测 size 的 headline 在四口径下为 0.847–0.916。故 **"ordering 对 ICC 估计口径不敏感"** 成立，次要条所需的 sensitivity check 已由现成数据闭环。

---

## 5. 紧凑表（可直接插入正文/附录）

Markdown：

| 口径 | 九行 DEFF（slag, iron, airfoil, concrete, energy, realestate, wine_red, diabetes, yacht） | Spearman(pred,obs) 9 / 7 行 | 与基准 DEFF ordering 的 ρ | 结论 |
|---|---|---|---:|---|
| mean + 截断（正文基准） | 14.37, 1.89, 12.00, 2.23, 42.49, 6.47, 1.18, 1.00, 1.00 | 0.899 / 0.847 | 1.000 | 基准 |
| median + 截断 | 17.05, 1.68, 14.18, 2.41, 64.00, 1.84, 1.18, 1.00, 1.00 | 0.916 / 0.883 | 0.983 | 仅 realestate↔concrete 互换；结论不变 |
| mean + 不截断 | 14.27, 1.82, 12.00, 2.22, 42.15, 6.47, 1.18, 1.00, 1.00 | 0.899 / 0.847 | 1.000 | 逐位相同；结论不变 |
| median + 不截断 | 17.05, 1.68, 14.18, 2.41, 64.00, 1.84, 1.18, 1.00, 1.00 | 0.916 / 0.883 | 0.983 | 同 median+截断；结论不变 |

LaTeX（`booktabs`，可直接贴附录）：

```latex
\begin{table}[t]
\centering\small
\caption{ICC estimator sensitivity: nine grouped benchmarks. ``Trunc'' sets
$\hat\sigma^2_b=\max((MS_b-MS_w)/n_0,0)$ as in the main text; ``no trunc'' uses the
raw moment estimate; ``median'' replaces the per-dimension mean ICC by its median.
Spearman is against the observed Type-I size (cell b); the 7-row column excludes the
two zero-controls (diabetes, yacht).}
\begin{tabular}{lcccc}
\toprule
ICC estimator & $\rho$ (9 rows) & $\rho$ (7 rows) & $\rho$(DEFF vs baseline) & ordering \\
\midrule
mean, trunc (baseline)   & 0.899 & 0.847 & 1.000 & baseline \\
median, trunc            & 0.916 & 0.883 & 0.983 & one adjacent swap \\
mean, no trunc           & 0.899 & 0.847 & 1.000 & identical \\
median, no trunc         & 0.916 & 0.883 & 0.983 & one adjacent swap \\
\bottomrule
\end{tabular}
\end{table}
```

---

## 6. 判定

- **ordering 是否对 ICC 估计敏感？——不敏感（通过）**。mean/median、截断/不截断四种口径下，对观测 size 的 Spearman 全在 `0.847–0.916`；DEFF ordering 与基准的相关为 `1.000 / 0.983 / 1.000 / 0.983`，只发生 realestate↔concrete 一次相邻互换，核心格局（energy>slag>airfoil ≫ 零对照）不变。
- **副作用提示**：median 口径的 Spearman 略高（0.916/0.883），若写进正文应表述为"robust and if anything slightly stronger"，不要反过来暗示基准被高估。
- **保留的 caveat**：`p_boot=0.050` 的 borderline 性质未在本检查中重估；七行 0.883 的渐近 p=0.0085 仍不足以推翻正文对"directionally consistent but borderline"的保守措辞。

---

## 7. 可复现命令

环境：`python`（numpy 2.1.3 / pandas 2.2.3 / scipy 1.15.3）。因补充包 `_paths.P` 默认指向补充包根，而九份数据/观测 CSV 位于项目根，需显式设 `SUPP_ROOT`。

```bash
# (a) 基准：原脚本原样重跑（会重写 supplement/results/e1_real.csv，若不想覆盖可先备份）
cd code/theory_p1p3
SUPP_ROOT=<project-root> python e1_real.py
# 期望末行：Spearman(pred, obs) = 0.899 (p=0.001); Pearson = 0.762

# (b) 本检查全部数值：四口径 DEFF/pred、Spearman、负 var_b 诊断
cd <project-root>
SUPP_ROOT=<project-root> python <project-root>/review4_p2_icc_analysis.py
# 输出全量九行表 → <project-root>/review4_p2_icc_full.csv

# (c) 不截断版临时副本（跑完即删，原始 e1_real.py 不受影响）
cd code/theory_p1p3
python -c "import io; s=io.open('e1_real.py',encoding='utf-8').read(); s=s.replace('var_b = np.maximum((ms_b - ms_w) / max(n0, 1e-12), 0.0)','var_b = (ms_b - ms_w) / max(n0, 1e-12)').replace('e1_real.csv','e1_real_notrunc_TEMP.csv').replace('e1_real.png','e1_real_notrunc_TEMP.png'); io.open('e1_real_notrunc_TEMP.py','w',encoding='utf-8').write(s)"
SUPP_ROOT=<project-root> python e1_real_notrunc_TEMP.py
rm -f e1_real_notrunc_TEMP.py results/e1_real_notrunc_TEMP.csv results/e1_real_notrunc_TEMP.png
```

**产出文件**：`<project-root>/review4_p2_icc.md`（本文件）、`review4_p2_icc_analysis.py`、`review4_p2_icc_full.csv`。**未触碰 `main.tex`**。
