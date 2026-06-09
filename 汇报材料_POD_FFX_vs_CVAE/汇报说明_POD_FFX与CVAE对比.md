# POD+FFX 与 CVAE 公平对比实验汇报说明

## 1. 直接结论

在本次公平对比设置下，**CVAE 明显优于 POD+FFX**。

核心判断依据是：在相同数据源、相同训练/验证/测试划分、相同 64×64×64 分辨率、相同归一化方式和相同误差指标下，CVAE 在所有测试集上的平均 Relative L2 误差都低于 POD+FFX。

最重要的三类插值测试结果如下：

| 测试任务 | CVAE 平均 Relative L2 | POD+FFX 平均 Relative L2 | 结论 |
|---|---:|---:|---|
| 厚度插值 test_thickness | 10.73% | 19.32% | CVAE 更好 |
| 角度插值 test_angle | 6.23% | 20.16% | CVAE 明显更好 |
| 厚度+角度联合插值 test_both | 10.94% | 19.17% | CVAE 更好 |

一句话汇报版：

> 在本实验中，CVAE 对三维物理场的插值预测精度整体优于传统 POD+FFX 方法；尤其在角度插值任务上，CVAE 的平均 Relative L2 误差约为 6.23%，而 POD+FFX 为 20.16%，差距最明显。

对应图：

![总体误差对比](图1_总体误差对比.png)

## 2. 为什么这次对比是公平的

原始 `pod+ffx.py` 和当前 CVAE 实验设置并不完全一致。原始 POD+FFX 脚本主要存在这些差异：

- 使用的是单目标变量，例如 `density`，不是 `Effstr + density` 双通道。
- 使用原始 120×120×120 网格，而 CVAE 当前实验使用 64×64×64 降采样网格。
- 测试集划分方式不同。
- 指标输出方式不同，不能直接和 CVAE 的 CSV 一一对齐。

为了避免“苹果和梨”式比较，本次重新写了公平对比脚本 `evaluate_pod_ffx.py`，控制以下变量完全一致：

| 项目 | 本次统一设置 |
|---|---|
| 数据源 | `grid_data.h5` |
| 物理量 | `Effstr` 和 `density` 双通道 |
| 网格分辨率 | 64×64×64 |
| 训练/测试划分 | 复用 `data/split.py` 的结构化 hold-out |
| 归一化方式 | 复用 CVAE 数据集管线 `HVIGridDataset` 和 `NormStats` |
| 评价指标 | 与 `evaluate.py` 中 CVAE 指标一致 |
| 对比单位 | 按 `split + case` 一一对齐 |

因此，本次结论反映的是两种建模方法本身的差异，而不是数据分辨率、测试集划分或指标口径造成的差异。

## 3. 两个方法分别怎么做

### 3.1 CVAE 方法

CVAE 是条件变分自编码器，用来学习：

> 给定工况参数 `(thickness, angle)`，预测对应的三维物理场 `(Effstr, density)`。

当前 CVAE 的输入和输出设置为：

- 条件输入：`thickness` 和 `angle`，归一化到 `[0, 1]`。
- 输出物理场：两个通道，分别是 `Effstr` 和 `density`。
- 网格大小：64×64×64。
- 网络结构：3D CNN 编码器 + 3D CNN 解码器。
- 潜变量维度：128。
- 训练目标：加权重建误差 + KL 散度。
- 材料区域加权：材料区域误差权重更高，避免模型只学会空区域。

CVAE 的特点是：它直接学习三维空间场的局部结构和全局生成规律，并且条件参数会进入编码器和解码器，因此它适合做参数条件下的三维场预测。

### 3.2 POD+FFX 方法

POD+FFX 是传统降阶建模思路。它分成两步：

1. POD/PCA 降维：
   - 对训练集中每个物理量单独做 PCA。
   - 将高维三维场压缩成少量主成分系数。
   - 本次默认使用前 10 个主成分。

2. FFX 回归：
   - 对每个主成分系数分别建立从 `(thickness, angle)` 到主成分系数的显式回归模型。
   - 测试时先预测主成分系数，再通过 PCA inverse transform 重构三维物理场。

本次 POD+FFX 是双通道独立建模：

- `Effstr` 单独做 PCA + FFX。
- `density` 单独做 PCA + FFX。
- 最后把两个通道拼回 `(2, 64, 64, 64)` 的预测场。

POD+FFX 的优点是可解释性较好，结构简单；但它依赖有限数量主成分表达复杂三维场，并且每个主成分系数由相对简单的显式函数回归，因此面对非线性强、空间局部结构复杂的 HVI 物理场时，表达能力受限。

## 4. 数据划分与测试任务

本次复用 CVAE 原实验的结构化 hold-out 划分。

全部数据来自 `grid_data.h5`，共有 651 个工况：

- thickness：1.0 到 3.0，步长 0.1，共 21 个值。
- angle：0 到 30，共 31 个值。
- 总工况数：21 × 31 = 651。

结构化 hold-out 选择：

- hold-out thickness：1.5、2.0、2.5。
- hold-out angle：8、15、22。

划分方式如下：

| 集合 | 含义 | 工况数 |
|---|---|---:|
| train | 不含 hold-out thickness 和 hold-out angle 的训练工况 | 454 |
| val | 从训练候选集中随机抽取的验证集 | 50 |
| test_thickness | thickness 被 hold out，angle 未被 hold out | 84 |
| test_angle | angle 被 hold out，thickness 未被 hold out | 54 |
| test_both | thickness 和 angle 同时被 hold out | 9 |

这三个测试集分别对应三种能力：

- `test_thickness`：验证厚度方向插值能力。
- `test_angle`：验证角度方向插值能力。
- `test_both`：验证厚度和角度联合插值能力，难度最高。

## 5. 评价指标

本次主要看 Relative L2，因为它比 MSE 更容易跨不同物理量和不同工况比较。

计算方式可以理解为：

> Relative L2 = 预测误差的均方根 / 真实场的均方根

数值越低越好。

本次计算了四类指标：

- 全场 MSE。
- 全场 Relative L2。
- 分通道 `Effstr` Relative L2 和 `density` Relative L2。
- 材料区域 Relative L2，材料区域由真值中任一通道非零的位置确定。

所有指标都在归一化后的 64×64×64 空间中计算，和 CVAE 原评估脚本保持一致。

## 6. 主要结果

### 6.1 全场平均误差

| 集合 | CVAE Relative L2 | POD+FFX Relative L2 | POD+FFX / CVAE |
|---|---:|---:|---:|
| val | 6.42% | 21.75% | 3.39× |
| test_thickness | 10.73% | 19.32% | 1.80× |
| test_angle | 6.23% | 20.16% | 3.23× |
| test_both | 10.94% | 19.17% | 1.75× |

解释：

- CVAE 在验证集和三个测试集上都更优。
- POD+FFX 的误差大约是 CVAE 的 1.75 到 3.39 倍。
- 角度插值 `test_angle` 中差距最大，说明 CVAE 对角度变化带来的场分布变化捕捉得更好。

对应图：

![CVAE相对优势倍数](图3_CVAE相对优势倍数.png)

### 6.2 分物理量误差

| 集合 | 模型 | Effstr Relative L2 | density Relative L2 |
|---|---|---:|---:|
| test_thickness | CVAE | 12.58% | 8.74% |
| test_thickness | POD+FFX | 22.37% | 15.95% |
| test_angle | CVAE | 7.51% | 4.80% |
| test_angle | POD+FFX | 23.21% | 16.83% |
| test_both | CVAE | 12.92% | 8.74% |
| test_both | POD+FFX | 21.97% | 16.08% |

解释：

- 两个物理量上 CVAE 都更好，不是只在某一个通道上占优。
- `Effstr` 的误差普遍高于 `density`，说明有效应力场更难预测。
- POD+FFX 在 `Effstr` 上误差更高，说明传统降阶+显式回归方法对复杂应力场的表达能力不足。

对应图：

![分物理量误差对比](图2_分物理量误差对比.png)

### 6.3 POD 主成分能量保持率

本次 POD+FFX 默认使用前 10 个主成分。

| 物理量 | 前 10 个 POD/PCA 主成分累计能量 |
|---|---:|
| Effstr | 83.23% |
| density | 92.23% |

对应图：

![POD能量保持率](图4_POD能量保持率.png)

解释：

- density 的前 10 个主成分可以保留约 92.23% 能量，因此相对更容易用 POD 表达。
- Effstr 的前 10 个主成分只保留约 83.23% 能量，因此 POD 截断本身会带来较明显的信息损失。
- 这可以解释为什么 POD+FFX 在 Effstr 上误差更高。

## 7. 可视化对比图如何看

文件夹中还放了每个 split 的切片对比图：

- `comparison_test_thickness_n10.png`
- `comparison_test_angle_n10.png`
- `comparison_test_both_n10.png`
- `comparison_val_n10.png`

每张图展示代表工况的中心切片，包含：

- GT：真实仿真场。
- CVAE：CVAE 重建/预测结果。
- POD+FFX：POD+FFX 预测结果。
- 误差图：真实场与预测场的绝对误差。

这些图适合放在 PPT 中辅助说明。建议重点展示 `test_angle` 和 `test_both`：

- `test_angle` 最能体现 CVAE 相对优势，因为数值差距最大。
- `test_both` 是最难的联合插值任务，能说明模型在未见厚度和未见角度组合上的泛化能力。

示例：

![角度插值对比](comparison_test_angle_n10.png)

![双参数插值对比](comparison_test_both_n10.png)

## 8. 为什么 CVAE 更好

从方法机制上看，CVAE 更适合这个任务，原因有三点。

第一，CVAE 直接学习三维场结构。

HVI 的 `Effstr` 和 `density` 是空间分布复杂的三维场。CVAE 内部使用 3D CNN，可以学习局部空间模式，例如材料区域边界、冲击传播形态、局部高应力区域等。POD+FFX 先把三维场压成主成分系数，空间结构只能通过有限主成分间接表达。

第二，CVAE 对非线性变化表达能力更强。

厚度和角度变化对物理场的影响不是简单线性变化。CVAE 的神经网络可以学习复杂非线性映射，而 POD+FFX 中 FFX 回归虽然有显式基函数，但整体表达能力仍然受限。

第三，POD 截断带来信息损失。

本次 POD+FFX 使用前 10 个主成分。density 保留能量约 92.23%，Effstr 只保留约 83.23%。这意味着在 FFX 回归之前，Effstr 已经损失了一部分空间信息。CVAE 没有这种固定线性子空间截断限制。

## 9. 可以向老师这样汇报

建议汇报口径：

> 我们把原来的 POD+FFX 方法和现在的 CVAE 方法放在完全一致的条件下重新比较。两者都使用 `grid_data.h5`，都预测 `Effstr` 和 `density` 双通道，都使用 64³ 分辨率，并且使用同一套结构化 hold-out 测试集。结果显示，CVAE 在厚度插值、角度插值和双参数插值三类测试上都优于 POD+FFX。尤其在角度插值上，CVAE 的平均 Relative L2 误差是 6.23%，POD+FFX 是 20.16%。因此，从当前实验结果看，CVAE 更适合作为 HVI 三维物理场的快速预测模型。

如果老师问 POD+FFX 是否完全没有价值，可以这样回答：

> POD+FFX 仍然有价值，因为它结构简单、可解释性强，可以作为传统降阶模型 baseline。但对于本任务这种三维场预测问题，特别是有效应力场这种空间变化复杂的物理量，POD 截断和显式回归会限制精度。CVAE 虽然可解释性弱一些，但预测精度和插值泛化能力更好。

## 10. 文件说明

本文件夹中的主要文件：

| 文件 | 说明 |
|---|---|
| `汇报说明_POD_FFX与CVAE对比.md` | 当前中文汇报说明 |
| `图1_总体误差对比.png` | 总体 Relative L2 对比柱状图 |
| `图2_分物理量误差对比.png` | Effstr 和 density 分通道误差对比 |
| `图3_CVAE相对优势倍数.png` | POD+FFX 误差相对 CVAE 的倍数 |
| `图4_POD能量保持率.png` | POD 前 10 个主成分累计能量 |
| `comparison_test_thickness_n10.png` | 厚度插值代表工况切片图 |
| `comparison_test_angle_n10.png` | 角度插值代表工况切片图 |
| `comparison_test_both_n10.png` | 双参数插值代表工况切片图 |
| `comparison_val_n10.png` | 验证集代表工况切片图 |
| `model_comparison_summary.csv` | CVAE 与 POD+FFX 汇总表 |
| `evaluation_details.csv` | POD+FFX 逐工况明细 |
| `component_energy.csv` | POD 主成分能量保持率 |

## 11. 最终结论

最终结论非常明确：

> **CVAE 更好。**

更具体地说：

- CVAE 在所有测试任务上误差都更低。
- CVAE 对角度插值的优势最明显。
- CVAE 在 `Effstr` 和 `density` 两个物理量上都优于 POD+FFX。
- POD+FFX 的主要问题是 POD 截断损失和 FFX 回归表达能力不足。
- 如果目标是给定 thickness 和 angle 快速预测三维 HVI 物理场，当前结果支持选择 CVAE 作为主方法，POD+FFX 作为传统 baseline。
