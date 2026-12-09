# 最强隐藏参照上的细尺度速度修正

在原实测 16 条原件、64 个 20→20 窗口上，细尺度修正的三种子整窗物理 MSE 比已发布最强冻结隐藏参照低 **3.30%** [1.52%, 4.51%]。三个种子分别低 **2.94%、3.39%、3.57%**。同容量粗尺度与空间错位对照表明细尺度空间对齐有独立作用。额外有符号回测没有稳定独立收益。首帧仍退化，冻结实测权重也未能跨到四个已开封数值面板。 [三种子主表](resolution_replication/paired.csv) · [原实测完整 MSE](figures/measured_original_mse.png) · [相对 Native 修正率](figures/measured_original_gain.png)

## 首帧残差的空间与方向分解

原近全源并行头在首帧加入 6.45×10⁻⁶ 的修正能量，对真实残差的内积约 −5.38×10⁻⁸，对应 MSE 上升 6.56×10⁻⁶。同一头在第 2—4 帧的内积转正。首帧冻结强参照的物理残差中，约 84% 位于 8×8 块内。原块常量解码对这部分的增量为零。完全相同的档案发报可重算所有项，且空间均值、去均块级分量、块内分量逐窗逐帧精确相加。将第 3—20 帧的预测查询倒序，保留前两帧合法输入和冻结加回场，首帧修正改变的物理均方只有 2.27×10⁻⁹。 [分量和方向逐帧](decomposition/) · [固定权重干预](context_intervention/)

等容量改用因果局部前缀后，粗尺度首帧退化从 5.11% 降到 0.92%，整窗只比冻结点少错 0.17%，区间跨零。给细尺度因果模型增加两帧真实观测边界条件，相对零编码历史没有明确整窗价值，首帧再多错约 2.55%。所以简单更换边界条件尚未解决细尺度模型的首帧代价。 [时间读出等容量试验](context_fit/paired.csv) · [观测边界匹配试验](observed_boundary_fit/paired.csv)

## 细尺度的真实改进与独立消融

| 三种子原实测整窗比较 | 对照 MSE | 细尺度 MSE | MSE 降幅与原件区间 |
| --- | ---: | ---: | ---: |
| 冻结发布强隐藏 | 0.001077 | 0.001042 | **3.30% [1.52%, 4.51%]** |
| 同输入同容量，只允许粗尺度输出 | 0.001081 | 0.001042 | **3.69% [2.75%, 4.36%]** |
| 保能量且块内移位的细尺度输入 | 0.001071 | 0.001042 | **2.73% [2.39%, 2.93%]** |
| 去掉额外细尺度有符号回测 | 0.001042 | 0.001042 | 0.025% [−0.021%, 0.067%] |
| 保留隐藏参照但移除显式 Native 查询 | 0.001043 | 0.001042 | 0.18% [−0.07%, 0.44%] |

保持同一冻结强点，细尺度同时降低去窗均动态误差 **1.69%**、lag1 **3.12%**、lag4 **2.72%** 和末五帧误差 **3.42%**。首帧仍高 **8.44%**。实现有可复核的晚段与整窗物理收益，首步改善尚未实现。解码器允许粗分量和可独立拟合的 2 单元细分量，每个 8×8 块内细分量均值严格为零。额外能力来自接收和输出真实对齐的局部场，实验尚未证明更强历史误差表征或递推机制。 [细尺度物理效用](audit/detail_utility.csv) · [真实控制逐帧](resolution_replication/physical_leads.csv.gz)

基于隐藏参照的细尺度在原实测相对同容量严格纯历史模型少错 **32.80%**。在同一严格历史加回点上，加入当前 Native 查询使整窗误差下降 **1.60%** [0.57%, 2.57%]。保留 Native 的实际隐藏参照后，额外显式 Native 查询的单独优势并不清楚。此对照支持用 Native 生成强参照，两个参照质量不同，无法把全部差别归给细尺度头。 [严格 X-only 和同参照 Native](history_refit/paired.csv)

## 数值与外设施

原冻结实测模型迁移到四个既有数值面板后，相对其冻结混合隐藏参照整窗 MSE 高 **9.04%–12.70%**。把查询和加回场都改为面板的冻结强直接场后仍高 **9.44%–13.39%**。相对数值强点的修正能量约为 2.47×10⁻⁴ 至 2.72×10⁻⁴，近实测同域修正能量的 2.5 倍，残差内积却比原实测小。更细的读出在实测有收益，固定实测权重的细场尺度和方向没有直接迁移。 [四数值面板同窗口复放](numerical_transfer/scores/paired.csv)

用合法组外数值强参照重训可大幅回收跨介质损失。混合细尺度头在原实测仍比相同冻结强点低 **2.50%** [0.88%, 3.56%]。四个数值面板相对真实强直接点的效应为 −0.55%、+0.35%、+0.18%、+0.02%，区间均跨零。三处细尺度超过同容量混合粗尺度，尚未达到跨介质超过最强模型的证据。 [同预算重训和逐面板结果](numerical_refit/paired.csv)

在曾使用的 Poitiers 五条原件、35 个窗口上，固定实测细尺度相对冻结直接点少错 **2.64%** [−1.38%, 4.17%]，比更强的当地岭回归多错 **2.22%**。将增量查询和加回改到同一岭预测，仍未取得明确收益。缺测掩码只用于评分，实际 0.10 秒采样采用登记的模型等效 0.036 秒约定。 [Poitiers 冻结复放](facility_transfer/paired.csv)

## 复现和工作边界

三种子独立入口真实复放 **19,200** 条逐帧结果。原训练评估器在两个复验 CSV 沿用了固定比较种子标签，已按每个独立权重和训练回执纠正文档字段。没有修改任何物理分数或权重。完整 20 帧的 1500×600 图使用真实逐帧值。 [复验审计](resolution_replication/receipt.json) · [字段更正](resolution_repeat/seed_label_migration.json) · [图集](figures/)

新读出从冻结强速度场之上学习有符号物理残差。它与利用分解表示的多小波算子研究相关，与固定预测器后置修正研究共享目标；当前结果涉及简单嵌套局部网格和同容量错位试验。没有使用已有论文代码或增加采样。 [多小波算子](https://proceedings.neurips.cc/paper_files/paper/2021/hash/c9e5c2b59d98488fe1070e744041ea0e-Abstract.html) · [神经 CDE 后置修正](https://arxiv.org/abs/2512.12116)

```bash
source env.sh
python decompose.py
python context_intervention.py
python run_context.py
python run_resolution.py
python run_resolution_repeat.py
python summarize_resolution.py
python run_observed_boundary.py
python run_history_refit.py
python audit_hidden_lead_spatial.py
```

数值登记和数值监督缓存用旧强参照依赖进程在本地重建。目标存储与无标签发报包分离。

```bash
(
    source ../../../material_innovation/vorticity_balance/native_hidden_crosslead/env.sh
    export PYTHONPATH="$(realpath ../hidden_fresh_support):$PYTHONPATH"
    python prepare_boundary_transfer.py
    python prepare_boundary_numeric_source.py
)
source env.sh
python score_boundary_transfer.py
python run_numerical_refit.py
python plot_boundary.py
(
    export PYTHONPATH="$(realpath ../observation_support_transfer):$PYTHONPATH"
    python score_boundary_facility.py
)
```
