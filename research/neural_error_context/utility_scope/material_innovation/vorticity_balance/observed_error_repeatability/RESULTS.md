# 20→20 残差方向、短回测和 Native 贡献

本轮冻结真实发布强点 V、DiPred 权重、原归一化及原生四次去噪。对已有 20 帧观测和单条 Native 预测，分别检验观测内短误差重复性、训练激励范围变化所产生的第二修正方向，以及匹配模型实际使用 Native 的位置。结论来自四个已用数值受控圆柱开发面板，按原始文件及 Reynolds 组留出。12 条独立确认仍封存。

## 短误差重复性与修正效用

过去第 8、12、16 帧发出的三个四帧短回测均落在已观测窗内，其真实后缀互不重叠。在每个空间块中比较相邻误差段的定向相关。固定同一个交叉拟合宽直接预测 A 和源侧时距系数。完整窗按文件配对、两个真实时距等权。

| 正确重复性相对对照 | 较宽激励端点 | 较宽激励中段 | 原激励中段 | 原激励端点 |
|---|---:|---:|---:|---:|
| 源侧时距系数 | −0.38% | +0.16% | −0.20% | −0.50% |
| 匹配回测功率 | +0.014% | +0.075% | −0.022% | −0.121% |
| 相同功率的局部符号翻转 | −0.026% | +0.080% | +0.001% | −0.180% |
| 保留方向但段内错两帧 | +0.053% | +0.0003% | +0.019% | −0.025% |

相对功率的四个文件区间均跨零。跨出时距幅值信息后，没有达到本轮要求的可复核独立收益。时距对照自身在较宽激励中段和端点分别低于 V 4.00% 和 3.01%，所以相对 V 的表观改善不能归因于误差重复性。 [匹配配对](score/paired.csv) · [逐帧数据](probe/physical_leads.csv.gz) · [每块效用原值](probe/directional_blocks.csv.gz)

## 训练激励覆盖提供的第二方向

从相同窗数、同组覆盖下分别训练的宽／窄预测 A 与 N 取差。去除沿 A−V 的分量，在共同可用的每个四帧 8×8 块内，令其能量和不同种子产生的第二方向、严格历史产生的第二方向相同。验证窗仍按同样外折。三种子评分中，真实未来辅助系数给出的宽窄方向相对种子方向的完整 MSE 降幅为 **1.38%–2.47%**，四面板的原件与 Reynolds 组区间均在零以上。相对纯历史产生的方向，只有较宽激励中段的两类区间均在零以上（1.73%，文件区间 [0.34%, 2.53%]）。

进一步用整 20 帧一个局部系数，将均值和动态分开。真实未来辅助的宽窄方向相对只有 A−V 的动态轴，去窗均误差低 **6.61%–7.69%**。相对匹配种子动态方向低 **1.62%–2.86%**。较宽中段的文件区间跨零，其余三个文件区间在零以上。相同方向使用只从训练原件拟合的时距系数后，额外整窗效应（相对时距对照）为 **−0.13% 至 +0.12%**。去窗均误差也没有稳定改善。方向中确有超出均场的可用分量，当前合法输入读出没有恢复实际需要的符号和幅值。

作为竞争参照，同一源训练端拟合的历史第二方向，相对 V 在较宽端点、较宽中段、原激励中段分别降低 **4.16%、4.60%、1.64%**，原激励端点为 **+0.08%** 且区间跨零。这一实证参照加入后，神经头需要超出两种方向都使用源系数的结果。 [实际源系数比较](directions/score/42_7_109/paired.csv) · [真值隔离比较](directions/score/42_7_109/future_only_paired.csv) · [去窗均隔离](direction_split/score/truth_only_paired.csv)

与只改随机初始化的模型分歧和深度集成工作，问题的交集是同输入上比较多个预测。此处人为匹配两个训练覆盖、分离正确物理速度的方向、并用等能量种子差作为对照。其他任务中分歧与风险之间的关系未作为此次物理修正成立的依据。 [分歧与泛化](https://proceedings.mlr.press/v202/lee23o.html) · [Deep Ensembles 原始工作](https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html)

## 两种神经纠正的实际物理结果

第一个模型将激励覆盖变化作为输入，以局部时间注意力读取短回测并自由输出速度增量。第二个模型用共享方向编码器在观测窗内拟合有符号局部坐标，推理用同一状态和实时查询，一并保留完全自由的输出路径。四个比较臂分别共享各自参数数量（27,666 和 1,418）、原件、优化步、窗口采样、目标和尺度。两个模型首次种子 42，均在第 2 步核对状态内部梯度，以全 20 帧真实速度 MSE 训练。

| 模型与参照，480 步 | 较宽激励中段 | 原激励中段 | 原激励端点 |
|---|---:|---:|---:|
| 激励自由读出对发布 V | +2.23% [−2.69%, 7.45%] | −5.43% | −7.98% |
| 激励自由读出对相同方向仅回测功率 | −0.26% | −0.55% | −0.92% |
| 坐标算子对发布 V | +2.51% [0.21%, 5.08%] | −1.39% | −2.36% |
| 坐标算子对同容量去掉坐标 | +0.04% | −0.17% | −0.21% |
| 坐标算子对源侧历史第二方向 | −2.31% | −3.14% | −2.50% |

坐标候选在较宽激励端点对 V 低 2.45%，仍分别输给源侧历史第二方向和同信息匹配控制中的部分模型。直接控制和符号错位控制没有显示真实方向的独立效果。对激励自由读出的实际增量以同权重复算，480 步比 160 步在训练窗上的两个时距均继续改善，原端点两时距则均退化。480 步的原端点，在保持实际增量能量的条件下，仅用未来真值翻转符号，MSE 相对 V 低 7.67%；固定模型方向只用真值调整非负幅值时低 9.11%。从源原件拟合一个时距标量则由高 7.98% 变为高 8.35%。这将问题定位到跨原件同时辨识修正方向与强度，增加更新或源端统一调幅不足以解决。所有真值干预只在相应的离线文件中。 [激励头比较](neural_score/42/paired.csv) · [坐标算子比较](operator_score/42/paired.csv) · [训练与留出对齐](checkpoint_audit/summary.csv) · [符号和幅值隔离](checkpoint_audit/score/truth_only_paired.csv)

## 发布底座与显式 Native 查询的独立贡献

用宽覆盖的实际采样顺序和模型容量重训两个参照。一个保留 Native-aware 发布底座 V，只将新增直接头的显式 Native 查询换成严格纯历史。另一个连 V 一起换成实际严格历史，推理完全不需要 DiPred。三个种子、同一真实目标和 480 步结果如下。

| 完整宽直接头相对参照 | 较宽激励端点 | 较宽激励中段 | 原激励中段 | 原激励端点 |
|---|---:|---:|---:|---:|
| 同 V、只替换显式 Native 查询 | +0.42% [−0.32%, 1.23%] | **+1.57%** [1.22%, 1.94%] | **+3.80%** [1.76%, 6.03%] | −0.58% [−2.48%, 1.19%] |
| 真零 Native 重训 | +3.74% [−0.09%, 7.38%] | **+5.68%** [3.70%, 8.30%] | **+4.10%** [2.57%, 5.70%] | **+6.13%** [4.02%, 8.26%] |

较宽激励与原激励中段的显式 Native 增益包括去窗均动态 **1.66%、3.64%**，lag1 误差下降 **0.91%、5.20%**，lag4 下降 **1.40%、3.49%**。这些原件和组区间均在零以上。在原端点，保留 V 作为底座有益，但新增显式查询没有独立收益。完整宽直接头相对 V 在原端点仍高 11.42%。这说明主干在有用的时段确实提供新头可用的条件，尚未验证把这种条件转化成优于发布 V 的可迁移误差隐状态。 [Native 匹配重训](native_score/42_7_109/paired.csv) · [原端点曲线](native_score/42_7_109/original_endpoints_1_mse.png) · [中段逐帧数据](native_score/42_7_109/curves.csv)

补齐窄激励真零 Native 读出后完成三种子四臂交互。按同一真零窄覆盖误差归一化，较宽激励中段的激励覆盖收益在 Native-aware 路径额外增加 **3.45 个百分点**，原件区间 [0.62, 6.08]、Reynolds 组区间 [0.82, 5.33]。较宽激励端点为 +3.20 点，其组区间跨零。原激励端点与中段的两类区间均跨零。所有拟合共记录 47,520 次更新，新增主干去噪只来自在线核验和首次失败。 [四臂误差](coverage_native_factorial/score/paired.csv) · [配对交互](coverage_native_factorial/score/interaction.csv)

## 复现与数据

```bash
source env.sh
python probe_repeatability.py
python score_repeatability.py
for seed in 42 7 109; do python coverage_directions.py --seed "$seed"; done
python score_coverage_directions.py --seeds 42 7 109
python conditional_exposure.py --seed 42
python score_conditional_exposure.py --seeds 42
for seed in 42 7 109; do python dynamic_direction_split.py --seed "$seed"; done
python score_dynamic_direction_split.py
python checkpoint_direction_audit.py
python score_checkpoint_direction_audit.py
python support_coordinate_operator.py --seed 42
python score_support_coordinate.py --seeds 42
for seed in 42 7 109; do python native_contribution.py --seed "$seed"; done
python score_native_contribution.py --seeds 42 7 109
for seed in 42 7 109; do python coverage_native_factorial.py --seed "$seed"; done
python score_coverage_native_interaction.py
python issue_observed_coordinates.py observed.npy predicted.npy --model operator --seed 42 --fold 0 --rate 2
python issue_observed_coordinates.py --audit
```

独立入口使用 `[2,20,32,64]` 的物理速度 NumPy 数组。两个代表时距核验中，检验两个新头共用每窗一次冻结原生四步，成功共 8 步。缓存与在线输出的最大物理 RMS 差为 6.72×10⁻⁶ m/s，额外读出约 87–101 ms，底座约 1.45–2.54 秒而后者含首窗启动。首次在线将两个输出签名作为同一接口，失败前运行一次原生 4 步。已修正派发并保留失败日志。所有上游训练只复用先签发后配对真值的缓存。20 帧曲线使用全部真实帧值，MSE 和相对 Native 修正率图均为 1500×600。 [实际发行](online.json) · [线上计时](online.csv) · [曲线与原始作图值](operator_score/42/) · [首次失败](online_dispatch_rejected.log)
