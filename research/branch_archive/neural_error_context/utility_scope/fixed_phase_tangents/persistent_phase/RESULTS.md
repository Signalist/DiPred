# 持续读取位移状态与回测误差跨任务迁移

在原八维相位空间和源组两段校准岭上，用同容量网络比较持续读取观测位移、仅以位移初始化、持续读取空间错位的位移和无位移状态。随后用同一个像素位移做可解释的两项对照，分别预测另一个已观测的辅助短回测，及真正发报后的未来 20 帧。 [持续读取协议](PROTOCOL.md) · [两项物理任务协议](TRANSFER_PROTOCOL.md)

## 哪里恢复了位移的影响

下表是三种子、180 步主检查点的全 20 帧物理 MSE 降幅。原件等权，正值表示误差降低。

| 持续有符号位移相对参照 | 原实测 | 扩展实测 | 旧 Poitiers |
| --- | ---: | ---: | ---: |
| 源组两段校准岭 | +0.595% | −0.298% | +0.200% |
| 提前量相位读出 | −0.105% | −0.511% | −0.436% |
| 同容量仅初始化 | −0.027% | +0.036% | +0.030% |
| 同容量无位移 | −0.021% | +0.035% | +0.040% |
| 同容量空间错位 | −0.019% | +0.033% | +0.030% |

旧 Poitiers 持续有符号头相对无位移的组区间为 [0.006%, 0.070%]，相对实际提前量相位的组区间为 [−1.490%, 0.238%]。原实测和旧 Poitiers 相对提前量读出的首帧分别多错 2.17% 与 1.70%。保留各组短、长训练与领先的提前量参照。持续有符号岭回归在三个面板均落后提前量读出，差值为 0.71%、0.67%、1.63%。 [原实测](results/comparison/measured_original/paired.csv) · [扩展](results/comparison/measured_expanded/paired.csv) · [旧 Poitiers](results/comparison/poitiers/paired.csv)

固定权重清除位移证据，仅初始化组在第 20 帧的输出改变量占学习修正 RMS 的 0.69%、0.17%、0.16%。持续读取组相应为 **6.33%、2.87%、3.23%**。绝对 RMS 和空间错位干预也保留。持续访问恢复了可测的前向依赖，实际收益相对无位移头仅约 0.04% 或更小，仍无法超过简单的实际相位参照。 [第 20 帧与完整轨迹](results/comparison/poitiers/support_rms.csv) · [完整 20 帧物理 MSE](results/figures/poitiers_rate2_mse.png) · [相对 Native](results/figures/poitiers_rate2_correction.png)

## 观测短回测与真正未来分开评价

预测最后四个已观测目标，仅用第 8、12 帧截点之后各四个已观测目标估计的位移。实际发报后的预测才允许使用第 16 帧截点之后的位移估计。改变最后四个真实观测，不改变前两次估计。两个任务各自从源折拟合单一收缩系数，留出数据没有决定系数。

| 源组校准的有符号位移 | 原实测 | 扩展实测 | 旧 Poitiers |
| --- | ---: | ---: | ---: |
| 观测末四帧，辅助预测 MSE | +4.189% | +3.916% | +2.658% |
| 实际未来 20 帧，校准岭 MSE | +0.028% | −0.207% | +0.489% |

短回测与错位对照的配对优势分别为 4.16%、3.92%、2.66%，原件组区间均在零上。未来三个组区间均跨零。原实测与扩展的首帧分别多错 3.61% 与 4.49%。旧设施只有五条原件，整窗 +0.489% 的区间为 [−0.456%, 1.008%]。这批观测窗口的同一个辅助任务能重复识别位移，迁移到实际发报场时效用明显缩小。 [原实测](transfer/comparison/measured_original/paired.csv) · [扩展](transfer/comparison/measured_expanded/paired.csv) · [旧 Poitiers](transfer/comparison/poitiers/paired.csv) · [两项任务的逐帧曲线](transfer/figures/short_to_future.png)

## 统一全场预算后的方向上限

把有符号位移提供的单一方向延展至与上一轮八维相位真值诊断相同的逐帧全场 RMS 上限，允许真实未来逐帧选符号及幅值。在原实测、扩展实测、旧 Poitiers，离线降幅分别为 **1.22%、1.58%、2.76%**，对应八维对齐空间为 **6.15%、6.37%、8.05%**。同全场预算的空间错位方向给出 **1.26%、1.14%、1.91%**。因此仅依靠该观测估计方向的幅值校准，可回收的空间仍有限。所有真值系数仅用于分析，对旧 Poitiers 的目标打分沿用已锁点的掩码内积。 [同预算离线上限](transfer/ray_budget/paired.csv) · [全场统一预算参照](../RESULTS.md)

## 用同一实际未来时距定位差异

用同样的早期观测位移和源组系数，对真实未来首四帧同时评估辅助预测和已发强预测。两者每窗每帧使用一样的全场修正 RMS。相对各自冻结点，校正辅助器的误差分别降低 **0.85%、0.86%、1.48%**，校正已发强场的变化分别为 **−1.44%、−0.57%、+0.68%**。对相同原件，辅助侧相对降幅减去已发侧的差分别为 **2.29 [1.00, 3.80]**、**1.44 [0.52, 2.08]**、**0.80 [−0.50, 3.35]** 个百分点。该配对固定了目标帧、估计位移和增量范数。两套预测器的相位方向与自身剩余误差仍会改变。可以确认两个同设施开发面板上的差异在相同提前量依然出现。 [实际风险](same_horizon/paired.csv) · [原件配对差](same_horizon/assessment/paired_gap.csv) · [协议](HORIZON_PROTOCOL.md)

保留简单提前量相位为竞争方法，归档当前观测位移的持续读取。下一项沿用现有真实发报，在相同未来提前量内，检验辅助位移对原生 Native、简单校正头、纯历史和强组合之间的残差对齐差异。先匹配校正能量并单独报告移除组合已解释分量前后的方向变化，再决定是否值得用预测器条件训练新的校正状态。 [近邻短预测器转移与配平实验](../../material_innovation/vorticity_balance/predictor_error_transfer/RESULTS.md)

## 训练与数据

四折三种子，48 个同容量网络，7,268 参数及 17,280 次更新。保留 144 个检查点和 36 个线性读出。96 个同设施留出窗口和 35 个旧 Poitiers 窗口延续既有开发协议。旧 Poitiers 两项实际比较均锁定预测后才读取目标标签。新增 Native 调用、独立确认开封各为零。保存了掩码数据类型导致旧 Poitiers 首次评分中断的日志。修复后复用相同锁定预测。 [网络与逐帧验证](verification.json) · [神经预测锁定](results/poitiers/receipt.json) · [位移迁移预测锁定](transfer/poitiers/receipt.json)

    source ../../mixed_piv_state/measured_archive_env.sh
    source env.sh
    python run_persistent.py issue
    python run_persistent.py poitiers
    python score_persistent.py
    python transfer_bridge.py issue
    python transfer_bridge.py poitiers
    python score_transfer.py
    python render_transfer.py
    python ray_budget.py
    python same_horizon.py issue
    python same_horizon.py score
    python verify_same_horizon.py
    python verify_persistent.py
