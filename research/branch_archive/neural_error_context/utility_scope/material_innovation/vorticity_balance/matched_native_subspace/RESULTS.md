# Native 修正中的历史空间与额外动态方向

## 已学修正的实测分解

固定原始单次 DiPred 发行及原生四步。保持真实 20 帧输入与完整 20 帧物理速度评分。强参照为此前实测或混合源的同预算 960 步点回归。各个训练和开发留出沿用三个 Reynolds 外折，原件等权。三种子原实测快慢档的强点 MSE 分别约为 0.000844 和 0.001226 (m/s)²。空间分解使用 8×8 原网格内八个粗网格速度坐标，按源和当前已观察历史共同时刻的增量形成同秩正交空间。计算与未来目标隔离。空间外指这一明确注册的历史表示的正交补。

| 原实测三种子，固定已有历史查询头 | 相对完整 20 帧 MSE 降幅 | 按原组区间 |
| --- | ---: | ---: |
| 全部显式 Native 查询增量 | 0.5992% | [0.0889%, 0.9303%] |
| 只加历史空间内分量 | 0.4143% | [−0.0131%, 0.6004%] |
| 只加历史空间外粗分量 | 0.1185% | [−0.0308%, 0.2258%] |
| 只加原网格细尺度分量 | 0.0665% | [0.0008%, 0.1165%] |
| 历史空间内分量去掉窗均 | 0.2499% | [−0.0966%, 0.3748%] |
| 历史空间外分量去掉窗均 | 0.1167% | [0.0190%, 0.1724%] |

三个空间分量按物理速度内积正交，净效用之和还原总增量。历史空间内贡献点估计约占 69%，空间外仍有很小的动态分量。这里分解的是两个既有匹配头的实际预测差。保留权重只替换显式输入的对照另存在原始逐窗记录。 [三种子配对](score/diagnostics_measured_42_7_109/paired.csv) · [逐窗对齐及能量](score/diagnostics_measured_42_7_109/action_windows.csv.gz)

## 已发场差能否提供可用的新方向

在实际 960 步点回归后，先从 Native 与严格历史预报之差去掉窗均。对每个样本、每个空间块等范数比较，按源标签给同一倍率一个有符号幅值。

| 原实测方向 | 合法源系数降幅 | 离线真值块系数降幅 |
| --- | ---: | ---: |
| Native，历史空间内 | 0.0025% | 7.9530% |
| Native，历史空间外 | 0.0147% | 3.3581% |
| 纯历史，历史空间外 | 0.0309% | 3.4804% |
| Native，错置历史空间外 | 0.0041% | 4.4841% |

真值系数只计算机会，未进入发报或选模。实际空间外 Native 并未超过等能量纯历史，也未建立相对错置的独立信号。两个倍率在共同输出时刻的真值逐元素相同；同范数换用另一倍率的方向，纯历史方案的方向余弦约 **0.76**，Native 空间外约 **0.22**。 [实际与离线上限](score/diagnostics_measured_42_7_109/paired.csv) · [共同十个物理时点](score/diagnostics_measured_42_7_109/common_clock.csv) · [混合源结果](score/diagnostics_mixed_42/paired.csv)

### 组外残差和有符号条件

新增六个内层点回归，每个 960 步，在相同外层训练源中留出整组原件。独立校正头的源配准误差，相对原拟合内误差，整窗约高 **24.6%**，动态约高 **17%**。这个差别隔离 960 步头是否拟合了内层原件，仍共同使用有源暴露的旧冻结点。将系数改用组外源残差后，外层 Native 空间外的整窗改善为 **−0.0023%**；同一 42 种子原拟合系数约为 **+0.0047%**。这个对照没有恢复实际收益。

从当前过去已核验的真正短误差读取符号，再用上述组外源残差拟合条件系数。真实有符号条件相对观察运动控制低 **0.0096% [−0.0045%, +0.0118%]**，相对固定强点高 **0.0212%**。该结果把当前不足进一步限制在合法输入与真正未来方向的关联。 [组外源误差原表](crossfit/calibration_risks.csv) · [组外系数配对](score/crossfit/paired.csv) · [符号与运动对照](score/conditional/paired.csv)

## 真实神经重训和参数化对照

输入重训的六臂在同一冻结加回点、22,102 个可训练参数、240/480/960 步下比较。相同 Native 窗均保留给所有动态对照，动态信号逐物理块等能量。原实测源模型的空间外变体相对全输入 960 点回归更差，等能量历史空间内与错置对照没有优势区分。在混合源种子 42 的原实测上，空间外输入相对完整点输入低 **0.6905%**，相对直接冻结底座只低 **0.0326%**；相对等能量历史空间内低 **0.0120%**，相对错置低 **0.0838%**，两个按组区间跨零。 [实测输入配对](score/input_measured_42/paired.csv) · [混合源各物理条件](score/input_mixed_42/paired.csv)

等容量的双输出模型以真实过去空间分配自由校正场，所有臂各 **22,140** 个参数。种子 42 中，真实空间比同参自由组合的完整 MSE 高约 0.01%，空间错置反而低 **1.2677% [0.0520%, 2.2998%]**。固定任意同秩空间的控制比自由组合高 **0.3753%**，区间跨零。这些先验空间结果用于判别几何效应，不按试验留出选择错置位置。 [双场输出配对](score/structured_measured_42/paired.csv) · [固定随机对照](score/randomized/paired.csv)

三种子 960 步复验中，真实空间相对自由组合降 **0.1203% [−0.2593%, +1.1738%]**，空间错置降 **0.1625% [−0.2547%, +1.0921%]**。错置相对真实空间的整窗改变为 **+0.0408% [−0.3098%, +0.2420%]**。错置版本在种子 7 与 109 的快慢两档均比匹配自由组合误差更高，首个种子的增益未复现。 [三种子输出复验](score/decoder_repeat/paired.csv)

仅对去窗均残差施加同一空间分解并保留完全自由的均场后，真实动态分区相对自由双场高 **0.4409% [−0.8192%, +1.1666%]**，相对动态错置高 **0.1114%**。仍使用完全相同的参数和接口。 [自由均场动态控制](score/decoder_dynamic/paired.csv)

## 旧设施、实际发行与复现

本轮共完成 **74,880** 次正式神经更新。
对先前已用 Poitiers 35 窗的冻结回放，结构、自由、错置版本的完整 MSE 分别比旧强学习组合高 **12.56%、12.87%、13.34%**。原先强锚点自身高 **12.66%**。原件数为 5，均保留历史用途。缓存早于本轮读取已知评分标签生成，本轮发行用两种已冻结身份逐项核验。12 条独立确认继续封存。4 个真实在线输入各调用一次冻结原生四步，最大速度 RMS 差 **5.08×10⁻⁶ m/s**。只有在线审计增加 16 次去噪。 [旧设施原始配对和出场](facility/structured_measured/paired.csv) · [等能量输入在线](online/measured_input_outside/windows.csv) · [双场在线](online/measured_structured_structured/windows.csv)

近邻预测文献讨论一个预测相对其他预报的增量改进。这里配对比较的是完整物理误差，源内和源组外残差检验借鉴交叉拟合的数据分隔，目标是诊断预测表现。 [Harvey、Leybourne 和 Newbold](https://doi.org/10.1080/07350015.1998.10524759) · [Chernozhukov 等人的交叉拟合](https://www.nber.org/system/files/working_papers/w23564/w23564.pdf)

```bash
source env.sh
for seed in 42 7 109; do python diagnose_matched_subspace.py --seed "$seed"; done
python diagnose_matched_subspace.py --role mixed
python score_matched_subspace.py diagnostics --seeds 42 7 109
python score_matched_subspace.py diagnostics --role mixed
python crossfit_native_coefficients.py
python conditioned_direction.py
python score_additional_controls.py crossfit
python score_additional_controls.py conditional
for role in measured mixed; do
  python fit_subspace_input.py --role "$role"
  python score_matched_subspace.py input --role "$role"
done
for seed in 42 7 109; do python fit_output_coordinates.py --seed "$seed"; done
python score_matched_subspace.py structured
python random_output_control.py
python score_additional_controls.py randomized
python dynamic_output_control.py
python score_decoder_controls.py repeat
python score_decoder_controls.py dynamic
python replay_subspace.py
python issue_subspace.py --audit
python issue_subspace.py --family structured --audit
```

独立入口读取 `(2,20,32,64)` 的物理速度。原生推理的权重、归一化和采样次序保持不变。`--rate 1` 表示 0.02 秒，`--rate 2` 表示 0.04 秒。

```bash
python issue_subspace.py --input observed.npy --output corrected.npy --rate 1 --family input --arm outside --fold 0
```

当前没有可晋级的残差修正。后续收敛到主干确实失效时可否从过去回测学到稳健的反应，以及主干正常时独立收益能否保住。用已用同几何条件预登记训练应激和匹配对照，实际推理继续只读取一次原生预测。

实际完整 20 帧数据制图为 1500×600。 [原实测 MSE](score/input_measured_42/measured_original_1_mse.png) · [原实测相对 Native 修正率](score/input_measured_42/measured_original_1_correction.png)
