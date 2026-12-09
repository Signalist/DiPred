# 局部参考场互补和实测强点复验

保持已有的 20 帧观测到 20 帧物理速度。当前数值、旧数值、原实测和扩展实测同按原件等权，区间按 Reynolds 组配对。源拟合与组外评估排除同原件、同 Reynolds 组和完全相同的物理帧。各面板均为已有开发资料。 [协议](PROTOCOL.md) · [组合近邻与核对过的来源](SOURCES.lock.json)

| 面板 | 固定 Native 参考 MSE | 整窗真值选权 | 逐帧真值选权 | 逐帧逐块真值选权 |
| --- | ---: | ---: | ---: | ---: |
| 当前数值 | 0.002514 | 0.002483 | 0.002457 | 0.002262 |
| 旧数值 | 0.003029 | 0.003028 | 0.003020 | 0.002878 |
| 原实测 | 0.001614 | 0.001586 | 0.001577 | 0.001516 |
| 扩展实测 | 0.001762 | 0.001736 | 0.001729 | 0.001674 |

真值选权计算给定两个参考场的离线误差下限。当前数值逐帧逐块降幅 10.01%，旧数值为 5.00%。旧数值即使用逐帧逐块的真值选权，仍比同批已发旧强递推的 0.002646 多错 8.75%。在这两个预报间加权，无法超过这个旧数值竞争方法。 [离线可达界与逐帧记录](headroom/)

神经局部混合加入同位置有符号回测，相比同容量原始观测版本，整窗变化为当前数值 −0.32%、旧数值 −0.06%、原实测 +0.05%、扩展实测 −0.07%。闭式线性拟合中，有符号相对无符号的差异在四域均不足 0.05 个百分点。分解解码器将修正拆成两预测的差值方向和局部正交方向，整窗点估计在四组均落后于匹配的自由直接残差头。自由头在原、扩展实测比桥接参照少错 6.01% 和 7.76%，还未超过原已发实测专用参考。 [神经配对](results/paired.csv) · [闭式拟合与静态空间对照](spatial_competitor/paired.csv)

## 相同强点的三种子实测复验

训练中的强参考来自已发布点预测的内层组外发报，实测验证用对应外层组外发报。三臂共用合法场、模型、样本槽和训练预算，比对空回测、对齐回测与同能量空间错位。正式实现的编码隐藏宽度 14，输入通道数 24。 [嵌套强点协议](STRONG_MEASURED_PROTOCOL.md) · [三种子配对](strong_measured/replication/paired.csv)

| 完整 20 帧物理指标 | 原实测 16 原件 | 扩展实测 8 原件 |
| --- | ---: | ---: |
| 空回测直接相对固定强点的降幅 | +0.98% | +2.51% |
| 对齐回测直接相对空回测的降幅 | −0.82% | −0.002% |
| 空回测直接相对已发扩展运动头的降幅 | −1.37% | +1.83% |
| 空回测直接相对已发强隐藏递推的降幅 | −12.72% | — |

扩展实测上，空回测直接相对已发扩展运动头的 Reynolds 组区间为 [1.64%, 2.27%]，原件区间为 [−1.12%, 4.24%]。相对另一个已发混合运动头，整窗下降 2.08%，去窗均动态下降约 0.29%，一帧增量误差上升约 0.40%。原实测有符号回测相对空回测的组区间为 [−1.18%, −0.22%]。独立入口核查真实 20 帧输出，48 对共同观察时间逐值相同。 [强参照同批原件配对](measured_competitors/paired.csv) · [动态及波动量](audit/physical_metrics.csv) · [完整逐帧曲线](figures/)

## 旧 Poitiers 设施

保留三个源拟合种子与第 3 折权重，在 5 条旧原件的 35 窗上复放。先发出物理场，再读取真实速度与测速掩码。冻结直接参考的掩码 MSE 与原归档最大差 **3.65×10⁻¹⁰**。实际 0.10 秒与原模型登记的 0.036 秒源等效时距分列。空回测直接模型相对冻结直接点多错 **0.65%**，区间跨零，相对当地普通岭回归多错 **5.68%**。对齐回测相对空回测多错 **0.49%**，相对错位少错 **1.89%**，仍落后于固定直接点。扩展实测的有限收益未迁移到该设施。 [配对和掩码逐帧图](poitiers_transfer/) · [参考场重建回执](poitiers_reference/receipt.json)

主要拟合共 36,864 次正确器更新。未新增主干去噪，未开启独立确认。两套资料缺独立实际时距字段，正式核查采用登记时距并核对共享物理帧。旧版依赖、设备及读取器失败均保留。 [时距日志](clock_metadata_initial.log) · [依赖日志](poitiers_import_initial.log) · [设备日志](poitiers_device_initial.log) · [读取器日志](poitiers_read_initial.log)

```bash
source env.sh
python oracle_utility.py
python train_local_reference.py --smoke
python train_local_reference.py
python spatial_competitor.py
python strong_measured.py
python replicate_strong.py
python compare_incumbents.py
python plot_local.py
python audit_local.py
```

旧设施的参考场重建与修正回放使用独立依赖进程。

```bash
(
    source ../../../material_innovation/vorticity_balance/measured_source_transfer/env.sh
    python prepare_poitiers_reference.py
)
(
    source env.sh
    python transfer_poitiers.py
    python plot_poitiers.py
)
```
