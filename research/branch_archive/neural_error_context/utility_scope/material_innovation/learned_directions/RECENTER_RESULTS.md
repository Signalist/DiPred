# 同一个局部基换到强直接底座

受控数值圆柱上换用冻结强直接预测 prior_final 后，Native 二秩修正的完整 20 帧物理 MSE 比该底座高 **0.46% [0.30%, 0.66%]**，比等容量历史增量高 **0.44% [0.23%, 0.77%]**。原来比 SimpleRes 低约 47% 的部分没有在强底座上形成独立增益。两轮使用相同学习率、同步批次、样本和尺度，各比较仅改变冻结残差中心。 [预登记](RECENTER_PROTOCOL.md) · [缓存、权重和匹配训练身份](strong/42/receipt.json)

| 720 步开发材料 | 文件 | 相对强直接底座 | 相对 SimpleRes | 相对二秩历史 | 相对二秩错配 | 相对全场读出 |
|---|---:|---:|---:|---:|---:|---:|
| 受控数值圆柱 | 6 | −0.46% | +52.45% | −0.44% | +0.02% | +0.11% |
| 实测转态 | 15 | +4.82% | −12.76% | +3.99% | +3.89% | +0.93% |
| 实测原起点 | 15 | +2.96% | −4.11% | +2.67% | +2.75% | +1.33% |
| 热对流转态 | 6 | +0.62% | +12.36% | −1.40% | −1.78% | +0.57% |

正值表示完整预测 MSE 更低。圆柱相对其强直接底座首帧高 **7.62%**，去窗均动态误差高 **0.07%**。在本次冻结强底座上，圆柱等能量真值投影较底座仍可低 **5.21%**，其上限和历史二秩只差 **−0.02% [−0.25%, 0.14%]**。冻结强点后仍存在方向余量，当前合法读出没有兑现。 [逐文件配对](strong/42/paired.csv) · [完全相同能量下的方向上限](strong/42/geometry_paired.csv)

实测转态中原生查询相对历史和错配的差异具有相同方向，但最终相对 Native 仍高 **10.77%**，相对 SimpleRes 高 **12.76%**。其动态 MSE 相对所加的冻结底座低 **2.88%**，窗均误差低 **8.33%**。把改动附在该底座时能读取一部分 Native 信息，此处的总预测能力仍受底座选择限制。前一轮直接冻结实测中更强的 SimpleRes 后，该结构付出的末段误差超过前五帧收益。两个分母应同时保留。 [弱点与强点的配对比较](RESULTS.md)

验证原窗和活动开发组共 231,840 条逐帧物理记录、828 个方向几何窗。30 个真实窗–臂在线回放均保持一次四去噪。此结果限于单种子及已登记开发文件。原有 12 条独立确认继续封存。 [真实回放](strong/42/online.csv) · [验证回执](strong_online.log)

[受控圆柱 MSE](strong/42/canonical_numerical_controlled_cylinder_canonical_mse.png) · [圆柱相对 Native 修正率](strong/42/canonical_numerical_controlled_cylinder_canonical_correction.png) · [实测转态 MSE](strong/42/activity_source_transition_mse.png) · [实测相对 Native 修正率](strong/42/activity_source_transition_correction.png) · [真实逐帧记录](strong/42/physical_leads.csv.gz)

```bash
source env.sh
OMP_NUM_THREADS=4 python recenter_directions.py
OMP_NUM_THREADS=4 python issue_strong_directions.py --audit
OMP_NUM_THREADS=4 python plot_controlled_directions.py strong/42
OMP_NUM_THREADS=4 python issue_strong_directions.py native_basis observed_20.npy forecast_20.npy
```
