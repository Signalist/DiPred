# 从局部方向诊断推进到真实监督的神经修正

固定已发行强直接预测作为共同底座。用受控数值圆柱训练文件中的真实速度监督局部神经状态，推理只读取当前 20 帧和同一次 Native 发报。四臂共享网络结构、49,912 个可训练参数、28 条训练文件、224 个窗口和每步 12 个样本，比较原生递推、同信息并行、历史递推及空间错配递推。所有修正从精确零开始，第 3 步状态层已有非零梯度。全窗查询编码和当帧直接读出均向递推与并行开放。 [预登记](PROTOCOL.md) · [数据、模型及训练身份](screen/42/receipt.json)

## 整窗提升与独立机制

| 720 步、种子 42，物理 MSE 改善 | 快采样 | 慢采样 |
|---|---:|---:|
| 相对冻结强直接点 | +19.18% | +8.16% |
| 相对同容量原生并行 | +0.90% | +5.31% |
| 相对历史递推 | −0.57% | +4.67% |
| 相对原生空间错配递推 | +0.03% | +1.42% |
| 相对既有三种子移动模型 | +12.98% | +8.69% |

正值表示物理 MSE 更低。原窗口由六条圆柱原始文件组成。慢采样原生递推相对并行的配对区间为 **[3.71%, 6.82%]**，匹配历史及空间错配的区间跨零。慢采样去均动态 MSE 相对冻结强点低 **9.11%**，前五、末五帧分别低 **4.20%**、**7.12%**，首帧高 **29.51%**。快倍率整窗改善较大，首帧高 **92.18%**。实测转态作为外推，整窗相对实际更强的 SimpleRes 高 **31.82%**。由相同原始窗口核对已有三种子移动模型时，冻结 SimpleRes 和 prior_final 的逐时物理误差均一致。 [完整源域和匹配对照](screen/42/paired.csv) · [既有模型的 960 个共同提前量](screen/42/previous_moving_paired.csv)

## 首帧的训练干预

所有臂从共同的原 360 步各自检查点开始，用同一批次重置优化器继续 360 步。按训练组冻结点的逐帧风险倒平方根加权后，原生递推的快、慢倍率首帧相对匹配继续训练分别低 **28.47%** 和 **11.78%**。相对冻结强点，首帧退化仍为 **39.62%** 和 **13.52%**，整窗 MSE 分别低 **19.40%** 和 **8.10%**。当前结果表明训练目标的逐帧尺度解释部分首帧退化。同一组权重在同一次发报中固定使用，所有提前量参与训练与预测。 [损失权重和续训设计](EARLY_LEADS.md) · [优化干预原始配对](lead_balance/matched_objective.csv)

逐值核验了两个采样倍率共同物理时刻的 240 个目标。平衡续训的慢倍率在这些目标上较同容量并行低 **8.27% [6.24%, 10.64%]**，相对空间错配低 **1.41%**，区间跨零。保持网络权重固定而将前帧状态重置为初始化，有状态输出相对重置的整窗 MSE 分别低 **18.86%**、**9.64%**。该干预测出前向状态依赖，结构增益仍用重训并行臂判断。 [确切共同目标](lead_balance/exact_common_time_pairs.csv) · [同权重状态重置](screen/42/same_weight_reset.csv.gz)

## 独立发报

核验了两种权重版本、两个采样倍率的 12 个真实在线窗，每窗一次原生轨迹、四次去噪。A100 单窗中位数为 **410–417 ms**，最大物理速度场差约 **4.12×10⁻⁴**，完整物理 MSE 相对漂移小于 **0.005%**。去掉或污染测试真值和冻结点不影响特征。污染 Native 查询也不影响历史增量特征。 [在线复算及延迟](screen/42/online.csv) · [核验](online.log)

[快采样 1–20 帧 MSE](lead_balance/balanced/canonical_numerical_controlled_cylinder_canonical_rate1_mse.png) · [快采样相对 Native](lead_balance/balanced/canonical_numerical_controlled_cylinder_canonical_rate1_correction.png) · [慢采样 1–20 帧 MSE](lead_balance/balanced/canonical_numerical_controlled_cylinder_canonical_rate2_mse.png) · [慢采样相对 Native](lead_balance/balanced/canonical_numerical_controlled_cylinder_canonical_rate2_correction.png)

```bash
source ../env.sh
OMP_NUM_THREADS=4 python residual_neural.py
OMP_NUM_THREADS=4 python balance_leads.py
OMP_NUM_THREADS=4 python compare_previous.py
OMP_NUM_THREADS=4 python issue_neural.py --audit
OMP_NUM_THREADS=4 python replicate.py
OMP_NUM_THREADS=4 python verify_replication.py
OMP_NUM_THREADS=4 python issue_neural.py --variant balanced native_recurrent observed_20.npy forecast_20.npy
```

独立入口使用 [2,20,32,64] 或带批次维度的物理速度。无近邻文件输入。12 条独立确认轨迹继续封存。

## 固定三种子的稳定性

在固定平衡权重下补种子 7 与 109，与 42 在每个原始文件内先平均误差再比较。快、慢采样的完整物理 MSE 相对冻结强点低 **18.59% [11.21%, 23.05%]**、**7.04% [2.96%, 11.38%]**，相对原有三种子移动模型低 **12.35% [2.51%, 18.42%]**、**7.58% [4.83%, 10.73%]**。快、慢采样相对冻结 SimpleRes 分别低 **57.92%**、**59.72%**。结果仍来自六条已登记受控圆柱原始文件。2 个新种子只用于核验现有范围内的稳定性，首次筛选的晋级结论仍按原条件判断。 [三种子方案](REPLICATION.md) · [各文件、种子及提前量](replication/controlled_paired.csv) · [旧移动模型的同窗比较](replication/previous_moving_paired.csv)

三种子合计，慢倍率相对同容量并行低 **3.11% [0.20%, 6.28%]**；快倍率差 **0.30%**，区间跨零。匹配空间错配的整窗 MSE 在快、慢倍率分别比原生递推低约 **2.28%**、**1.10%**，两者的配对差异区间均跨零。相对历史递推的差异也是如此。三种子平均首帧 MSE 仍较冻结强点高 **30.39%**、**12.60%**，前五帧及末五帧的平均已有改善。现有证据支持受控圆柱的整窗修正收益和慢倍率的局部递推信号。原生查询相对等容量历史和空间错配的独立增益仍未建立，实测外推也未通过。 [逐种子配对](replication/controlled_paired.csv) · [最终核验](verify_replication.log)

[快采样三种子 MSE](replication/controlled_rate1_seed_mean_mse.png) · [快采样相对 Native](replication/controlled_rate1_seed_mean_correction.png) · [慢采样三种子 MSE](replication/controlled_rate2_seed_mean_mse.png) · [慢采样相对 Native](replication/controlled_rate2_seed_mean_correction.png)
