# 观测位移下的神经残差状态

把深度状态的空间位置按最后五个真实观测估得的位移对齐。学习已移位状态和本帧条件怎样更新，输出加回冻结 SimpleRes。使用完整 20 帧物理 MSE，过程不回填未来残差。同容量并行读出具有完整已发轨迹感受野。固定网格臂仅取消状态回溯。保持相同数据和配对抽样，另覆盖纯历史输入、错时 Native、用运动替换回测误差和独立强历史。 [原协议](PROTOCOL.md)、[三种子与预算预登记](REPLICATION.md)

小样本核验使用四个真实拟合窗，归一化 MSE 从 0.16724 降到 0.10441。初始输出精确等于冻结 SimpleRes，随后状态卷积接到非零梯度。替换未来速度不改变输入场；纯历史臂在原生槽写入 NaN 后输入保持逐值相同。全量各模型使用 2,199+90 个既有拟合窗，开发评分用原始文件分离的 372+42 个既有窗口。 [真实小样本梯度](screen/42/smoke_fit.csv)、[完整运行配置](screen/42/receipt.json)

## 首轮结果

第 360 步的受控数值圆柱中，相对并行和固定网格递推的完整 20 帧 MSE 降幅为 **6.45%** 和 **11.43%**，相应去均动态误差降幅为 **9.37%** 和 **12.49%**。相对已有强神经点为 **2.29% [−0.80%, 5.15%]**。普通数值圆柱同样胜过两个对应结构，整窗仍比强纯历史高 **61.09%**。实测转态比冻结 SimpleRes 高 **1.46%**，比非递推高 **0.29%**，比相同实现的运动输入组高 **0.015%**。这些制约阻止从单种子结果推断实测改善。 [绝对物理 MSE](screen/42/absolute.csv)、[逐原始文件配对](screen/42/paired.csv)、[完整 20 帧实测 MSE 与修正率](screen/42/activity_source_transition_mse.png) · [修正率](screen/42/activity_source_transition_correction.png)

在该受控圆柱上，把真实误差和预测修正变换到同一移动坐标后，学习状态对相隔一帧/四帧的新增误差，相对固定网格递推分别改善 **10.15% / 9.75%**。全窗去均的优势没有依赖平均场收益，移动递推相对并行的平均场 MSE 反而高 **2.64%**。相同权重切换成固定网格、或每步复位到初态后的影响作为前向依赖诊断，独立重训的匹配组保留为机制对照。 [真实逐窗材料增量与能量分解](screen/42/material_windows.csv.gz)、[分组配对](screen/42/material_pairs.csv)

## 三种子、较长预算与相同物理时刻

在 720 步先平均各个种子的实际得分，再按原始文件进行配对。受控数值圆柱相对并行头降低 **5.45% [4.60%, 6.08%]**，相对固定网格头降低 **5.34% [3.21%, 7.43%]**。相对冻结 SimpleRes 的降幅为 **54.25%**，其绝对误差明显高于本域已有强点。相对该强点头降低 **3.35% [−0.16%, 5.53%]**，相对强纯历史降低 **3.93% [−0.70%, 6.87%]**。相对用运动替换回测误差的同结构头仅降低 **1.11% [−0.37%, 2.01%]**。实测转态相对并行低 **0.93%**，相对冻结 SimpleRes 高 **1.53%**。普通数值圆柱高于固定网格头 **5.83%**，高于强纯历史 **50.34%**。三种子验证仍属于旧开发文件。 [种子配对](replication/paired_seed_sensitivity.csv)、[受控圆柱全 20 帧 MSE](replication/canonical_numerical_controlled_cylinder_canonical_mean_mse.png)、[相对 Native 修正率](replication/canonical_numerical_controlled_cylinder_canonical_mean_correction.png)

共核验 56 对双倍率起点，严格比较快倍率偶数帧和慢倍率前十帧的同物理真值。受控圆柱的移动递推相对匹配并行分别改善 **4.95% / 6.42%**，相对强点分别改善 **7.26% / 1.59%**。慢倍率如果看完整二十帧，则比强点高 **0.58%**。保留全部三组雷诺数与逐组移除敏感性。 [原始物理时刻评分](replication/rates_physical_leads.csv.gz)、[双倍率及分组分数](replication/rates_pairs.csv)

当前证据支持受控圆柱上的递推结构信号，尚无全任务优势。已定位九条此前登记、属于旧设施及邻组训练池的额外受控圆柱文件，下一项将用已冻结模型验证该局部信号。此次版本没有读取这些文件的速度，也未启动该补测。

## 方向控制与实际入口

种子 42 追加了隐藏状态反向空间回溯。观测和查询中仍保留正向位移场，折向仅作用在状态运输。受控数值圆柱较长预算下，正向回溯比反向回溯低 **4.75% [1.59%, 7.31%]**。普通圆柱的同一比较由第 360 步的正向优势变成第 720 步的退化。 [方向重训协议](TRANSPORT_CONTROL.md)、[逐域配对区间](motion_control/paired.csv)

在线核验使用 24 个真实观察窗。纯历史独立出口零次调用，固定 SimpleRes 的三个入口均为原生一次轨迹、四次去噪，实际标签为 99、66、33、0。受控研究的状态与并行入口各约 204 ms 和 201 ms，数值来自共享 A100 的暖启动实测。在线与缓存 MSE 的最大相对偏差为 0.00288%。被保留的 12 条独立确认轨迹未打开。 [在线原始记录](screen/42/online.csv)、[补充发布比较参照](supplement/screen_pairs.csv)

## 复现

```bash
source env.sh
python fit_material.py
python diagnose_material.py
python issue_material.py --audit
python replicate.py
python motion_counterfactual.py
python motion_counterfactual.py --pair-only
python matched_time.py
python references.py
python verify.py
python issue_material.py native_material observed20.npy corrected20.npy
```
