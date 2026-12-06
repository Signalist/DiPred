# 现有修正方向在实测中有多少可用的条件收益

冻结 SimpleRes、观测位移约束后的 Native 移动递推、匹配的历史移动递推。用原来保留的 414 个开发窗做四折按原始文件分离的校准。63 个文件，每折相同原始文件的所有倍率和活动组都只出现一次。另用从这 414 窗拟合的读出评分此前已打开的同设施 36 窗，未在这 36 窗上拟合。所有候选场固定为种子 42 的原输出，校准三个种子独立训练并平均得分。输入使用实际观测、同一次主干预测的差异以及发报前可计算的历史辅助回测误差。 [协议](PROTOCOL.md)、[按文件划分](screen/file_folds.csv)、[实际输入、权重和运行参数](screen/receipt.json)

## 实测转态的凸组合上限较低

相对完整 20 帧的 SimpleRes，实测转态上，目标可见时逐窗最优凸组合只低 **0.39%** MSE，允许分五段后也只低 **1.04%**。只读合法输入的有符号校准比未校准 Native 递推低 **1.21%**，比分块固定组合低 **0.92%**，比 SimpleRes 仍高 **1.80% [0.33%, 3.01%]**。相比等容量观察运动头的优势为 **0.02%**，区间 −0.42% 至 +0.51%；与去掉回测特征的头相比，MSE 高 **0.66%**。同一实测转态在按分块固定组合改善整窗时，块间相邻帧增量误差略升。原协议实测的整窗降幅为 **0.60%**，与运动或删回测组没有稳定差异。 [全部配对区间](screen/paired.csv)、[物理绝对指标](screen/absolute.csv)、[真实 20 帧 MSE](screen/activity_source_transition_mse.png) · [相对 Native 修正率](screen/activity_source_transition_correction.png)

数值受控圆柱的额外两组里，合法校准相对未校准递推低 **4.87% / 4.03%**，相对旧强神经点低 **4.87% / 6.95%**。使用相同观测运动的组在同一组上分别比有符号误差组低约 **0.04% / 0.12%**。这支持数值域的幅值调节，未建立历史辅助误差在此比较中的独立贡献。 [数值组原始逐帧](screen/physical_leads.csv.gz)、[每段权重及条件风险](screen/choices.csv.gz)

## 局部方向比整窗幅值有更大余量

实测转态只允许对冻结 Native 方向逐块非负缩放，目标可见的 MSE 上限是 **1.83%** 降幅。允许保持相同局部能量的符号翻转后，相对该非负方案再降 **2.35%**。在 8×16 局部块使用相同能量上限的两秩历史/Native 混合，分别比 SimpleRes 低 **6.35% / 6.27%**。Native 方向没有超过同秩的历史方向（MSE 高 **0.09%**）。当前范围内，单纯发报时门控的上限偏低。若要兑现局部余量，需要学习更有辨识力的符号和方位，而不能从该后验结果声称已可推理。 [等能量诊断设计](DIRECTION_LIMITS.md)、[所有真实诊断结果](direction_limit/paired.csv)、[负对齐所占比例](direction_limit/negative_direction.csv)

75 个校准头和几何上限有独立核验。真实观测的 6 次复核各调用冻结主干 4 次。组内只读历史的动作头不看 Native 特征，它的完整输出仍复用 SimpleRes 底座。原始端点提取的第一次检验把 float32 减法和 float64 二次型混用，随后用统一 float64 验证二次型。另两次启动分别触发静态类型和元数据标签错误，原始日志和修复保留。已有独立确认文件保持封存。 [在线](screen/online.csv)、[核验](verify.log)、[首次等式未通过](extract_roundoff_rejected.log)

```bash
source env.sh
OMP_NUM_THREADS=4 python extract.py
OMP_NUM_THREADS=4 python screen.py
OMP_NUM_THREADS=4 python directions.py
OMP_NUM_THREADS=4 python issue.py --audit
OMP_NUM_THREADS=4 python verify.py
```
