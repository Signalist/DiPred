# 梯度冲突续训的匹配干预

从同一组第 360 步权重开始，三臂重置 AdamW 并使用完全相同的后 360 个批次、规范化物理 MSE、冻结 SimpleRes 和网络结构。实测、新老数值窗均在各臂保留。条件臂仅去掉数值梯度与实测梯度相反的分量；固定权臂采用从开始权重的 32 个已有训练批次估得的实测附加权。原完整 720 步模型保留为参照。发报只用观测与原生轨迹，不用实测或数值字段标签。 [对照设计](PROTOCOL.md)、[数据和权重完整身份](screen42/receipt.json)

冻结点 32 批有 **65.6%** 的实测/数值梯度内积为负，条件投影沿整个续训中出现于 **45.3%** 的批次。静态实测附加权为 **0.450**，条件臂整个续训的实际平均附加权为 **0.113**。固定控制匹配的是冻结起点的预登记力度。 [冻结点实际梯度](screen42/frozen_gradients.csv)、[投影逐步权重与梯度](screen42/projected_training.csv)

在旧实测转态上，第 360 个续训更新的完整 MSE 比匹配普通续训高 **0.31% [0.006%, 0.67%]**，比固定实测加权高 **1.51% [0.21%, 2.82%]**，比冻结 SimpleRes 高 **3.70% [0.97%, 6.02%]**。受控数值圆柱相对匹配普通续训高 **0.36%**，相对完整初始 720 步旧点低 **0.34%**。这次干预支持实际存在冲突，但没有支持这种更新足以恢复实测点预测能力。其外推范围限于冻结阶段、三种匹配续训和单种子。 [各域逐文件区间](screen42/paired.csv)、[实测全 20 帧](screen42/activity_source_transition_mse.png) · [修正率](screen42/activity_source_transition_correction.png)

核验了 132,480 条真实物理提前量及 12 个观测窗的四次原生去噪。未读取同设施补测文件作训练或评分，也未打开独立确认文件。 [逐帧原件](screen42/physical_leads.csv.gz)、[在线回放](screen42/online.csv)、[核验](verify.log)

```bash
source env.sh
OMP_NUM_THREADS=4 python train_probe.py
OMP_NUM_THREADS=4 python verify.py
```
