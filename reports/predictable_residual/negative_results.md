# 负结果及其约束

- **细粒度幅值门控。** 运动学 Gate 在选择和历史留出上均恶化。其它四种分组策略历史留出平均均落后于统一标量。事后细粒度 Oracle 高于统一 Oracle，但观测回归不能准确估计逐点最优幅值或净收益。停止联合 Gate/Head 的探索。 [门控消融](ablation_study.md)
- **有符号局部回归。** 在互斥轨迹上，所测空间和时间特征直接回归速度方向的探针未超过 Native。残差幅值与大梯度的关联不能保证方向预测。 [探针明细](statistics/probe_selection.csv)
- **低秩重建。** 高秩 POD 降低了选择集事后重建误差，同时令实际物理修正失效加重。上一轮 CNN 编码重建和 SVD 约束也未建立直接预测收益。本轮不推进这两项的时序扩展。 [POD 数据](statistics/pod_selection.csv) · [历史 SVD 消融](../residual_research/corrector_ablation.md)
- **样本容量与训练差异。** 仅换成等权物理 MSE 或去除重复历史，少窗对照没有建立正收益。增加起点显著改善选择分数，鲁棒性仍受完整轨迹覆盖影响。 [基线记录](baseline_reassessment.md)
- **联合模型的适用边界。** 历史留出的收益随 Reynolds 档快速减小。闭环在两条轨迹上比 Native 差，v 的长程能量不足仍明显。过大的位移、局部基底相关和有限边界都会限制结构系数的物理解释。现有结果支持后续独立检验，实际位移与独立泛化仍未辨识。 [工况结果](statistics/conditions.csv) · [闭环](autonomous_180.md)
