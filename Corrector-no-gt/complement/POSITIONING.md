# 与原始论文的关系

- Noack 等用低维模态描述圆柱尾迹从过渡到周期态的动力学。用两个主模态表示涡脱落、估算相位或幅值已经有明确先例。本项目的二维分解用于解释误差，还检验改变参考平面后的结论。[Noack et al., JFM 2003](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/hierarchy-of-lowdimensional-models-for-the-transient-and-posttransient-cylinder-wake/0F114BEB5DD20B7342E99ED8D0070C01)
- Lorenz 以历史相似状态后续的分离来研究大气可预测性。根据有序前缀检索源轨迹、使用其后续作预测，属于已有的模拟类比思路。受迫圆柱采用这种参考，静止圆柱采用独立谐波参考。[Lorenz, JAS 1969](https://wind.mit.edu/~emanuel/Lorenz/EdLorenz/Atmos_analogues_69.pdf)
- Bates 与 Granger 研究不同预测的加权组合。Jacobs 等让门控网络依输入给局部预测器分配权重。这些先例要求把固定权重、提前量权重、学习型门控和独立重训的集成都纳入直接比较。[Bates & Granger, Opl. Res. Q. 1969](https://doi.org/10.1057/jors.1969.103) · [Jacobs et al., Neural Computation 1991](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf)
- Pathak 等在自主预测混沌动力学时把知识模型与数据驱动预测器结合起来，已经展示过混合反馈的价值。这里更窄的问题是，一段有界长度的神经预测在相位参考之外留下多少可部署的收益，以及何时可以停算主干。[Pathak et al., Chaos 2018](https://pubs.aip.org/aip/cha/article/28/4/041101/280921/Hybrid-forecasting-of-chaotic-processes-Using)
- He 等的残差参数化说明加法修正本身有明确先例。这里的训练标签是实际策略状态下的场误差，部署可见的是神经预测与参考之差。两者需要在数据流与消融中明确区分。[He et al., CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)

潜在贡献限于可检验的经验结论：相同观测、参考与预测调用预算下，早期主干创新项的帧间顺序是否帮助估计未来参考误差，及其在静止、驱动和跨主干条件下的失效边界。跨论文优先权仍取决于更全面的文献检索。

用户提供的两页原始方案将每个物理时刻的真实残差切成固定布局的空间补丁，补丁向量是矩阵的列，行对应局部坐标及物理通道；左奇异向量给出子空间，秩按能量与数据选择。原文没有指定数值步长。本轮把它与两个不同对象分开：真实残差子空间已经在 spatial_subspace 中检验；这里可部署的时间特征来自主干预测与相位参考之间的差，未来真实残差只用于训练或离线评分。当前低秩解码器的 16 个模态来自源速度场，并不等同于原方案逐时刻的补丁分解。
