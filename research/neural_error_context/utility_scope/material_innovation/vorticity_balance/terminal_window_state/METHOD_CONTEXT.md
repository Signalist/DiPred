# 与现有归一化方法的关系

RevIN 使用同一样本的时序统计在预报前后变换输入和输出。当前试验沿用可逆坐标的思路，在实际流速的两个分量上使用已观察增量的局部二阶矩，保留标量和保特征值错方向的匹配对照。 [RevIN 项目与论文](https://seharanul17.github.io/RevIN/) · [ICLR 正文](https://openreview.net/pdf?id=cGDAkQo1C0p)

RRN 用可逆图卷积残差块处理时空偏移。当前试验中的空间矩阵由合法过去速度直接计算，网络学习的是冻结点之后的有符号修正，评价固定为完整物理速度风险。相近方法的适用性或独立贡献不由这次实验概括。 [RRN 预印本 v2](https://arxiv.org/abs/2604.15838v2)

高维特征的协方差预条件已有成熟先例。此处只对两个物理速度分量求局部岭化尺度，冻结内部特征继续沿用既有归一化。 [Iterative Normalization](https://openaccess.thecvf.com/content_CVPR_2019/html/Huang_Iterative_Normalization_Beyond_Standardization_Towards_Efficient_Whitening_CVPR_2019_paper.html)
