# 假设、证据与决策

本轮从干净的 full-field-context@4316240 建立新分支。下面各队列均有项目使用史，整个研究没有新盲测。具体路线、主指标、覆盖要求与转向条件在运行前登记。[分阶段登记](DESIGN.md)

| 起点 | 可核对的证据 | 对本轮的限制或机会 |
|---|---|---|
| corr@28a7423、pdf@05b324e | [同窗坐标配对](https://github.com/Signalist/DiPred/blob/28a7423/Corrector-no-gt/error_transfer/results/single_window_flow_coordinates_paired.csv)、[CNN 的真实重建与预测](https://github.com/Signalist/DiPred/blob/05b324e/research/residual_20to20/REPORT.md) | 无反馈 20→20，特定流向坐标和低秩重建均未给出稳定的大幅预测收益。 |
| signed-error-dynamics@35284f4、local-wave-crossings@e8a28b7、reference-error-states@bded064 | [上轮核对与原始表索引](../full_field_context/README.md)、[符号专项与短波形](../reference_error_states/RESULTS.md) | 符号专项训练已做过。显著性和幅值容易估计，局部短波形主要在首帧有互补。 |
| full-field-context@4316240 | [按带签名内积和窗评分](../full_field_context/RESULTS.md) | 全场分块读出能拟合训练窗，源验证选零。局部最细尺度有净收益，未约束的粗尺度和晚段可抵消它。 |
| others@333934b | [同配额路由和跨场景](https://github.com/Signalist/DiPred/blob/333934b/research/realpde_six_routes_20261117/runs/recoverability_20261118/REPORT.md)、[固定边际的 32 路 ECC](https://github.com/Signalist/DiPred/blob/333934b/results/reliability/joint_structure_20261117/REPORT.md) | 路由相对随机的同域效应约 0.1%，跨场景失效。已有 32 主干路径＋空间秩重排的联合泛函改善；那里的三个时段共享开发轨迹。本轮只花一次主干调用，单列 32 路原生比较，检验区域风险是否只需要一个尺度。 |
| DY@4bb438b、TS@eb6910d | [DY 输出归因](https://github.com/Signalist/DiPred/blob/4bb438b/research/output_calibration/REPORT.md)、[TS 真实揭示后组合](https://github.com/Signalist/DiPred/blob/eb6910d/research/realized_gain/REPORT.md) | DY 自主 B200 后按窗揭示，在圆柱域的大收益主要来自均值和缩放。TS 用前窗实际收益选下一窗权重，另有自主 20→200。均与本轮一次无反馈 20→20 分列。 |

1. A，限制增量的低空间频率。相同 3314 参数和局部特征，空间差分比自由读出更能在三个队列保住晚段。首轮相对强直接的全窗收益仍低于 1%。按登记重复两个种子核对该机制，未扫描超参。保留为廉价竞争基线。
2. C，在完全相同的均值和边际方差下改变联合误差依赖。独立模型低估区域风险。简单可分离相关已恢复大部分收益；非可分离因子带来很小的额外区域收益。按文件删除三分之一重估、与 32 成员原生采样器比较。对一个固定区域，直接估计标量尺度有竞争力。
3. C，同一目标上用可见历史与参考预测的空间同步程度调尺度。以相同斜率数的幅度回归和单标量对照。三个队列上未达到预设继续门槛。暂存结果，停止调整。

## 原始 p95 的含义

能追溯到 XPF 的 quantiles19 实现。字段 percentile=95 对应第 19 个位置 τ=0.95。误差 E 是按冻结通道统计标准化的未来速度减 point 再减预测残差分位。pinball 为 max(τE,(τ−1)E)，empirical_cdf 为 E≤0 的比例。先按每个起点/分量在 20 帧与空间两轴平均；旧汇总排除首窗，按 Re 组×分量六格等权。旧 online 在全窗发出后 reveal，下一窗可用滞后标签。5%–95% 是中央 90% 区间。旧仓库也有 p95_ms、泛函样本 q95 等字段，单凭口头 p95 不能唯一指定一个排行榜指标。新表 pin95 是原文件速度单位的边际 pinball；reg_pin95 是预登记区域平均的物理 pinball。分母、汇总与旧版有区别。[原始评分与揭示代码](https://github.com/Signalist/DiPred/blob/4316240/research/quantiles19_native_crps/experiment_xpf16_quantiles19.py)

## 方法原文与假设来源

全场概率质量需对空间和提前量的依赖单独计分。采用一阶 variogram score 的八类固定配对，外加签名区域平均的 CRPS。位置和尺度均可分别检查。CQR 涉及独立的校准步骤及覆盖假设；本轮只报告经验覆盖。CVaR 优化关注超过阈值的损失，和 0.95 pinball 有不同估计目标。[Variogram score](https://journals.ametsoc.org/doi/10.1175/MWR-D-14-00269.1) · [CQR](https://arxiv.org/abs/1905.03222) · [CVaR](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf)

CorrDiff 的均值与条件分布分工、PDE-Refiner 对弱频带的关注，分别引出了独立概率评分与差分读出。RDDM 通过退化图像和噪声路径恢复图像；该观测机制不能移植为未来流场真值。Flow Matching 学习概率路径速度，DYffusion 用动力学插值联系扩散与物理时间，CoNFiLD 在隐空间生成湍流。本轮先用解析高斯检验联合结构的机会大小，额外生成步骤须能超过这一简单对照。[CorrDiff](https://arxiv.org/abs/2309.15214) · [PDE-Refiner](https://arxiv.org/abs/2308.05732) · [RDDM](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Residual_Denoising_Diffusion_Models_CVPR_2024_paper.html) · [Flow Matching](https://arxiv.org/abs/2210.02747) · [DYffusion](https://arxiv.org/abs/2306.01984) · [CoNFiLD](https://www.nature.com/articles/s41467-024-54712-1)

CPC 的上下文—未来配对、TNC 的时序邻域判别、Rank-N-Contrast 的连续目标次序提供后续表示对照。这里幅值和轨迹身份容易成为捷径，且相关建模已能产生明显的区域评分变化，本轮没有采用对比训练。[CPC](https://arxiv.org/abs/1807.03748) · [TNC](https://arxiv.org/abs/2106.00750) · [Rank-N-Contrast](https://arxiv.org/abs/2210.01189)
