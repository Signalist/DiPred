# 起点核查

2026-12-03 用远端 refs 核实 corr 为 `28a7423e`，pdf 为 `05b324e2`。本地另一份 pdf 检出为 `70c3c01f`，有 43 条未跟踪状态记录。旧 20→20 工作树迁移后 .git 指针指向旧位置，核对时使用其文件和有效仓库的提交对象。旧 corr 发布检出有大量文件在磁盘上缺失。研究在从远端 corr HEAD 建立的新工作树完成，提交路径限于本目录。

| 已经看到的结果 | 核对的原始证据和实现 | 本轮保留的问题 |
| --- | --- | --- |
| 真实残差 rank-4 物理重建 MSE 从 2.30450e-5 降至 1.70977e-5；三种子 Z0 比 C0 的整窗 MSE 高 0.573%，首帧高约 25%。 | pdf 的 [重建表](https://github.com/Signalist/DiPred/blob/05b324e2/research/residual_20to20/results/representation.csv)、[配对表](https://github.com/Signalist/DiPred/blob/05b324e2/research/residual_20to20/results/paired.csv)、[逐帧表](https://github.com/Signalist/DiPred/blob/05b324e2/research/residual_20to20/results/lead.csv)、同目录 fit.log，以及 models.py 中的 pack、codec 和 decode | 在直接预测已经冻结时，用预测损失学习空间隐状态，首帧能否保持精度？ |
| 在旧 frame_spatial 上，开发集持续使用真实前一帧残差使整窗 MSE 降 57.61%，只使用真实首帧降 0.86%，从合法预测残差重新拟合时选中零更新。 | corr 的 [离线状态配对](../../Corrector-no-gt/error_transfer/results/single_window_condition_state_probe_paired.csv)、[选择回执](../../Corrector-no-gt/error_transfer/results/single_window_condition_state_probe_selection.csv) 及同名实现 | 在新直接基线上重新测可读信号和状态分布。 |
| 冻结旧初始读出加入状态，在外部归档改善 0.050%。单独换成联合训练后的读出恶化 1.119%。 | [交换读出的原始对照](../../Corrector-no-gt/error_transfer/results/single_window_supervised_state_factorial_paired.csv) 和 single_window_supervised_state_factorial.py | 共享一份固定神经直接权重，分别重训递推与非递推头。 |
| corr 已发布线性 decoder 在旧开发评估比 Simple 改善 1.03%；幅值分解与读出对照表明窗内波动的缩放可贡献收益。旧直接神经 decoder 的源验证最佳可落在零步，且其基底使用统计读出。 | [线性配对](../../Corrector-no-gt/error_transfer/results/single_window_stage_linear_paired.csv)、[调幅配对](../../Corrector-no-gt/error_transfer/results/single_window_stage_amplitude_paired.csv)、[神经头验证](../../Corrector-no-gt/error_transfer/results/single_window_stage_observer_decoder_direct_42_curve.csv)、single_window_stage_linear_release.py、single_window_stage_observer.py | 单独训练神经直接基线。用同一次 native 前向重算线性参照。 |
| 旧 structured_residual 在 600 帧闭环中测得局部稳定方向；前 200 帧 R0 相对 C0 出现种子反转。 | pdf 的 research/structured_residual/train.py、results/release/training_evidence.csv、paired_comparisons.csv、residual_geometry_paired.csv 与 REPORT.md | 旧滚动窗口协议只提供机制线索，本轮数值全部在同一组 20→20 窗口重算。 |

