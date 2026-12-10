# 固定实测最强预测后的训练窗覆盖

每折只替换能按原件和两档采样时距匹配的训练窗。四组固定同一双专家混合点 p、训练样本呈现次数和模型容量。原实测加密双向模型的整窗 MSE 比 p 低 **0.074% [−0.153%, +0.254%]**，相对加密的直接头低 **0.035% [−0.015%, +0.044%]**。加密使双向模型相对稀疏训练改善 **0.140% [−0.253%, +0.295%]**。覆盖与有符号观测误差的交互为 **+0.054 个百分点 [−0.055, +0.102]**，分母为冻结 p 的物理风险。 [完整原件配对](scores_42/paired.csv) · [覆盖与条件信息交互](scores_42/interaction.csv)

## 统一预测协议

负值代表 MSE 增加。此处两列都用同一冻结混合 p 为分母。

| 面板 | 加密双向整窗改善 | 加密直接整窗改善 |
|---|---:|---:|
| 原实测 | +0.074% | +0.039% |
| 数值原件端点 | +1.084% | +1.044% |
| 数值原件中点 | +1.036% | +1.008% |
| 数值扩展端点 | +0.714% | +0.688% |
| 数值扩展中点 | +0.780% | +0.761% |

原实测加密双向模型第 2–20 帧改善 **0.088%**，首帧误差升高 **2.116%**。整窗去均动态误差降低 **0.057%**，lag1 升高 **0.106%**，lag4 变化 **+0.006%**。两档共同物理时刻的 MSE 相对 p 升高 **0.010%**。相对 Native、SimpleRes、强直接神经参照的整窗差距分别为 **56.16%、56.03%、7.91%**，冻结 p 已覆盖绝大部分数值。数值面板仍落后实际更强的学习组合 p★，因此约 1% 的数值增益只针对 p。 [绝对物理指标](scores_42/absolute_scores.csv) · [逐文件结果](scores_42/file_scores.csv)

固定实际模型，把加密双向增量的逐帧能量匹配到稀疏双向后，原实测比 p 低 **0.063%**，与真实发行的 **0.074%** 接近，区间仍跨零。给加密双向预测方向逐窗或逐帧真值最优非负幅度，原实测相对 p 的上限分别为 **0.344%** 和 **0.687%**。稀疏双向的相应上限为 **0.233%** 和 **0.466%**。弱方向仍限制收益。 [等能量与离线调幅诊断](directional_42/paired.csv) · [有符号对齐和能量](scores_42/signed_utility.csv)

## 数据覆盖与实际计算

旧密集登记含 16 条实测原件。与现有稀疏训练集合的交集只有三折 **8、7、9 条**，其余实测和全部数值索引保持相同。加密组替换了 **434、452、508** 次实测样本呈现，分别占 **22.60%、23.54%、26.46%**。三折实际训练均访问了全部 **64、56、72** 个允许替换的中段窗。当前结果只覆盖这种有限的加密程度。 [逐步原件和时距安排](fits/42/schedule.csv.gz) · [实际覆盖核验](verified_42/exposure.csv)

复用原切片身份并重新采集 128 个已签发训练窗的内部阶段，Native 速度与旧发报之间最大 RMS 差为 **2.94×10⁻⁵ m/s**。按原件留出的直接速度及首帧种子在原训练样本上重放；再把同一冻结混合接到中段窗，原稀疏 p 的最大重放 RMS 差小于 **4.95×10⁻⁷ m/s**。每个模型 21,154 个训练参数、480 步、3,840 个样本呈现，12 个正式拟合共 **5,760** 次更新。旧窗内部阶段重放用了 512 次离线去噪。实际推理入口仍每窗只用一次原生发报、四次去噪。两档在线核验共 8 次去噪，缓存与实发 RMS 差小于 **3.35×10⁻⁶ m/s**，校正耗时 **85–188 ms**。 [阶段和方向身份](density_capture/receipt.json) · [冻结 p 身份](anchors/receipt.json) · [训练回执](fits/42/receipt.json) · [实发校验](online/measured_42_dense_paired_error_480/receipt.json)

第一次训练在第 1 折的逐点重放容差处中断，保留第 0 折的 1,920 个部分更新和失败日志。随后按物理 RMS 和峰值同时核对重放，使用同一优化设置重算正式流程。候选窗分组、汇总和早期评分错误日志也已保留。 [失败记录](failed_preflight/) · [原件范围初次检查](density_inputs_incomplete_roster.log)

## 扩大来源的实际准备

仅使用此前已投入开发的试验原件，按既有采集边界保留至少 80 个原始帧间隔。额外登记 **30 条原件的 240 个开发窗**，每个折的原件留出后最多可用 192 个。已采集过去字段并用一条四步 Native 轨迹逐窗独立发报。另用 960 次原生去噪完成此批缓存。发报锁定后独立记录对应的监督真值。120 个成对时钟的时间点与全部已有开发速度场核对，无精确内容冲突。新窗口尚未进入本轮训练，独立确认集保持封存。 [待扩大的源覆盖](candidate_coverage/by_fold.csv) · [隔离的原生发报](broader_issued/receipt.json) · [目标及整帧排重](broader_targets/receipt.json)

```bash
source ./env.sh
python capture_density.py
python density_inputs.py
python fit_coverage_density.py --smoke
python fit_coverage_density.py
python score_coverage_density.py
python issue_coverage_density.py --audit
python audit_coverage_direction.py
python verify_density.py
python map_more_source_times.py
python collect_more_observed.py
python issue_more_observed.py
python collect_more_targets.py
```

[实测完整 20 帧 MSE](scores_42/measured_original_1_mse.png) · [相对 Native 的修正率](scores_42/measured_original_1_correction.png)
