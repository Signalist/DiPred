# 观测内同目标辅助预测

共训练三折 960 步。每个真实窗口在共同的第 8、9、10 个过去采样时刻构造 1、2、4 步辅助预测。每个辅助器只读目标之前的真实速度。扰动其截止位置之后的全部观测，九路预测均逐值不变。共同误差与预测分歧相加可重建各个起点的实际误差。改变该验证时刻的已观测标签时，分歧保持不变。 [协议](PROTOCOL.md) · [因果输入日志](smoke.log) · [训练回执](auxiliary/receipt.json)

原实测已使用原件上，1、2、4 步辅助预测的速度 MSE 相对持久性降低 **52.62%、59.59%、67.06%**。四个数值面板上的对应降幅为 **79.94%–81.08%、80.33%–80.99%、73.19%–74.06%**。两档主任务采样在这里共用可逐值核对的 0.04 秒过去序列，所以两档辅助结果重合。评价对象均为当前已观测的速度。 [按原件和提前量汇总](auxiliary/observed_summary.csv) · [逐原件原始数据](auxiliary/observed_scores.csv)

## 真实未来预测及三种子

在冻结 DiPred 一次 20 帧四步发报以及强双专家 p 的条件下，新增头学习自由速度增量。每个模型 21,154 个可训练参数，三折分别从 416、392、376 个真实训练窗匹配抽取样本。四种初筛操纵均从 p 逐值启动。以下风险各时距先按原件等权，第二步共有物理查询、共同误差及位置处理取得梯度。每个留出窗口的 20 帧均保存。 [预测协议](FORECAST.md) · [单种子完整配对](score_42/paired.csv) · [训练身份](corrector/42/receipt.json)

三种子下，读取共同有符号误差的自由头在四个数值面板相对 p 的整窗物理 MSE 下降 **16.22%–20.28%**，原实测上升 **4.60%**。它在原实测相对只读原有历史及辅助预测分歧的同容量臂低 **0.089% [−0.083%, +0.193%]**。四个数值面板的差为 **+0.096% 至 +0.221%**，组区间均跨零。第 2–20 帧的结果保持同一方向。有符号共同误差无法解释自由头的大部分数值增益。 [三种子完整配对](score_replication/paired.csv) · [逐种子数据](score_replication/) · [逐原件绝对误差](score_replication/file_scores.csv)

在四个数值面板，以匹配的历史查询替换新增头显式 Native 查询后，三种子误差比原查询高约 **0.17%–0.92%**，两组 Reynolds 区间确立正效应。各方法的冻结 p 共享同一次 Native。把新增辅助预测分歧换成真实已观测的速度差，原查询的数值优势只有 **0.17%–0.47%**，在一个数值面板区间排除零。原实测两种替换都没有恢复相对 p 的预测收益。 [信息替换登记](ATTRIBUTION.md) · [三种子相同强点比较](score_replication/paired.csv)

## 跨介质失效的定位

原实测有符号臂的新增能量约占 p 风险 **5.58%**，两倍真实对齐仅 **0.94%**。数值面板的能量为 **20.07%–22.64%**，两倍真实对齐为 **37.37%–41.62%**。给混合训练的方向逐窗真值选非负幅值，原实测的 MSE 降幅上限约 **0.40%**。同一方向允许逐帧拟合幅值，上限约 **0.78%**。这些分数仅用于离线识别可校准程度。 [动作分解](score_42/signed_utility.csv) · [逐帧及逐窗真值上限](component_diagnostics/paired.csv)

按来源原件与采样档的训练 p 风险归一化，原实测完整 MSE 的劣势从 **4.64%** 缩至 **2.53%**，数值增益仍为 **14.62%–18.80%**。只对同批实测窗监督，原实测仍高 **2.11%**，数值误差高 **1.21%–6.83%**。旧已用普瓦捷的四种冻结网络均未超过 p。自由有符号臂退化 **5.83%**，来源配平后仍退化 **4.67%**。训练尺度解释了原实测退化的一部分。实际差距仍包含跨原件方向对齐。 [训练尺度对照](score_controls/paired.csv) · [缩放原始数据](source_risk/source_scales.csv) · [旧设施冻结发报与计分](old_facility/issue.json) · [旧设施配对](old_facility/paired.csv)

## 预测组合的强基线与正交动态余量

从同容量自由头的实际输出分解，预测分歧张成分量在数值面板已能使整窗 MSE 相对 p 降 **19.46%–22.76%**。仅加原已训练自由头的正交分量反而使数值 MSE 高 **2.40%–3.11%**。重新训练两个受限输出头后，按下表得到明显不同于简单调幅的结果。 [原始分解](component_diagnostics/paired.csv) · [独立重训登记](SUBSPACE.md) · [实际强参照与匹配控制](score_subspaces/paired.csv)

| 方法，seed 42 | 原实测相对 p 的完整 MSE 降幅 | 四个数值面板 |
| --- | ---: | ---: |
| 源拟合的提前量线性组合 | −1.36% | +2.10% 至 +5.61% |
| 学习型预测分歧组合 | −4.40% | +21.82% 至 +25.26% |
| 单独重训的正交余量 | −0.50% | +0.98% 至 +1.42% |

数值中的学习型分歧组合比同容量自由头低 **5.85%–6.74%**，比强直接神经预测低 **32.12%–35.27%**，比普通学习逐提前量组合低 **29.73%–31.60%**。原实测相对普通学习逐提前量组合的 MSE 高 **0.79%**，且绝对误差仍高于 p。学习型分歧组合成为当前数值归因的更强参照。 [各参照的物理 MSE](score_subspaces/absolute_scores.csv) · [完整配对](score_subspaces/paired.csv)

把独立训练的正交余量叠加到新强分歧组合后，数值整窗 MSE 再下降 **1.32%–1.92%**，去窗均动态下降 **0.64%–1.28%**。只保留其去均后再投影的部分，数值整窗下降 **0.81%–1.33%**，去窗均动态下降 **0.63%–1.23%**。原实测相对分歧组合的动态误差高 **0.31%**。该组合只验证了单种子已用开发范围，独立确认仍封存。优先保留数值强学习组合为参照。接下来在该强点后检验正交动态在真实数据上的合法方向，避免将预测再组合的数值收益记作残差状态机制。 [组合与分段对比](subspace_composition/paired.csv) · [实际增量逐帧](subspace_composition/signed_leads.csv.gz)

## 独立推理和复现

本轮完成 **28,800** 次真实未来预测的训练更新，复用前期已核验的 960 次观测内辅助更新。独立入口对两个实测时距各发一次，保留四个原生去噪步骤 99、66、33、0，测得最大速度 RMS 差为 **3.47×10⁻⁶ m/s**。发报读取零个未来帧。一次汇总脚本遇到同名模块选择，改用唯一来源后重算全部比较。 [单轨迹发报回执](online/measured_42_diagonal_signed_480/receipt.json) · [首次汇总失败](replication_score_import_rejected.log)

```bash
source env.sh
python fit_observed_diagonal.py --smoke
python fit_observed_diagonal.py
python fit_diagonal_correction.py --smoke
python fit_diagonal_correction.py
python score_diagonal.py
python fit_source_risk.py
python fit_query_controls.py
python score_controls.py
python audit_components.py
python fit_subspaces.py
python audit_subspace_composition.py
python replicate_core.py --seed 7
python replicate_core.py --seed 109
python score_attribution.py replication
python score_attribution.py subspaces
python replay_diagonal.py
python issue_diagonal.py --audit
python verify_forecast.py
```

单窗入口 `python issue_diagonal.py --input observed.npy --rate 1 --output forecast.npy`。输入为过去物理速度，形状 `(2,20,32,64)`。逐帧图覆盖 1–20 帧，尺寸为 1500×600。 [原实测 MSE](score_replication/measured_original_1_mse.png) · [原实测修正率](score_replication/measured_original_1_correction.png) · [数值强参照 MSE](score_subspaces/original_endpoints_1_mse.png) · [数值强参照修正率](score_subspaces/original_endpoints_1_correction.png)
