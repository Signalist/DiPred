# 数值圆柱中 DiPred 窗均与帧间输入的独立作用

在同一个冻结纯历史三读出平均上，DiPred 的帧间变化对 0.04 秒开发组的匹配读出有可复算信号。三种子去窗均 MSE 降 **3.51%**，四帧增量 MSE 降 **5.94%**。按 Reynolds 组重采样的区间仍跨零。全部新头的整窗性能仍低于实际最强已发布的三读出全频带预测。 [三种子配对](score/42_7_109/paired.csv)

## 固定参照和信息流

16 条已有开发使用史的数值受控圆柱原件，三个 Reynolds 外折。预先登记的 64 个端点窗用于外折评价。训练组复用上一阶段的额外 128 个中段窗，每条训练原件共六个起点、两种真实时距。三折分别有 108、120、156 个训练窗和 28、24、12 个留出窗。所有臂共用已发布的纯历史物理场平均作为加回点，原冻结读出种子为 42、7、109。与 Native 匹配的查询参照为纯历史种子 42。中段主干沿用缓存，新发历史部分实际执行零次 Native，发报时未取真实未来。12 条独立确认原件仍保持封存。 [预登记](PROTOCOL.md) · [历史发报账本](history_windows.csv) · [输入身份](history_issue.json) · [训练原件](fit/42/coverage.csv)

同一个并行神经读出与同一个 21,542 参数规模。四格只改变查询中窗均和去窗均两项分别来自 Native 或历史，仍向所有臂提供相同的过去速度与合法短回测。零初始化输出严格复现冻结历史，正式训练第二步的查询及短回测分支有非零梯度。每次更新四条原件、每条两种时距，保存 160、480 步。三种子主四格共 17,280 次更新，两个去回测追加对照共 8,640 次更新。训练目标均是完整物理场 MSE。 [单种子回执](fit/42/receipt.json) · [三种子登记](REPLICATION.md) · [去回测登记](SUPPORT_CONTROL.md)

## 动态效应与强参照

下表是 480 步三种子平均。正值表示相对参照的 MSE 降幅。快慢先独立等权原件，再等权汇总。区间是原件或 Reynolds 组的配对重采样。

| 比较 | 0.02 秒 | 0.04 秒 | 合并 |
| --- | ---: | ---: | ---: |
| Native 动态查询 vs 历史查询，整窗 | −1.66% | +3.93% | +1.14% |
| Native 动态查询 vs 历史查询，去窗均 | −1.78% | +3.51% | +0.87% |
| Native 动态查询 vs 历史查询，lag4 | −0.90% | +5.94% | +2.52% |
| 全 Native 查询 vs 仅 Native 窗均，整窗 | +3.88% | +3.76% | +3.82% |
| 全 Native 查询 vs 历史查询，整窗 | +0.25% | +4.51% | +2.38% |
| 全 Native 查询 vs 冻结纯历史三读出，整窗 | −9.56% | −12.05% | −10.80% |
| 全 Native 查询 vs 冻结全频带三读出，整窗 | −26.75% | −20.20% | −23.47% |
| 冻结全频带 vs 冻结纯历史，整窗 | +13.56% | +6.78% | +10.17% |

0.04 秒动态查询对历史查询的整窗、去均、lag4 三项原件区间分别为 [1.52%, 5.86%]、[1.39%, 5.47%]、[2.14%, 8.89%]，按组均跨零。去均三个种子分别下降 3.28%、1.98%、5.18%。限制两种时距使用实际相同的十个物理未来时刻后，0.04 秒的整窗式配对降幅为 7.06%，0.02 秒对应差值为 −1.60%。时距差别在同一未来截止时间上仍存在，前缀采样和物理覆盖同时改变，尚不能单独归因。第 160 步的慢时距整窗优势只有 0.79%，而使用全 Native 的读出在同一 160 步已比冻结历史高 4.06%，到 480 步差距扩大。 [逐文件结果](score/42_7_109/file_scores.csv) · [共同物理时刻](score/42_7_109/common_leads.csv.gz) · [输入差中差](score/42_7_109/factorial.csv)

全 Native 头的合并物理 MSE 是 0.001875 (m/s)²，全频带三读出 0.001534，纯历史三读出 0.001685。全 Native 头相对同窗 Native、SimpleRes、冻结强直接、普通岭分别低 74.55%、74.81%、74.72%、50.78%。相对发布全频带三读出，首帧高 66.07%，末五帧高 24.08%，lag4 高 19.60%。已发布全频带三个读出共享一条原生 DiPred 轨迹。其优势来自可部署的物理输出。 [全对照逐帧值](fit/42/physical_leads.csv.gz) · [配对主指标](score/42_7_109/paired.csv)

## 回测贡献与复现

0.04 秒中去掉短回测后，动态查询相对匹配历史查询仍使去窗均误差下降 2.71%、lag4 下降 4.45%。恢复回测令该动态头的去窗均误差再降 0.78% [0.04%, 1.53%]，整窗误差升 0.33%，区间跨零。差中差的去均误差绝对减少 1.7×10⁻⁵ (m/s)²，区间约 [0.5, 3.4]×10⁻⁵，整窗差中差区间跨零。合并两时距直接比较动态头，有回测版整窗高 1.70% [0.09%, 3.19%]。现有帧间信号主要可由 Native 动态输入和匹配读出获得，回测是否能独立改善整窗仍待证实。 [去回测逐种子配对](no_support/score/42_7_109/paired.csv) · [差中差](no_support/score/42_7_109/interactions.csv)

真实入口在一个原件、两种时距各核验一次，Native 动态臂每窗四次原生去噪，纯历史臂零次。独立入口相对缓存的最大 RMS 差小于 9×10⁻⁶ m/s，在线未取未来，中段历史扩展与全部训练未追加去噪。最初环境重复载入与 Python 同名模块在开始训练前退出。环境改为单次加载并为签发模块使用独立名称。去回测评分首次用错了带对照的分解表，已对同一权重完成重算。 [在线开销和误差](online.csv) · [导入记录](audit_import_collision.log) · [分解初试日志](support_score_decomposition_rejected.log) · [重算回执](no_support/score/42_7_109/receipt.json)

~~~bash
source env.sh
python native_components_history.py
python fit_components.py --audit
for seed in 42 7 109; do python fit_components.py --seed "$seed"; done
python score_components.py --seeds 42 7 109
python observed_support_control.py fit --seeds 42 7 109
python observed_support_control.py score --seeds 42 7 109
python issue_components.py --audit
python issue_components.py observed.npy forecast.npy --fold 0 --rate 2 --seed 42 --arm native_dynamic
~~~

图幅均为 1500×600。每条曲线用实际第 1–20 帧误差。 [快时距 MSE](score/42_7_109/components_rate1_mse.png) · [快时距修正率](score/42_7_109/components_rate1_correction.png) · [慢时距 MSE](score/42_7_109/components_rate2_mse.png) · [慢时距修正率](score/42_7_109/components_rate2_correction.png)
