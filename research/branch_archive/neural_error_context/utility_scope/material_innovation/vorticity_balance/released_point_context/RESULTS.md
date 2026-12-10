# 发布强预测后的有符号局部误差状态

在同一条 DiPred 轨迹上产生的已发布三读出全频带预测为固定强点。学习的局部回测求解在种子 42 的留出整窗比该点高 **12.12%**。把直接查询的独立修正抵消后，有符号状态的版本仍高 **13.98%**。自由读出的主要差距来自修正能量大于与真实余差的对齐收益。只保留回测导致的输出变化后，平均对齐本身也转负。 [自由读出](score/42/paired.csv) · [状态增量](context_difference/score/42/paired.csv) · [方向分解](direction/summary.csv)

## 发报与匹配训练

沿用同一数值圆柱的六个 Reynolds 组、16 条已用原件和三个原件外折。新补四个未用中段起点，先签发后读训练标签。每个新窗恰好一个 20 帧 DiPred 轨迹、四次去噪，合计 128 窗、512 次新离线去噪。强点 V 是从同一轨迹产生的三个冻结发布读出的物理场平均，训练与外折评分使用同一 V 计算方式。新增 3,840 张向量帧与既有 5,760 张速度帧无完全相同内容。每折实际训练 108、120、156 窗，始终按原件分离。12 条独立确认保持封存。 [数据登记和发报](DATA_RESULTS.md) · [训练覆盖](fit/42/coverage.csv)

在当前 20 帧观察内，先用同一短历史预测器在第 8、12、16 帧形成各四步的有符号回测。用共享神经编码将观测内预测及发布 V 的查询映射到对应的局部状态。内层求解只取观察内误差，外层只优化真实 20 帧物理 MSE。自由版本对照同参数一阶矩、错置回测、空回测；状态增量版本在同一查询下减去零回测状态的解码值，让所有可输出的修正都依赖回测状态。两者分别有 13,987 与 13,985 个可训练参数。自由四臂和状态增量三臂分别走 5,760 和 4,320 次更新。训练从零增量起步，第二步求解器对应的神经参数有非零梯度。 [自由协议](FIT_PROTOCOL.md) · [状态增量协议](DIFFERENCE_PROTOCOL.md) · [自由回执](fit/42/receipt.json) · [状态增量回执](context_difference/42/receipt.json)

## 整窗真实结果

正值表示真实物理 MSE 降幅。整窗先在原件内汇总、每个原件等权、再对两个时距百分比等权。括号是原件配对区间。

| 第 480 步的候选与参照 | 整窗降幅 |
| --- | ---: |
| 自由求解 vs 发布三读出全频带 V | −12.12% [−22.40, −3.73] |
| 自由求解 vs 同容量空回测 | −1.48% [−2.25, −0.70] |
| 自由求解 vs 同容量错置回测 | −0.61% [−1.56, +0.30] |
| 自由求解 vs 同容量一阶矩 | +0.30% [−0.92, +1.38] |
| 状态增量求解 vs 同一发布 V | −13.98% [−23.04, −5.76] |
| 状态增量求解 vs 匹配错置回测 | −0.56% [−3.14, +2.35] |
| 状态增量求解 vs 匹配一阶矩 | +0.08% [−0.95, +1.24] |

第 160 步两个候选已经比分母 V 高 2.25% 和 3.19%。第 480 步合并绝对物理 MSE 约为 0.001726、0.001783 (m/s)²，V 为 0.001534。状态增量相对同窗 Native、SimpleRes、冻结强直接的 MSE 分别低 76.10%、76.35% 和 76.27%，这些收益主要由固定强点已取得。状态增量相对 V 的首帧、前五、末五、去窗均、lag1、lag4 分别高 6.91%、7.10%、13.28%、13.68%、10.50%、16.81%。 [自由逐帧和样本](fit/42/physical_leads.csv.gz) · [状态增量逐帧和样本](context_difference/42/physical_leads.csv.gz)

两个候选使用相同发布强点，采用真值余差 e 与候选变化 d 的 2⟨e,d⟩−‖d‖² 检查瓶颈。在第 480 步同一状态增量权重上，训练文件的整窗分别下降 3.69% 和 9.92%，留出文件分别升高 7.94% 和 20.01%，对齐内积从正变负。自由版本在 0.04 秒留出仍有正对齐约 9.10×10⁻⁵ (m/s)²，实际增量能量约 3.69×10⁻⁴。用未来真值只对已学习方向逐窗选非负比例，保持 [0,2] 范围时，自由方向在快慢时距的上限为 2.58%、3.83%，状态增量对应只有 0.30%、1.38%。该比例仅用于离线诊断。目前的回测编码在训练文件学到的预测方向未迁移到留出原件，继续改变调幅不足以恢复其动态价值。 [离线逐窗](direction/windows.csv) · [方向核验汇总](direction/summary.csv)

## 推理与复现

两个版本各在同一真实原件的两个时距实际发报一次。每窗一次 DiPred、四次去噪，缓存与在线输出 RMS 差小于 7×10⁻⁶ m/s。合计 16 次线上审计去噪，取真值数为零。自由原型的源代码及模型身份保存在本地提交 0ef32eec，当前同一命令可复算其权重。状态增量首次作图缺少已移除的空回测标签，修正图的图例后从同一训练结果重新评分。 [自由入口审计](online.csv) · [状态增量入口审计](context_difference/online.csv) · [初次作图失败](difference_score_plot_rejected.log)

~~~bash
source env.sh
python issue_released.py issue
python issue_released.py target
python fit_operator.py --audit
python fit_operator.py --seed 42
python score_operator.py --seed 42
python fit_operator.py --audit --difference
python fit_operator.py --seed 42 --difference
python score_operator.py --seed 42 --difference
python diagnose_operator.py
python issue_operator.py --audit
python issue_operator.py --audit --difference
python issue_operator.py observed.npy forecast.npy --seed 42 --fold 0 --rate 2 --difference
~~~

曲线使用完整实际 20 帧，图幅均为 1500×600。 [快时距 MSE](context_difference/score/42/point_rate1_mse.png) · [快时距修正率](context_difference/score/42/point_rate1_correction.png) · [慢时距 MSE](context_difference/score/42/point_rate2_mse.png) · [慢时距修正率](context_difference/score/42/point_rate2_correction.png)

## 同原件的时间迁移诊断

另做两臂等预算重训，均只读取四个有检查的中段训练起点。严格臂从其它原件训练。诊断臂按仅含可观察数据的匹配，替换等量训练文件为留出原件的中段，保持评价端点、每步抽样槽、时距、预算和网络相同。第 480 步诊断臂比严格臂的整窗 MSE 低 **13.11%**，原件区间 [8.22%, 17.18%]，Reynolds 组区间 [1.49%, 16.45%]。去窗均及 lag4 比严格臂低 **14.40%** 和 **16.14%**。状态变化对真实余差的合并对齐项从以 V 为分母的 **−1.22%** 变为 **+8.54%**，同时增量能量由 18.03% 降至 11.79%。它在第 480 步仍比 V 高 **3.25%**，第 160 步比 V 低 **0.11%**，两个原件区间均跨零。这个诊断隔离了物理时间段，并允许见到评价原件的其它时段。结果支持跨原件迁移是当前状态的重要瓶颈，仍需让同一部署模型从合法 20 帧识别这个差别。新增 2,880 次优化更新，无新增去噪、无独立确认。 [诊断登记](TIME_TRANSFER.md) · [原件替换表](time_transfer/42/matched_originals.csv) · [配对表](time_transfer/42/paired.csv) · [对齐与能量](time_transfer/42/signed_summary.csv)

~~~bash
source env.sh
python transfer_time_operator.py --seed 42
~~~
