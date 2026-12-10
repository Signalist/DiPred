# 固定强组合后的空间残差状态

以已发行的强标量与观测场组合为起点，在相同 480 更新预算下，合法生成的空间状态能稳定改善普通数值圆柱的整窗点预测和动态误差，也能超过同容量、具备完整因果前缀的并行头。充分训练的并行头是关键参照。首种子的 1440 步并行结果在普通圆柱显著改变排序，因此同时完成了相同步数的长预算复核。实测翼型是明显反例，实测流固耦合仍由已有 Native 条件单点领先。独立新原件继续封存。

## 数据、模型与固定参照

固定 seed 42 的强分离组合。其标量来自 H′ 与 Native 条件点，空间分量来自实际纯观测读出的垂直方向，并匹配已经发布的场修正幅值。每个样本只有过去 20 帧和同次的 20 帧 DiPred 预测。前置读出、原生四去噪权重和数据归一化均冻结。已有 130 原件、1040 源窗口，逐原件四折留出。旧开发 474 窗口和旧数值复放 30 原件、240 窗口。当前训练、消融、离线分析和复放复用了已核验缓存。

新增读出为 19,616 个参数。在 8×16 物理网格上用 X 及其内部合法有符号回测初始化空间状态。三种主要读出共享当前帧条件、完整因果前缀注意力、局部门控和保留的当前帧到解码器直接路径。并行读取之前已知特征的因果汇总，单状态和四状态读出读取自身生成的真实状态。四状态根据当前条件读取最近四个状态。各臂从相同的零输出起步，真实样本预检确认下一步后有状态与上下文梯度。完整 20 帧以自身状态展开，未来速度只进入监督。本轮新增正向依据是当前隔离的帧间状态比较。

[协议](PROTOCOL.md) · [在线入口](infer_split_state.py) · [实际参数登记](parameter_inventory.json)

## 三种子 480 更新主表

下表为同一已冻结强组合上的完整 20 帧物理 MSE 改善，点值以每个原件等权计算，三个种子取风险平均。末列为单状态相对同容量并行的独立收益。每次发报只使用一种模型。

| 队列 | 原件 | 并行相对冻结点 | 单状态相对冻结点 | 四状态相对冻结点 | 单状态相对并行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通圆柱，四折发布发报 | 44 | +3.21% | +3.96% | +3.86% | +0.77% |
| 普通圆柱，旧开发 | 10 | +2.48% | +3.42% | +2.95% | +0.96% |
| 普通圆柱，旧数值复放 | 8 | +1.72% | +2.63% | +2.37% | +0.93% |
| 受控圆柱，四折发布发报 | 28 | +0.82% | +1.16% | +1.09% | +0.34% |
| 受控圆柱，旧数值复放 | 6 | +0.24% | +0.63% | +0.44% | +0.40% |
| 数值流固耦合，四折发布发报 | 13 | +1.16% | +1.75% | +1.89% | +0.60% |
| 数值流固耦合，旧数值复放 | 6 | +0.86% | +1.74% | +1.77% | +0.89% |
| 实测翼型，旧开发 | 12 | −4.16% | −4.20% | −5.25% | −0.04% |
| 实测流固耦合，旧开发 | 8 | +0.14% | +0.59% | +1.21% | +0.45% |

单状态相对并行的普通圆柱原件配对 95% 区间在四折发布为 [0.35%, 1.15%]，旧开发为 [0.67%, 1.27%]，旧数值复放为 [0.50%, 1.22%]。旧复放的绝对 MSE 为冻结点 0.000408、并行 0.000401、单状态 0.000397。沿此前发布的更弱 Native 和 SimpleRes 得到的大幅改善仅作为完整基线。实测流固耦合的四状态仍较已发布独立 Native 条件点多错 8.52%。

相对强冻结点，旧复放普通圆柱的单状态首帧、末五、去窗均、lag1 和 lag4 分别降低 8.72%、1.42%、2.10%、0.73% 和 1.39%。总收益为 2.63 个百分点，其中窗均贡献 0.93 个百分点，去窗均动态为 1.69 个百分点。预测波动能量从 0.003970 升至 0.003984，真实值为 0.004323。波动相关从 0.95025 升至 0.95108。实测翼型最早一帧已退化，单状态首帧多错 36.10%，其余动态统计同样有亏损。

[四折平衡](scores/source_balanced/paired.csv) · [四折发布](scores/source_released/paired.csv) · [旧开发](scores/development/paired.csv) · [数值复放](scores/simulation/paired.csv) · [动作与波动](action_summary/simulation/summary.csv) · [20 点 MSE](curves/simulation_numerical_cylinder_opened_simulation_pooled_mse.png) · [20 点相对 Native](curves/simulation_numerical_cylinder_opened_simulation_pooled_correction.png)

## 正对照与机制定位

- 用同一冻结强点扣除后的真实残差做离线正对照。旧普通圆柱持续给出真实上一帧残差时整窗 MSE 低 57.74%，只给真实首帧低 1.14%，用四帧时滞的同一位置真实残差多错 0.80%。旧数值流固耦合的真实上一帧达 93.40%。这些量使用未来标签并且只用于诊断，显示残差具有可用的短时状态，跨域物理误差时距的强度差别也很大。
- 在固定四状态的训练后编码器上，用同一个线性读出预算探测留出粗网格的剩余误差。四折发布普通圆柱上，当前特征加状态较冻结点低 3.71%，同容量的当前特征加并行前缀低 1.91%。数值流固耦合对应 2.46% 与 1.13%。该结果说明预测状态可提高现有信息的可读性，外部观测仍是同一窗口。
- 把四状态查询替换成在每个物理提前量匹配范数的第二纯历史方向，旧普通圆柱复放的整窗 MSE 增加约 0.50%，源发布增加约 0.43%。该对照保持固定的两分支参考与原生幅值，独立贡献指显式原生方向在追加场读出中的作用。实测翼型上替换方向减轻了退化。

[真实残差暴露正对照](visible_residual/simulation/absolute.csv) · [匹配表示探针](representation_probe/source_released/absolute.csv)

## 状态干预、观测支持与保留初态

单种子同权重重置使普通圆柱源发布 MSE 增加约 2.66%，旧数值复放增加约 2.20%。状态参与了模型计算。允许重训重置读出后，源发布和旧数值复放的普通圆柱反而比持久单状态低 0.76% 和 0.42%。在数值流固耦合，单状态比重置重训低 0.32% 和 0.39%，比只切断跨步梯度的重训低 0.52% 和 0.88%。这些是有匹配训练的机制对照。普通圆柱的短预算结果主要支持计算路径有用，数值流固耦合还提供了跨步训练信用分配证据。

保持全部强前置输入，增加两种训练对照，分别以逐位置等范数实测运动和无符号回测代替单状态初始读出的有符号辅助误差。普通圆柱三组的差值都约在 0.12% 以内。旧数值流固耦合的有符号头相对无符号头低 0.13%，与等范数运动基本相同。当前证据支持显式 Native 方向及观测可生成的状态，有符号辅助回测在该架构中的独立点收益仍很小。

直接给两个计算分支每帧提供相同的已学观测初态后，四状态相对并行在普通圆柱源发布低 0.35%，旧数值复放低 0.22%。实测翼型比原四状态改善约 2.74%，仍比冻结强点多错 1.18%。初态保留解释了部分动态差异，尚不足以修复实测转移。

[单状态重训](one_state_interventions/scores/simulation/paired.csv) · [四状态重训](interventions/scores/source_released/paired.csv) · [初态支持对照](observed_support/scores/simulation/paired.csv) · [持续观测通路](persistent_context/scores/development/paired.csv)

## 训练预算对照

单种子的额外预算显示，比较结构前必须先给并行分支充分优化。四状态扩到 960 步后，源发布普通圆柱比等更新并行低 1.66%，却比 1440 步并行多错 3.33%。旧普通圆柱复放的 960 步四状态比 1440 步并行多错 8.65%。旧数值流固耦合的方向相反，四状态比等更新并行低 2.03%，比 1440 步并行低 1.89%。这些追加曲线是一次优化种子的判别，汇总了完整 20 帧和相同冻结锚点。逐步耗时记录能独立复核相对计算代价。

训练从原配对样本调度复现前 480 步重新起跑，以复现 AdamW 的累积状态。原参数断言曾因注意力 Key 偏置的浮点漂移停下。这个偏置给同一查询的全部可见位置加上相同的 logit，softmax 会抵消它。保留已经有效训练的检查点，改用真实速度的逐帧复现来核对两次拟合。另有首次启动的模块路径冲突在读取训练批次前修正。

[追加预算协议](BUDGET_PROTOCOL.md) · [等更新及较长并行](budget/scores/simulation/paired.csv) · [Key 偏置复查日志](budget_recovery/initial_source.log)

## 三种子相同 1440 步复核

三种子都按同一实际原件调度继续比较单状态和并行头。源发布普通圆柱完整 20 帧的绝对 MSE 为冻结强点 0.000333946、1440 步并行 0.000287240、1440 步单状态 0.000276669。并行和单状态分别比冻结点低 13.99% 和 17.15%。单状态比同预算并行低 3.68%，三个优化种子的相对降幅分别为 5.81%、0.79%、4.46%。末五和去窗均误差低 6.08% 和 2.99%，首帧 MSE 高 27.34%。源受控圆柱和数值流固耦合相对同预算并行分别低 2.06% 和 0.57%，数值翼型略高 0.10%。较长训练使普通圆柱的强并行参照显著变好，也保留了可复核的后程状态增益。相同更新次数仍对应不同训练耗时，需一并阅读计时记录。

[等预算协议](LONG_BUDGET.md) · [四折发布等预算原件配对](long_budget/scores/source_released/paired.csv)

旧普通圆柱复放在相同 1440 步下，单状态绝对 MSE 为约 0.000344，比冻结强组合低 15.75%，比并行低 2.76% [0.01%, 5.78%]，末五帧比并行低 3.14%。源留出的 3.68% 区间为 [2.20%, 5.05%]，其首帧对冻结点仍好 2.76%。旧开发的普通圆柱同预算相对并行为 +1.73% [−0.06%, 3.49%]。旧数值流固耦合复放相对并行为 +2.59% [1.58%, 3.44%]。实测翼型的新点比冻结参考多错 6.20%，实测流固耦合多错 2.01%。本轮证据支持普通圆柱的有边界状态贡献，同时保留全部已用转移反例。

[三种子旧复放等预算](long_budget/scores/simulation/paired.csv) · [等预算真实 20 点 MSE](long_curves/simulation_numerical_cylinder_opened_simulation_mse.png) · [等预算真实修正率](long_curves/simulation_numerical_cylinder_opened_simulation_correction.png)

## 成本、部署与复现

本轮有效更新 103,260 次，其中 60 次为正式筛选前的真实小跑。冻结模型、训练和复放零新增去噪。独立在线入口用一个已打开输入的同一条四去噪轨迹验证三种读出，缓存差约 9.45 × 10⁻⁶，完整准备约 2.43 s。1440 步发布头另在真实缓存核对全部逐帧 MSE。该对照零去噪。缓存预热后，在相同硬件的单样本头部中位延迟约为并行 0.76 ms、单状态 2.09 ms、四状态 3.23 ms。将后十帧预测输入反转时，前十帧的追加读出保持一致，重排列同一批原件也保持预测配对。原生 DiPred 为 1,616,872 神经参数，实际 Native 入口载入的神经参数合计 3,997,209，包含试验中复用的已发布参考包装调用和独立的已加载模块。当前训练只更新新增的 19,616 个参数。所有曲线均使用实测逐帧风险，两个预算共 64 张 5:2 图。

[在线四去噪](live_smoke.json) · [长预算部署检查](long_cache_smoke.json) · [预热成本](timing/summary.csv) · [参数登记](parameter_inventory.json) · [核验](verification.json) · [下一项数据与判别](NEXT.md)

复现可从本目录运行，已用上游速度缓存保持原登记。

```bash
source env.sh
python -u fit_split_state.py --preflight
python -u fit_split_state.py --seeds 7 109
python -u fit_split_state.py --seeds 42 7 109 --deploy
python -u visible_residual.py
python -u probe_split_state.py
for scope in source_balanced source_released development simulation; do
  python -u score_split_state.py --scope "$scope" --seeds 42 7 109
done
for experiment in intervene_split_state intervene_one_state persistent_context support_split_state budget_split_state; do
  python -u "$experiment.py" --mode source
  python -u "$experiment.py" --mode deployment
  python -u "$experiment.py" --mode score
done
for seed in 42 7 109; do
  python -u long_state_budget.py --mode source --seed "$seed"
  python -u long_state_budget.py --mode deployment --seed "$seed"
done
python -u long_state_budget.py --mode score
python -u split_action_summary.py
python -u curves_split_state.py
python -u long_curves.py
python -u infer_split_state.py --smoke live_smoke.json
python -u infer_long_split_state.py --cache-smoke long_cache_smoke.json
python -u split_parameter_inventory.py
python -u time_split_state.py
python -u measured_preflight.py
python -u verify_split_state.py
```

1440 步独立入口为 `python infer_long_split_state.py observed.pt prediction.pt --arm one_native --step 1440 --rate 2`。输入为形状 (N,2,20,32,64) 的已观测物理速度张量。
