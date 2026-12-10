# 已学纯历史起点之后的 Native 条件修正

把充分学习的纯历史神经预测 H′ 固定为起点后，同容量的 Native 条件全场修正在普通数值圆柱上持续改善整窗物理 MSE。在源留出和旧复放中，优势超过同容量的双纯历史预测以及提供真实 Native 分歧幅值的控制。主要点收益仍能由纯历史的场改进和两点已有互补解释。实测翼型、流固耦合和热对流的对照限制了结论，目前接受的是普通数值圆柱上的条件性证据。

## 同协议比较

下表采用 480 步检查点，对每个原始文件先汇总窗口、采样档和种子风险，再等权汇总文件。三个种子的风险取平均，推理时每个结果仍只有一次发报。相对改善以各列参照为分母，正数表示降低误差。两种源评分用了同一追加读出及不同的上游冻结发报。

| 评价队列 | 原件 | 自由场物理 MSE | 相对 H′ | 相对实发等权 | 相对双纯历史场 | 相对历史方向＋真实 Native 幅值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 普通圆柱，四折内层平衡发报 | 44 | 0.00033209 | +6.60% | +2.43% | +1.72% | +1.67% |
| 普通圆柱，四折三折权重发报 | 44 | 0.00033459 | +5.75% | +1.94% | +1.54% | +1.59% |
| 普通圆柱，旧开发 | 10 | 0.00070414 | +6.37% | +4.02% | +0.73% | +0.51% |
| 普通圆柱，旧数值复放 | 8 | 0.00041194 | +7.53% | +3.85% | +1.73% | +1.52% |
| 受控圆柱，旧数值复放 | 6 | 0.00373010 | +3.59% | +1.32% | +0.88% | +0.83% |
| 实测翼型，旧开发 | 12 | 0.00001672 | +2.90% | +0.29% | +1.79% | −0.01% |
| 实测流固耦合，旧开发 | 8 | 0.00036542 | −1.65% | −8.33% | +2.01% | +2.07% |

普通圆柱相对等幅控制的原件配对 95% 区间在旧开发为 [0.09%, 0.93%]，在旧数值复放为 [0.85%, 1.91%]。旧受控圆柱的同一差值为 [0.58%, 1.18%]，但相对已经发布的 Native 条件点仅为 0.42% [−0.67%, 1.26%]，并且在四折源评分中低于该点和逐提前量标量。实测翼型较同等容量无符号回测改善 1.85%，绝对误差仍高于已测的 FFORMA 式组合 2.94% 和运动可信度组合 2.14%。实测流固耦合的逐提前量标量比 H′ 低 7.97%，已发布的 S 低 10.46%。旧开发的两个 source 面板仍由原生 DiPred 领先。

普通圆柱旧数值复放提供同协议的 Native、SimpleRes、强直接、自由场物理 MSE，依次为 0.00407154、0.00402208、0.00407245、0.00041194。更有辨别力的强参照是同一数据上真实发报的 H′、S、等权、源拟合常数以及两种匹配纯历史读出。全域、双档、检查点、逐种子与绝对风险见评分 CSV。

[四折平衡](scores/source_balanced/paired.csv) · [四折三折权重](scores/source_released/paired.csv) · [旧开发](scores/development/paired.csv) · [旧数值复放](scores/simulation/paired.csv) · [复放绝对值](scores/simulation/absolute.csv)

## 动态和可归因部分

- 旧开发普通圆柱上，相对等权组合，全场自由修正的首帧 MSE 高 4.95%，前五和末五低 2.27%、4.55%，去窗均误差、lag1、lag4 分别低 4.72%、1.19%、4.78%。相对等幅历史方向，去窗均只低 0.05%，lag1 和 lag4 分别高 0.07%、0.26%，平均场误差低 2.86%。旧数值普通圆柱的对应等幅首帧、动态、lag1、lag4 则低 3.17%、0.65%、0.16%、0.38%。
- 以严格纯观测自由场为参照，在 S−H′ 方向分解两种自由场的总风险。在源三折权重发报的普通圆柱上，沿分歧的风险改善为 2.31 个百分点，垂直分量增加 0.43 个百分点，合计改善 1.87%。同一分解在旧数值普通圆柱为 +2.25、−0.49、+1.76 个百分点，在旧受控圆柱为 +1.29、−0.40、+0.89 个百分点。以 H′ 为参照的总改善可含很大的垂直分量，纯观测读出也能产生它。这里推理时给出的场改进和 Native 独立贡献可以分开量化。
- 在旧开发普通圆柱的 30 个同末观测窗口内，核实共同物理时刻的真实速度完全一致。细档 2、4、…、20 与粗档 1、…、10 分别计算。候选相对等幅历史方向低 0.90%、0.65%，相对等权低 4.26%、2.88%。两档的 20 帧整窗评分仍保留。原始轨迹为统计单位。
- 普通数值圆柱上，替换四个回测误差为逐位置等范数的真实观测运动，保持当前 Native 条件后，开发整窗基本相同，旧数值复放反而改善 0.40%。无符号回测同样接近。实际观测给出了可用方向，但现有对照未支持该圆柱的收益来自回测符号记忆或跨步递推。

[方向分解](direction_audit/dev/summary.csv) · [源方向分解](direction_audit/source/summary.csv) · [真实共同物理时刻](common_clock/paired.csv) · [20 帧 MSE 曲线](curves/development_numerical_cylinder_numerical_cylinder_pooled_mse.png) · [相对 Native 修正率](curves/development_numerical_cylinder_numerical_cylinder_pooled_correction.png) · [全图数值](curves/actual_leads.csv)

## 把标量分支和垂直输出分开

固定同一个逐提前量标量点，再加上自由场沿 \(S-H′\) 的垂直分量。直接相加在旧受控圆柱上同时改善标量 1.68% 和自由场 1.04%。对普通圆柱的结果接近自由场，对实测流固耦合仍比标量多错 5.93%。源数据拟合一个垂直分量幅值只能部分缓解实测流固耦合代价，整窗仍多错 2.93%。

保持相同标量点和投影方向，把附加场改为已经重训的纯观测场。再匹配每帧垂直动作的实际 L2 范数，避免把方向替换解释为改幅。在旧受控圆柱，等范数纯观测垂直场比 Native 条件垂直场低 0.45% [0.29%, 0.72%]，比单独标量低 2.12% [1.71%, 2.48%]。旧普通圆柱的相同替换低 0.66% [0.43%, 0.81%]，源三折权重发报低 0.48% [0.29%, 0.67%]。旧开发数值普通圆柱的差值为 0.56% [0.36%, 0.70%]。由 Native 条件标量与纯观测空间场组成的组合仍使用 Native。该对照把垂直场的改善归于合法历史表征，并保留沿分歧使用 Native 的证据。它使用两个独立读出，每个 20,400 参数，部署耗时未单独测量。

[组合协议](COMPOSITION_PROTOCOL.md) · [纯观测方向替换](OBSERVATION_COMPOSITION.md) · [直接组合法四折 CSV](composition/source_released/paired.csv) · [匹配垂直方向的旧复放](composition_observation/simulation/paired.csv) · [匹配垂直方向的源留出](composition_observation/source_released/paired.csv)

## 训练与部署审计

学习目标为直接预测剩余物理误差 y−H′。六组双折源排除权重和四组三折发报在使用前均核对训练原件。第 (j) 外折的训练窗口来自其余三折，每个窗口使用同时排除其原始折和 (j) 的上游模型。外折内层平衡评分使用循环指定的第二个排除折，另行评分使用排除 (j) 的已发布三折上游。总源登记 130 个原件、1040 个窗口。旧开发 474 窗口和旧数值复放 30 原件、240 窗口沿用既有数据。新增独立速度记录开启数为零。所有拟合和复放使用冻结缓存，新增主干去噪数为零。

主线 90 个拟合，第二纯历史上游 6 个拟合，匹配查询 75 个拟合。每个 480 步，共 82,080 次优化更新，每步 8 窗口。新增读出均为 20,400 个参数。模型从零增量开始，用第 2 步非零查询梯度和实际预测记录核对训练。保留 240、480 步和逐更新时间、各帧段损失、动作能量、梯度。三个优化种子共用冻结上游、源划分和观测协议。普通圆柱相对等幅历史方向的优势在源平衡发报从 240 步的 0.81% 增至 480 步的 1.67%，旧数值复放从 0.86% 增至 1.52%，旧开发从 0.67% 降至 0.51%。

独立在线入口核对了一个旧开发输入。Native 路径四次去噪，增量读出约 5.3 毫秒，含前置发报的准备约 2.32 秒。纯历史路径零次去噪，准备约 0.26 秒，读出约 5.6 毫秒。在线与预缓存候选的速度 RMS 差为 2.39 × 10⁻⁵。这是单样本可执行性和耗时记录，吞吐和延迟分布尚未测量。该结构并行读取当前 20 帧预测和观测内误差，未建立自由递推隐状态的收益证据。

[训练协议](PROTOCOL.md) · [双历史对照](TWO_HISTORY_PROTOCOL.md) · [权重和数据登记](issuance/) · [在线记录](live_smoke.json) · [归档核验](verification.json) · [下一轮选择](NEXT.md)

## 复现入口

从本目录执行。上游缓存身份随发报回执使用，实际速度缓存按项目既有路径复用。

```bash
source env.sh
for kind in source development simulation; do
  python -u issue_anchor.py --kind "$kind"
  python -u second_history.py --kind "$kind"
done
python -u fit_anchor.py --seeds 42 7 109
python -u fit_anchor.py --seeds 42 7 109 --deploy
python -u fit_second_query.py --seeds 42 7 109
python -u fit_second_query.py --seeds 42 7 109 --deploy
for scope in source_balanced source_released development simulation; do
  python -u score_anchor.py --scope "$scope" --seeds 42 7 109 --include-queries
done
python -u inspect_directions.py --scope source
python -u inspect_directions.py --scope dev
python -u compose_fields.py
for scope in source_released development simulation; do
  python -u compose_observation.py --scope "$scope"
done
python -u common_clock.py
python -u plot_anchor.py
python -u verify_artifacts.py
python -u infer_anchor.py --smoke /tmp/dipred-anchor-smoke.json
```

单 (1,2,20,32,64) 物理速度张量的独立推理可用 `python infer_anchor.py observed.pt prediction.pt --arm native_free --rate 2`。输入是过去的 20 帧，输出包含预测和原生调用次数。
