# 固定标量预测后的空间剩余场

在冻结 DiPred 的 20→20 单轨迹协议下，普通数值圆柱的空间剩余修正能稳定降低固定标量点的整窗物理 MSE。完全相同的投影与空间读出中，显式 Native 条件比纯观测版本进一步改善。相对上轮的强两分支组合，这一方向只在源留出有明确整窗收益。旧普通圆柱、实测翼型和实测流固耦合仍有更强参照。当前结果支持局部机制判断，独立确认集保持封存。

## 冻结端点与覆盖范围

保留 seed 42 的逐提前量学习标量 A，外部原 DiPred、H′、Native 条件点 S 及发报流程均冻结。新头直接最小化真实未来速度与 A 加上新增场之间的完整 20 帧物理 MSE。分离的场头初始化为零，并逐提前量投影到 S−H′ 的垂直空间。每个读取器 20,400 个参数，支路期间冻结标量与上游权重。主线源留出和旧数据复放使用三个新头训练种子，评分平均种子风险。实际每个候选只用一次四去噪 DiPred 发报，无集成。投影对照共同使用实际 Native 方向，只有附加读出的查询或辅助输入变化。

源上游组织沿用已登记的六组双折排除和四组发布发报。完整源登记为 130 原件、1040 窗口。开发 474 窗口和数值复放 30 原件、240 窗口都有历史使用记录。留出整条轨迹，先在原件内汇总窗口和采样档，再等权汇总原件。

## 完整 20 帧风险

表为三个优化种子风险平均、480 步。正数为当前显式 Native 正交场的 MSE 降幅。纯观测场保留实际标量和投影，使用同等参数、有符号观测内回测。最右列是已冻结的等 L2 纯观测垂直场与标量的两头组合，比较使用同一 seed 42 标量发报。

| 原件队列 | 对固定标量 | 对匹配纯观测场 | 对上轮等幅组合 |
| --- | ---: | ---: | ---: |
| 普通圆柱，四折平衡发报 | +3.66% | +0.61% | |
| 普通圆柱，四折发布发报 | +3.08% | +0.58% | +1.03% |
| 普通圆柱，旧开发 | +4.02% | +0.98% | −0.47% |
| 普通圆柱，旧数值复放 | +3.71% | +1.13% | −1.33% |
| 受控圆柱，四折发布发报 | +0.75% | +0.08% | −0.21% |
| 受控圆柱，旧数值复放 | +1.16% | +0.10% | −0.90% |
| 实测翼型，旧开发 | +2.42% | −0.27% | −1.29% |
| 实测流固耦合，旧开发 | −1.18% | +0.18% | +4.58% |

旧实测流固耦合上，已经发布的 Native 条件点 S 仍比新场低约 4.59% MSE。对比该 S，新场多错 4.81%。旧数值普通圆柱上新场相对直接 Corrector 低 89.85%，相对 SimpleRes 低 89.72%。这两个参照的基准误差很高，研究决定以强等幅组合和严格观测对照为主。所有原件、逐档位、两个检查点、逐帧绝对误差及置信区间随 CSV 保存。

相对固定标量，旧数值普通圆柱首帧、末五、去窗均、lag1 与 lag4 分别改善 4.38%、3.61%、3.64%、2.13% 和 3.49%。相对强等幅组合，首帧低 5.40%，去窗均高 2.03%，lag4 高 1.69%，末五高 3.93%。四折发布对强等幅组合的整窗 1.03% 主要来自平均场改善 5.01%，去窗均略多错 0.14%。模型获得了有价值的早段改进，后程动态限制了绝对选型。四种域内运动替换对照与有符号回测场接近，普通圆柱显式 Native 相对纯观测等范数运动的旧复放增益为 1.00%。

[四折平衡](scores/source_balanced/paired.csv) · [四折发布](scores/source_released/paired.csv) · [开发](scores/development/paired.csv) · [数值复放](scores/simulation/paired.csv) · [逐帧 MSE](curves/development_numerical_cylinder_numerical_cylinder_pooled_mse.png) · [逐帧修正率](curves/development_numerical_cylinder_numerical_cylinder_pooled_correction.png)

## 实例内选择的判别

另行拟合 6 组真正双折排除的标量和自由场端点。外折 j 的效用读出训练样本 k 的神经预测器和下层发报均排除 j,k。移动量 Δ 定义为自由场减去实际标量，对候选 A + αΔ 保存可复核的物理误差二次式。每个预测只输出一个窗口混合系数。四个数值组中，允许使用未来真值的离线最优系数相比源拟合固定混合，最大改善在平衡发报为 0.94%，发布发报为 0.60%。合法有符号回测与同容量无符号控制的最大绝对差值约为 0.02%。在四折发布普通圆柱上，有符号系数相对源固定量增加 0.12% MSE。该判别将整窗单自由度混合的局部上限与状态识别区分开，当前优先投入实际空间残差。

[双折排除组织](UTILITY_PROTOCOL.md) · [平衡发报效用](utility_scores/balanced/paired.csv) · [发布发报效用](utility_scores/released/paired.csv)

## 方向、时间对应与回测误差

保持实际标量和投影，在 seed 42 中同容量重训了等范数三类方向查询。普通圆柱四折发布发报的正确 Native 条件场相对均值方向、倒序方向分别低 0.32% 和 0.29%，lag4 低 0.46% 和 0.45%。旧数值复放对应整窗差为 0.38%、0.58%，lag4 为 0.62%、0.80%。把有符号辅助回测换成逐位置等范数的实际观测运动，在四折发布反而改善 0.14%。此处的时间对应指整段预测可合法读取时，每个提前量读到的真实方向关系。

同样匹配每帧范数时，真实原生四去噪 DiPred 方向替代已处理的 Native 方向后，普通圆柱四折发布相对纯历史第二点改善 0.30% [0.12%, 0.49%]，旧开发改善 1.35% [1.15%, 1.55%]，旧复放改善 1.46% [1.03%, 1.76%]。原生查询在旧开发和旧复放低于已处理查询 0.67% 和 0.79% MSE，且仍比上轮强等幅组合高 0.59% 和 0.80%。实测流固耦合的同一原生方向替换高于已处理查询 2.27%，高于已发布独立点 S 7.11%。原生方向结果是单种子的有用信号，尚未作为主要部署变体。

[时间与匹配方向结果](query_scores/source_released/paired.csv) · [原生方向旧复放](raw_direction_scores/simulation/paired.csv) · [原生方向真实开发反例](raw_direction_scores/development/paired.csv)

## 交叉拟合的负结果及原因

训练内固定标量的两折排除替代在普通圆柱显著改变原件的训练残余风险，例如外折 0 的训练标签 MSE 平均高 0.46%。实际部署端点固定时，两个正交模型在所有评分组上的最大配对点变化小于 0.00004%。若训练标量从 A₁ 改为 A₂，A₂−A₁ 位于发报分歧方向。新场与该方向正交，平方误差新增项与新场参数无关。在固定每样本损失尺度下，投影后的梯度只受垂直真实误差影响。这个性质定位了当前架构为何对标量拟合暴露不敏感。

追加未投影的纯观测同容量对照，交叉拟合在旧普通圆柱低约 0.20% MSE，在源发布普通圆柱高约 0.13%，实测翼型高约 0.95%。训练残差来源可以影响能沿两点差修正的读出。收益小且有反转，当前保留为诊断。

[训练暴露协议](CROSSFIT_PROTOCOL.md) · [正交留出](query_scores/source_balanced/paired.csv) · [非投影留出](crossfit_free/scores/source_released/paired.csv) · [非投影实测](crossfit_free/scores/development/paired.csv)

## 训练与在线核验

主线 75 个匹配拟合，效用端点 12 个，时间方向 15 个，真实端点替换 10 个，交叉拟合正交 10 个、非投影 5 个。每个拟合 480 次更新，共 60,960 次有效优化，训练复放零新增原生去噪。初始正交通路的标量重放加回了错误参考点，完成的两份训练日志明确标为无效，另有 960 次更新不进入统计。修复后用 H′ 加回真正的双折排除标量预测。原生方向的开发复放另核对了 474 个既有 Native 缓存输入、目标内容哈希及发报边界，保留原本训练权重。

独立推理入口在一个旧开发样本用四次原生去噪。在线新增场与缓存部署输出的物理速度 RMS 差为 2.00 × 10⁻⁵。并行训练期间准备耗时约 27.0 秒，新增读出约 21 毫秒，这两项仅记载该次实测。保留 36 张 5:2 的真实 20 点曲线、240/480 检查点和逐步优化记录。独立确认集仍封存。

[在线记录](live_smoke.json) · [归档核验](verification.json) · [剔除日志](invalid_crossfit_pilot/receipt.json) · [下一轮](NEXT.md)

## 复现

在本目录加载冻结上游的缓存环境后运行。已打开的真实速度仍由项目本地缓存管理。

```bash
source env.sh
python -u train_scalar.py --seeds 42 7 109
python -u train_scalar.py --seeds 42 7 109 --deploy
python -u issue_utility.py --mode pairs
python -u issue_utility.py --mode release
python -u score_utility.py
python -u fit_query_controls.py
python -u fit_query_controls.py --deploy
python -u fit_substitute.py
python -u reproduce_substitute.py
python -u crossfit_center.py
python -u crossfit_center.py --deploy
for scope in source_balanced source_released development simulation; do
  python -u score_scalar.py --scope "$scope" --seeds 42 7 109
  python -u score_query_controls.py --scope "$scope"
done
python -u score_raw_field.py
python -u crossfit_free_control.py
python -u plot_scalar.py
python -u infer_scalar.py --smoke /tmp/di-pred-scalar-online.json
python -u verify_scalar.py
```

独立部署入口为 `python infer_scalar.py observed.pt forecast.pt --arm native_signed --rate 2`。输入张量为 (N,2,20,32,64) 的物理速度，输出包括预测、冻结标量和原生去噪次数。
