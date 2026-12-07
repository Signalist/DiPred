# 20→20 数值圆柱残差修正

扩大训练激励覆盖在较宽激励的留出中段降低了整窗物理 MSE。固定直接预测后追加的可学习递推，在本次测试的各开发面板均退化。神经可信度接近只由源训练窗拟合的时距标量，释放正交速度方向进一步拉高了 MSE。当前没有通过发布强预测和匹配对照的残差隐状态。

## 协议

V 是冻结的三读出 Native-aware 发布预测 `full_ensemble`，H 是相应不调用 DiPred 的纯历史预测。所有新增场修正冻结同一 V 和已有 DiPred，使用 20 帧观测和一次原生四步去噪的完整 20 帧主干预测。每个候选读取相同输入和目标尺度。0.02 秒与 0.04 秒保留原采样，分别计分后等权汇总。下表主指标是逐原件配对、完整 20 帧物理 MSE 降幅，正值表示改善，方括号为按原始文件配对重采样的 95% 区间。原始表另有 Reynolds 组重采样区间。每外折训练窗数固定为 72、80 和 104，所有留出原件及其 Reynolds 组均与当前拟合隔离。四个面板沿用曾开放的开发原件，12 条独立确认仍封存。

## 激励与时间覆盖

| 相同模型的训练变化或参照 | 留出面板 | 三种子 MSE 降幅 |
|---|---|---:|
| 宽激励无回测头相对窄激励无回测头 | 较宽激励中段 | +8.70% [0.63, 13.81] |
| 宽激励有符号头相对窄激励有符号头 | 较宽激励中段 | +8.60% [0.11, 14.08] |
| 宽激励有符号头相对宽激励无回测头 | 较宽激励中段 | −1.59% [−2.80, 0.11] |
| 宽激励无回测头相对 V | 较宽激励中段 | +4.05% [−2.04, 9.91] |
| 宽激励无回测头相对 V | 原激励中段 | −7.45% [−10.32, −4.33] |
| 宽激励无回测头相对 V | 原激励端点 | −11.42% [−18.49, −6.53] |
| 宽激励无回测头混合时间段相对仅中段 | 原激励端点 | +2.41% [−0.33, 5.71] |
| 宽激励无回测头混合时间段相对 V | 原激励端点 | −8.74% [−16.21, −3.90] |
| 宽激励无回测头混合时间段相对 V | 较宽激励端点 | +0.59% [−5.55, 7.66] |

混合训练在同一文件槽内以 38、956 替换 120、700，保留 300、500 和四窗预算。原激励端点在首种子显示 4.69% 的改善，三种子估计缩小且跨零。原激励中段也落后于 V，确认端点外推只能解释部分差距。较宽激励中段的训练覆盖效应在无回测对照中同样存在。持有协议中的普通 SimpleRes 和神经直接头在这些条件下误差较大。混合宽激励无回测头在原端点比 SimpleRes 和该神经直接头分别低 77.85% 和 77.77%，高于 V 的物理 MSE 为 0.00165 对 0.00153 m²/s²。原端点相对 V 的前五帧、末五帧、去窗均、lag1 和 lag4 误差分别高 7.90%、8.48%、7.45%、6.12% 和 7.96%。

[激励配对](score/42_7_109/paired.csv) · [同原件跨时段评价](period/42_7_109/paired.csv) · [双因素配对](time_score/42_7_109/paired.csv) · [原端点 20 帧 MSE 图](time_score/42_7_109/original_endpoints_1_mse.png) · [完整逐帧数据](time_score/42_7_109/curves.csv)

## 固定直接预测之后的残差状态

将宽激励的无回测直接预测 A 固定在第 480 步，训练状态时以内层 Reynolds 组交叉拟合 A。零初始增量逐值相等，第 2 步记录到输入路径梯度。匹配非递推头取得相同原始信息并覆盖同一物理因果窗口。

逐原件配对，种子 42 的有符号递推相对 A 在较宽激励中段、原激励端点、原激励中段分别增加 MSE 17.73%、33.31%、29.35%。相对匹配非递推增量分别增加 1.14%、5.21%、3.65%，后两项的原件区间为 [1.72, 8.46]、[0.28, 6.44]。两者相对 A 都承受明显新增误差。本轮状态结构无法进入扩大预算阶段。相应的幅值、错配、无回测直接增量及动态指标保留在原始表中。

[状态配对](state_score/42/paired.csv) · [物理逐帧记录](state/42/physical_leads.csv.gz) · [训练身份和配置](state/42/definition.json)

## 可信度与独立速度方向

固定宽直接增量 A−V，以神经头学习局部有符号可信度，并可选学习垂直于 A−V 的自由速度场。以同一尺度的真实 20 帧速度 MSE 训练。独立场在每四帧及 8×8 空间块投影，上界诊断另用离线真值匹配幅值。

种子 42 下，神经幅值头相对只用训练原件拟合的时距幅值，在较宽激励中段、较宽激励端点、原激励中段、原激励端点的 MSE 降幅依次为 +0.04%、−0.06%、−0.74%、−1.13%。相对神经幅值头，追加有符号正交方向在四面板分别使 MSE 增加 2.80%、3.12%、3.29%、3.74%。实际拟合的源时距基线在较宽激励中段和端点分别比 V 低 4.00% 与 3.01%，原端点为 −0.08%。真值确定局部幅值时，较宽端点与中段相对 V 的诊断上限为 6.49% 和 8.32%，原端点为 3.30%。这些上限用于定位幅值决策仍有空间。

[神经与幅值配对](orthogonal_score/42/paired.csv) · [真值诊断](orthogonal_score/42/truth_only_diagnosis.csv) · [输出与训练身份](orthogonal/42/receipt.json)

## 发布包与复现

48 个已有宽激励端点从单轨迹归档以登记的索引和逐窗 SHA 重放，排除了封存原件对应张量区域。签发回执先于目标读取。线上以两个时距的真实观测运行原生推理核对归档，最大 RMS 4.96×10⁻⁶ m/s，审计耗费八次原生去噪。对递推和正交头另做四次单轨迹在线复核，每次恰好四步去噪，缓存与运行时预测最大 RMS 6.68×10⁻⁶ m/s，单次 1.50–2.22 秒，首轮含冷启动开销。各训练及计分阶段直接复用固定缓存。三个覆盖种子、三个时间因素种子、一个状态种子及一个可信度种子共记录 67,680 次更新。各结果目录含未平滑训练记录、原始 CSV、权重和哈希回执。逐帧 MSE 与相对 Native 修正率图均使用真实 20 个帧值，尺寸 1500×600。

使用原数值圆柱数据、冻结 DiPred 权重及同一运行环境，从本目录执行以下命令。已有回执的训练结果先校验身份再复用。

```bash
source env.sh
for seed in 42 7 109; do python fit_excitation_coverage.py --seed "$seed"; done
python score_excitation_coverage.py --seeds 42 7 109
python audit_excitation_periods.py --seeds 42 7 109
python fit_fixed_coverage_state.py --seed 42
python score_fixed_coverage_state.py --seeds 42
python replay_coverage_endpoints.py issue
python replay_coverage_endpoints.py target
for seed in 42 7 109; do python fit_excitation_time_factor.py --seed "$seed"; done
python score_excitation_time_factor.py --seeds 42 7 109
python fit_orthogonal_confidence.py --seed 42
python score_orthogonal_confidence.py
python issue_excitation_corrector.py observed.npy forecast.npy --arm mixed_broad_direct --seed 42 --fold 0 --rate 2
python issue_excitation_corrector.py --audit recurrent_signed orthogonal_signed
```

`observed.npy` 使用 `[2,20,32,64]` 物理速度，`--rate 1` 和 `--rate 2` 对应两个已有时距。所有入口是开发用模型。在线回执记录实际运行时延。留出开发结果仍缺独立确认、多几何迁移和改进跨帧动态的证据。

[宽端点签发](endpoints/issue.json) · [目标回执](endpoints/target.json) · [端点复核](endpoints/online.csv) · [推理回执](online.json) · [推理耗时](online.csv)
