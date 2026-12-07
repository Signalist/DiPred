# 固定首帧的独立残差状态

在冻结原 DiPred 和已发直接序列的 20→20 实测任务中，独立空间状态消除了联合训练损伤首帧的问题。原实测小幅支持跨帧更新，扩展面板和旧 Poitiers 未复现。普通直接、并行和递推三个头都随训练量增加而改善。保留主要正信号和跨面板反例，12 条独立确认原件保持封存。

## 数据和主比较

原、扩展实测分别为 16 条原件 64 窗和 8 条原件 32 窗，实际时距 .02、.04 秒。相同训练窗口在四外折实际覆盖 228、232、244、208 窗，每步 8 窗。只用经严格 Reynolds 内层留出得到的直接点和首余差训练新头，评价外折不见该原件及同组原件。原 DiPred 的 [99,66,33,0] 四步、归一化和一轨迹协议维持。首帧输出是上一轮合法发行，所有新头的评价首帧物理速度逐点相同。从精确零增量开始训练，第 2 步监测到状态、时间更新和解码梯度。使用完整 20 帧物理预测 MSE，固定尺度 0.1 m/s。 [实测与初态回执](fits/main/42/definition.json) · [完整物理分项](score/42_7_109/file_scores.csv)

| 三种子 480 步的整窗相对降幅 | 原实测 | 扩展实测 |
| --- | ---: | ---: |
| 递推相对 Native | +44.95% | +35.75% |
| 递推相对 SimpleRes | +44.75% | +34.74% |
| 递推相对冻结强直接点 | +2.67% | +2.09% |
| 递推相对只修首帧 | +2.42% | +1.94% |
| 递推相对源联合五方向 | +0.32% | +1.00% |
| 递推相对同容量并行 | +0.40% | −0.26% |
| 递推相对等能量运动初态递推 | −0.03% | +0.29% |
| 递推相对同参数即时直接 | +0.60% | +0.37% |
| 并行相对同参数即时直接 | +0.20% | +0.62% |

递推相对原面板并行的原件区间为 [0.10%, 0.68%]，去窗均误差降 **0.27%**，lag1 降 **0.23%**。扩展两项区间跨零。递推相对即时直接的原面板原件区间为 [0.22%, 0.98%]，扩展区间跨零。扩展仅并行明显胜即时，两面板没有统一结构优势。递推相对源联合比较的整窗在各面板均缺双重区间支持，可分的原面板动态降幅为 0.87%。 [匹配并行、状态重置、强参照](score/42_7_109/paired.csv) · [同参数即时直接](direct_control/score/paired.csv)

同权重每步复位与完整递推在原面板的差低于 0.05%，扩展复位点估计更低。跨步梯度切断保留同权重前向逐点相同；另行训练后，完整回传相对截断在原面板低 **0.34% [0.005%, 0.68%]**，扩展高 **0.35%** 且区间跨零。后续每步到源初态的直接梯度依然可用，这个干预只截断通过上一状态的间接梯度。原面板的增益有跨步训练信用成分。等运动状态重训在原面板保留相当效果，独立归因于首误差方向的证据不足。新状态的完整记忆效用等于两倍真残差有符号对齐减去增量能量，分项与物理 MSE 相差小于 10⁻⁸ (m/s)²。 [跨步梯度复验](credit_score/paired.csv) · [同权重作用分解](score/42_7_109/causal_utility.csv)

## 长预算与机制

种子 42 到 960 步时，递推相对源联合五方向在两面板降 **5.61% 和 3.80%**，并行降 **3.69% 和 4.38%**，即时直接降 **4.06% 和 3.99%**。相对并行的递推增益为原面板 +1.99%、扩展 −0.61%，原件与组区间均跨零。原面板递推的动态误差相对并行低 **2.19% [0.72%, 4.20%]**。相同训练开始点在四组同次延长中均改善。重新发行独立重复的前 480 步时最大单帧 MSE 差约 2.28×10⁻⁷ (m/s)²，最大的窗平均相对差约 **0.00127%**。首次逐条过严的数值判据失败并保留日志。完整 480/960 变化用同一次训练检查点计算，避免把微小后端数值差当成结构作用。 [同次训练比较](budget/within_run_extension.csv) · [重复起点差异](budget/repeat_start_drift.csv)

三种子 960 步完整配对如下，括号中的区间以原件为抽样单位。

| 递推相对参照 | 原实测 MSE 降幅 | 扩展实测 MSE 降幅 |
| --- | ---: | ---: |
| 源联合拟合 | +5.17% [+3.63%, +7.06%] | +5.25% [+1.22%, +9.29%] |
| 匹配并行 | +1.94% [+0.10%, +3.80%] | +1.26% [-0.25%, +3.62%] |
| 同参数即时直接 | +1.67% [-0.07%, +3.55%] | +2.09% [-0.45%, +5.00%] |

相对源联合拟合的去窗均动态误差降幅分别为 +4.33% [+2.40%, +6.54%] 和 +1.33% [-1.16%, +4.19%]。三个种子长预算均保留逐原件和分组区间，研发面板中的相对结构效果需要和旧设施单独看。本轮合计 88,320 次正式更新，较早的 65,280 次和长预算追加 23,040 次都包含在内。 [长预算完整物理表](long_replication/score/paired.csv) · [逐种子](long_replication/score/seed_paired.csv) · [长预算 20 帧曲线](long_replication/score/measured_original_1_mse.png)

## Native 增益的路径

复用强已发直接和首点，只清除新后续头的 Native 差轴及查询通道进行匹配重训，完整头相对该组的两面板差为 **−0.095% 和 +0.058%**，区间跨零。严格纯历史条件额外重拟合 12 个内折首帧的训练状态，确保直接、首帧和新增后续均不读 Native。相对该组，完整 Native 路径整窗低 **1.22% 和 1.92%**，两类区间都为正。只保留上游 Native 的组低 **1.31% 和 1.87%**。总体确实利用了 Native，测得作用主要由上游预测保留，当前后续状态额外直接利用 Native 的证据仍不足。 [真正纯历史和通道剥离](native_route/paired.csv) · [首帧历史重建回执](native_route/receipt.json)

## 空间细节和已用外域

在 0.12 秒内排除首帧，离线将块平均部分替换为逐窗等能量真实方向，使后续风险降低 **5.91%–13.72%**。只替换块内剩余方向则低 **4.33%–6.97%**。将两个合法分量分别拟合只比原未拆分源联合低 **0.036% 和 0.002%**。对保留全部 4×4 子像素位置的神经状态，实际对齐组相对同规模错配整窗为 **+0.091% 和 −0.044%**，相对真实运动细节为 **+0.032% 和 −0.005%**。同权重去掉细节也没有恶化两个面板。离线余量确实包含高空间频率，当前合法编码没有稳定提取该余量。 [空间尺度诊断](spatial_diagnostic/interval_paired.csv) · [块内位置重训](detail/score/paired.csv)

三个源定义的工况指标在同一圆柱几何中检验。按原件内部可直接配对的数量小，尤其扩展面板每项常只有两条，原和扩展的块内份额方向也可相反。当前这些观测量不能承担可推广门控。 [源阈值](regime_diagnostic/source_thresholds.csv) · [原件内配对](regime_diagnostic/within_originals.csv)

旧 Poitiers 使用已经开封的 5 条 35 窗，实际 .10 秒，按原 .04 秒模型等效时距重播。并行、递推分别相对冻结直接点低 **4.83%、3.78%**，递推相对并行高 **1.11% [0.36%, 2.91%]**。二者相对普通岭的整窗升幅为 0.86%、1.97%，区间均跨零。全部预测发行先于隔离标签读取。 [旧实测压力对照](poitiers/paired.csv)

## 复现和运行

递推、并行与即时直接各 16,790 个新增训练参数，块内模型 14,886。A100 上单窗口只计后续头时，递推中位约 1.86 ms、并行 0.79–0.84 ms、即时直接 0.67–0.71 ms。完整独立入口在两个已用真实观测上共 8 次原生去噪，零未来字段，复发最大 RMS 差 6.69×10⁻⁶ m/s。报告了实际共享发行与观察特征耗时。 [匹配头延迟与参数](readout_benchmark/latency.csv) · [单轨迹复发](online/receipt.json)

[原实测快档 20 帧 MSE](score/42_7_109/measured_original_1_mse.png) · [原实测快档相对 Native 修正率](score/42_7_109/measured_original_1_correction.png) · [扩展实测慢档 20 帧 MSE](score/42_7_109/measured_expanded_2_mse.png) · [扩展实测慢档相对 Native 修正率](score/42_7_109/measured_expanded_2_correction.png)

    source env.sh
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    for seed in 42 7 109; do
      python fit_private.py --seed "$seed"
      python fit_private.py --tag credit --arms recurrent_stop --seed "$seed"
    done
    python score_private.py --seeds 42 7 109
    python score_private_credit.py
    python fit_direct_control.py --seeds 42 7 109
    python score_direct_control.py
    python decompose_state_scale.py
    python fit_detail.py
    python score_detail.py
    python fit_native_route.py
    python budget_private.py
    python score_budget_resume.py
    python replicate_long.py --seed 7
    python replicate_long.py --seed 109
    python score_long_replication.py
    python regime_private.py
    python replay_private.py
    python benchmark_private.py
    python issue_private.py --audit
    python issue_private.py --input observed.npy --output forecast.npy --rate 1 --arm parallel_seed

源联合参照、强直接和普通岭继续作为竞争方法。只有有符号方向、强比较及两个已用面板上的整窗同时通过复验，再冻结模型打开独立确认。
