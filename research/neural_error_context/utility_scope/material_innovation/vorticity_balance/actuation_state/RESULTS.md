# 外迫状态与强 DiPred 预测的局部振荡修正

在 16 条实测开发原件、64 个窗口与三种子上，从真实观测终点连续建立的振荡读出相对冻结强混合 p 的全 20 帧物理 MSE 降低 **0.360% [0.113%, 0.537%]**。首帧降低 **0.031%**，末五帧降低 **0.733%**，去窗均降低 **0.459%**，lag4 降低 **0.310%**。前五帧整体仍高 **0.057%**。每个种子的整窗降幅分别为 **0.405%、0.358%、0.319%**。区间由 6 个 Reynolds 原件组配对重采样。相对固定幅值的同向修正仅低 **0.034% [−0.051%, +0.143%]**，增量的可学习部分仍缺独立收益。 [三种子配对](boundary_replication/pooled.csv) · [逐种子](boundary_replication/by_seed.csv)

## 频率辨识与真实时钟诊断

组外 20 帧预测外迫频率的 MAE 为 **0.0876 Hz**，相对源均值的 **0.1591 Hz** 更低。快档真实顺序、时间置乱、活动量依次为 **0.1018、0.1003、0.0893 Hz**；慢档则为 **0.0734、0.0977、0.1062 Hz**。慢档真实时序比置乱低 **0.0243 Hz [0.0142, 0.0358]**。三个外折内部严格排除对应 Reynolds 组选择频率读出系数。沿用冻结 p 时，直接改检索时钟只有 240 步的 +0.394%，到 480 步为 −0.170%；换真实档案频率后只比估计频率低 **0.0098 个百分点**。在该头里，单靠频率估计误差无法解释修正收益很小。 [频率与配对区间](phase_scores_42/frequency_pairs.csv) · [真实时钟诊断](phase_scores_42/paired.csv)

在另外 8 条已用的外迫端点原件、32 窗上，所有原件均未进入频率拟合，四个 Reynolds 组却已被三个频率模型观测。冻结三个读出后等权重放，顺序估计为 **0.189 Hz**，活动量估计为 **0.133 Hz**，存在可观的频段外推代价。这里只评了频率，尚无该面板的完整速度结果。 [文件留出同组重放](expanded_frequency/metrics.csv)

## 波形方向、纯缩幅对照和观测端点

从真实过去拟合正弦和余弦系数。固定幅度时，合法估计频率构造的方向比 p 低 **0.302% [0.120%, 0.437%]**，比固定频率低 **0.303% [0.007%, 0.360%]**。除去原两个预测分歧以及局部 p 动能方向，真值辅助局部系数保留的上限为 **3.997%**，常频为 **3.660%**，观测反序为 **2.548%**。这些上限只用来检查形状信息。 [等能量方向及真值辅助控制](oscillator_scores/paired.csv)

没有端点连续约束的神经读出在三种子上全窗低 **0.313%**，首帧却高 **2.982%**。约束从真实观测截止点零修正开始并保持窗均后，相对此模型的首帧改善 **2.923% [0.970%, 3.636%]**，整窗差距 **0.048% [−0.022%, +0.100%]**。连续模型相对同容量纯缩幅头低 **0.350% [0.140%, 0.444%]**；把奇回测替换成同范数观测运动后，整窗差距 **−0.003% [−0.009%, +0.002%]**。当前证据支持观察波形对振荡方向有价值，尚未证明奇回测独立增益。 [不受端点约束的复验](dynamic_replication/pooled.csv) · [端点匹配对照](boundary_replication/pooled.csv)

## 复现与证据边界

三套读出实际完成 **46,080** 次更新，源与留出使用同一冻结强 p 和真实物理尺度。学习及评分复用已有单轨迹输出。三个独立发报核验各有两个实测窗口，每窗保持原生四步，核验合计 24 次去噪。来回放与即时结果物理 RMS 差约 3×10⁻⁶ m/s。当前范围是原实测开发队列，独立确认仍封存。下一轮把同组外迫端点的速度预测与新 Reynolds 原件的组外辨识分开，冻结物理快照和基线协议后，再验证这项低幅收益能否转移。 [数据、权重、训练和 online 核验](verified/receipt.json)

```bash
source ../native_directional_response/env.sh
OPENBLAS_NUM_THREADS=1 python probe_actuation.py
python fit_phase_clock.py && python score_phase_clock.py && python issue_phase_clock.py --audit
OPENBLAS_NUM_THREADS=1 python oscillator_opportunity.py
for seed in 42 7 109; do
    OPENBLAS_NUM_THREADS=1 python fit_dynamic_oscillator.py --seed "$seed"
    OPENBLAS_NUM_THREADS=1 python fit_boundary_oscillator.py --seed "$seed"
done
python score_dynamic_oscillator.py && python replicate_dynamic.py && python issue_dynamic_oscillator.py --audit
python score_boundary_oscillator.py && python replicate_boundary.py && python issue_boundary_oscillator.py
OPENBLAS_NUM_THREADS=1 python expanded_frequency_replay.py
python verify_actuation.py
```

[三种子完整 MSE 曲线](boundary_replication/measured_original_1_mse.png) · [相对 Native 修正率](boundary_replication/measured_original_1_correction.png)
