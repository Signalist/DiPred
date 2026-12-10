# 外迫状态与强 DiPred 预测的局部振荡修正

在 16 条实测开发原件、64 个窗口与三种子上，从真实观测终点连续建立的振荡读出相对冻结强混合 p 的全 20 帧物理 MSE 降低 **0.360% [0.113%, 0.537%]**。首帧降低 **0.031%**，末五帧降低 **0.733%**，去窗均降低 **0.459%**，lag4 降低 **0.310%**。前五帧整体仍高 **0.057%**。每个种子的整窗降幅分别为 **0.405%、0.358%、0.319%**。区间由 6 个 Reynolds 原件组配对重采样。相对固定幅值的同向修正仅低 **0.034% [−0.051%, +0.143%]**，增量的可学习部分仍缺独立收益。 [三种子配对](boundary_replication/pooled.csv) · [逐种子](boundary_replication/by_seed.csv)

## 频率辨识与真实时钟诊断

组外 20 帧预测外迫频率的 MAE 为 **0.0876 Hz**，相对源均值的 **0.1591 Hz** 更低。快档真实顺序、时间置乱、活动量依次为 **0.1018、0.1003、0.0893 Hz**；慢档则为 **0.0734、0.0977、0.1062 Hz**。慢档真实时序比置乱低 **0.0243 Hz [0.0142, 0.0358]**。三个外折内部严格排除对应 Reynolds 组选择频率读出系数。沿用冻结 p 时，直接改检索时钟只有 240 步的 +0.394%，到 480 步为 −0.170%；换真实档案频率后只比估计频率低 **0.0098 个百分点**。在该头里，单靠频率估计误差无法解释修正收益很小。 [频率与配对区间](phase_scores_42/frequency_pairs.csv) · [真实时钟诊断](phase_scores_42/paired.csv)

在另外 8 条已用的外迫端点原件、32 窗上，所有原件均未进入频率拟合，四个 Reynolds 组出现在每个来源折。冻结三个频率读出后等权重放，顺序估计为 **0.189 Hz**，活动量估计为 **0.133 Hz**。两类读出在 CPU 重放与 GPU 速度发报中的 96 条频率逐值一致。 [文件留出同组重放](expanded_frequency/metrics.csv) · [发报频率](expanded_velocity/frequency.csv)

## 波形方向、纯缩幅对照和观测端点

从真实过去拟合正弦和余弦系数。固定幅度时，合法估计频率构造的方向比 p 低 **0.302% [0.120%, 0.437%]**，比固定频率低 **0.303% [0.007%, 0.360%]**。除去原两个预测分歧以及局部 p 动能方向，真值辅助局部系数保留的上限为 **3.997%**，常频为 **3.660%**，观测反序为 **2.548%**。这些上限只用来检查形状信息。 [等能量方向及真值辅助控制](oscillator_scores/paired.csv)

没有端点连续约束的神经读出在三种子上全窗低 **0.313%**，首帧却高 **2.982%**。约束从真实观测截止点零修正开始并保持窗均后，相对此模型的首帧改善 **2.923% [0.970%, 3.636%]**，整窗差距 **0.048% [−0.022%, +0.100%]**。连续模型相对同容量纯缩幅头低 **0.350% [0.140%, 0.444%]**；把奇回测替换成同范数观测运动后，整窗差距 **−0.003% [−0.009%, +0.002%]**。当前证据支持观察波形对振荡方向有价值，尚未证明奇回测独立增益。 [不受端点约束的复验](dynamic_replication/pooled.csv) · [端点匹配对照](boundary_replication/pooled.csv)

## 复现与证据边界

三套读出实际完成 **46,080** 次更新，源与留出使用同一冻结强 p 和真实物理尺度。学习及评分复用已有单轨迹输出。三个独立发报核验各有两个实测窗口，每窗保持原生四步，核验合计 24 次去噪。来回放与即时结果物理 RMS 差约 3×10⁻⁶ m/s。当前范围为两批已用实测开发资料，独立确认仍封存。 [数据、权重、训练和 online 核验](verified/receipt.json)

## 同 Reynolds 组的外迫端点速度重放

把三个来源折和三个种子等权平均到速度场后，神经头相对同折强 p 的完整 20 帧 MSE 只降低 **0.209% [−0.093%, +0.595%]**，相对同方向固定振荡则 **增加 0.049% [−0.216%, +0.173%]**。三个种子分别比固定振荡增加 **0.061%、0.086%、0.016%**。同容量纯缩幅差距为 **+0.017%**，奇回测换成匹配观测运动只差 **+0.004% [−0.0015%, +0.0071%]**。相对 Native 和 SimpleRes 的配对降幅为 **50.358%** 和 **49.584%**，冻结组合 p 本身已把绝对 MSE 从 Native 的 **0.002291150** 降至 **0.001149133 (m/s)²**。神经头的绝对 MSE 为 **0.001146428 (m/s)²**，同向固定幅值为 **0.001145765 (m/s)²**。区间使用四个 Reynolds 组配对重采样。 [完整配对](expanded_velocity/paired.csv) · [绝对误差](expanded_velocity/absolute_scores.csv) · [逐种子](expanded_velocity/by_seed.csv)

相对 p，首帧、前五帧和末五帧分别低 **0.038%、0.039%、0.326%**。去窗均低 **0.319%**，lag1 和 lag4 低 **0.069%** 和 **0.226%**，窗均误差持平。低频端点的整窗误差高 **0.058%**，高频端点低 **0.451%**，两个档位的证据均限于对应四条文件。固定读出改用活动量估计后，相对顺序频率版本低 **0.061% [0.015%, 0.081%]**。换成档案真频率后，固定及神经版本相对各自顺序估计只进一步降低 **0.145%** 与 **0.127%**。频率估错解释了一部分损失，神经读出依然缺少超越固定振荡的独立增益。归档本振荡读出，保留其固定对照。 [逐帧结果](expanded_velocity/physical_leads.csv.gz) · [能量与真实对齐](expanded_velocity/signed_leads.csv.gz)

每窗仅一次原生轨迹，实际计数为 128 次去噪，预测与此前 Native 存档逐值一致。第一个评分进程因环境里的 PyTorch 安全加载器无法读取锁定缓存的浮点元数据而退出，修正加载后直接复用同一个预测哈希完成评价。没有重复发报。 [冻结权重和数据](expanded_velocity/locked.json) · [发报计数](expanded_velocity/native_ledger.csv) · [评分回执](expanded_velocity/receipt.json)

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
OPENBLAS_NUM_THREADS=1 python expanded_velocity_replay.py issue
OPENBLAS_NUM_THREADS=1 python expanded_velocity_replay.py score
python verify_actuation.py
```

[三种子完整 MSE 曲线](boundary_replication/measured_original_1_mse.png) · [相对 Native 修正率](boundary_replication/measured_original_1_correction.png)

[外迫端点逐帧 MSE，0.02 s](expanded_velocity/rate1_mse.png) · [相对 Native 修正率，0.02 s](expanded_velocity/rate1_correction.png) · [逐帧 MSE，0.04 s](expanded_velocity/rate2_mse.png) · [相对 Native 修正率，0.04 s](expanded_velocity/rate2_correction.png)
