# 单轨迹去噪响应与 20→20 剩余误差

在 16 条实测原件的 64 个组外开发窗上，两种冻结 DiPred 导数的直接方向都没有改善强混合 p 的整窗预测。**完整去噪反向响应使物理 MSE 升高 0.037%，跨五帧块分量使其升高 0.097%。** 把观测内有符号误差沿主干从过去传播到未来后，直接沿用该方向使整窗 MSE 升高 **0.128%**。区间按 6 个 Reynolds 原件组配对，全部均为已有开发资料。 [去噪响应配对](direction_scores/paired.csv) · [历史传递配对](history_transport/scores/paired.csv)

## 反向去噪响应

用扩散标签 33 的干净速度时间方向作为向量，将同次前向图分成四个五帧脉冲，验证分块导数相加能重建完整反向响应。以冻结 p 当前速度时间方向 RMS 的 0.1 倍等能量比较。全场完整响应相对 p 的降幅为 **−0.037% [−0.092%, −0.002%]**，跨块为 **−0.097% [−0.130%, +0.006%]**。移除两条既有预测分歧后为 −0.068% 和 −0.092%。此时完整响应对纯扩散阶段差低 0.114%，对未变换探针高 0.047%。完整响应的逐窗真值最优非负幅度在去分歧后只改善 **0.090%**，纯探针则为 **0.167%**。相同物理幅值下，去分歧的跨块响应和剩余误差的合计余弦约 0.00012。跨帧影响的存在与修正对齐的强度可以由该实验区分。 [方向配对和组区间](direction_scores/paired.csv) · [逐帧有符号能量](direction_scores/signed_by_lead.csv.gz)

## 从观测内误差做前向传递

固定已有五帧代理，每次只从严格较早的观测片段预测四帧后。把第 9–20 个已观察目标的真实观测减去预测，作为原四步发报的历史切向。对照是在相同时间位置、每个过去时刻物理 RMS 相同的观测运动和空间错位残差。移除旧预测分歧后，有符号输入响应相对 p 为 **−0.129% [−0.174%, +0.011%]**，相对运动为 **−0.003% [−0.077%, +0.082%]**。即使逐帧允许真值优化非负幅度，有符号响应改善 **0.225%**，运动 **0.316%**。前向传递保留了少量方向空间，当前辅助误差相对普通运动的独立贡献仍很小。 [固定路径和真值辅助上限](history_transport/scores/paired.csv)

## 同秩、同局部尺度的机会

统一 5 帧、16×16 格点的区域，给每个区域一个允许变号的真值辅助系数，并移除既有预测分歧。相对 p，原探针的整窗上限 **1.94%**，全反向 **1.51%**，跨块 **0.93%**，有符号历史前向 **2.33%**，等能量观测运动前向 **2.74%**。保留原探针并加一个同秩方向，运动前向、有符号历史前向及原阶段差分分别可降低 **4.41%、4.00%、3.48%**。原探针加反向响应只有 **2.85%**，加空间错位为 **2.89%**。诊断提示应停止继续扩大固定去噪反向探针，进一步检验主干对观测运动的有用转换。上述上限使用未来，只用于科研对照。 [同秩整窗配对](local_opportunity/paired.csv) · [逐原件局部系数](local_opportunity/block_coefficients.csv.gz)

## 复现和成本

反向面板用 256 次实测窗去噪和 33 次批处理反向，其中一次用于核对可加性。前向的三组对照各在同一确定性原生轨迹上单独读导数，共 768 次实测窗去噪，另有 72 次试跑调用。单个方向每窗用四次正向。已有 Native 输出与所有重新发行的最大 RMS 差约 2.05×10⁻⁸ m/s。方向文件在读取未来前锁定。原始评分首次用错 SimpleRes 字段位置，历史前向试跑的首次原件索引列也有误。两处修正后用原登记、同一目标口径重跑，保留失败日志。独立确认保持封存。 [统一核验](verified_directions/receipt.json)

```bash
source env.sh
python issue_direction_panel.py
python score_direction_panel.py
python history_transport/issue_history_transport.py --smoke
python history_transport/issue_history_transport.py
python history_transport/score_history_transport.py
python audit_local_opportunity.py
python verify_response_campaign.py
```

[实测完整 20 帧 MSE](direction_scores/measured_original_1_mse.png) · [相对 Native 修正率](direction_scores/measured_original_1_correction.png)
