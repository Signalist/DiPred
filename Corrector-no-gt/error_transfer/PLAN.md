# 当前研究约束与路线

2026-12-02 更新。禁止知识蒸馏。所有新增 Corrector 的监督标签直接来自训练记录的实测速度和同一实际发布历史上的预测。模型训练、定标和推理都只使用一条原始 DiPred 轨迹，每窗生成 20 个物理时刻。研究目标是超过固定强 Corrector 的第 21 帧以后误差，并分离相邻帧、跨窗状态和条件可信度的贡献。

普通与误差加权的符号学习已完成直接监督对照。固定每个格点的波动能量后，两次源拟合的高斯闭环均出现小幅改善，重训乱序在其中一次超过有序传递。保留当前强 Corrector。下一项源内判别检验相邻五帧速度变化的误差正负组合能否预测下一段有符号剩余误差。用同一单轨迹已有的去噪输出作为可选条件，以传递上一段的模型估计、清空窗边界和仅看当段作为配对对照。只使用实测速度构造联合标签。[研究日志](LOG.md)

## 早期方案记录

### Signed error propagation from overlapping forecast origins

Base commit 9ed7d5b. Only source training and development files may be opened for this screen. Keep the previous NACA, controlled-wake and VIV assessment histories. A method can be tested on those as previously studied, training-disjoint records after freezing. A new start on one file is not a new condition.

At release obtain a second trajectory from the same frozen backbone ending five frames earlier. The first auxiliary history pads its missing five earlier frames by repeating the first observed field. Subtract the five overlapping auxiliary forecasts from the five actually available fields. After release, these fields are the corrector's own publications. Also compare the two issued model trajectories over their fifteen shared future times. Neither the later consistency discrepancy nor the forecast revision is a true residual. The hypothesis is that signed temporal variation of these quantities predicts a new component of future residual relative to the current backbone. Compare a separately fitted order-invariant readout, a readout making only the primary call, and the existing strong correction. No learned confidence or stop policy. All paths roll themselves forward. Training labels use exactly the history of the current policy. Preserve failed mechanisms; inspect component ablations on development before choosing a confirmation model.
