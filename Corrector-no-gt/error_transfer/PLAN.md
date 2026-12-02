# 当前研究约束与路线

2026-12-02 更新。禁止知识蒸馏。所有新增 Corrector 的监督标签直接来自训练记录的实测速度和同一实际发布历史上的预测。模型训练、定标和推理都只使用一条原始 DiPred 轨迹，每窗生成 20 个物理时刻。研究目标是超过固定强 Corrector 的第 21 帧以后误差，并分离相邻帧、跨窗状态和条件可信度的贡献。

当前实验将强 Corrector 的剩余误差投影为不同时间跨度的有符号速度变化，直接用实测符号训练分类器。模型用自己的符号概率更新跨窗状态，在独立源工况上定标幅度，然后在开发集上比较有序传递、等权传递、重训无序及清空状态。历史实验、权重和数据使用史见 [研究日志](LOG.md)。

## 早期方案记录

### Signed error propagation from overlapping forecast origins

Base commit 9ed7d5b. Only source training and development files may be opened for this screen. Keep the previous NACA, controlled-wake and VIV assessment histories. A method can be tested on those as previously studied, training-disjoint records after freezing. A new start on one file is not a new condition.

At release obtain a second trajectory from the same frozen backbone ending five frames earlier. The first auxiliary history pads its missing five earlier frames by repeating the first observed field. Subtract the five overlapping auxiliary forecasts from the five actually available fields. After release, these fields are the corrector's own publications. Also compare the two issued model trajectories over their fifteen shared future times. Neither the later consistency discrepancy nor the forecast revision is a true residual. The hypothesis is that signed temporal variation of these quantities predicts a new component of future residual relative to the current backbone. Compare a separately fitted order-invariant readout, a readout making only the primary call, and the existing strong correction. No learned confidence or stop policy. All paths roll themselves forward. Training labels use exactly the history of the current policy. Preserve failed mechanisms; inspect component ablations on development before choosing a confirmation model.
