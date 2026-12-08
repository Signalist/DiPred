# 等预算引入剪切流源窗后的 20→20 表现

在原训练日程每步八窗中，用一窗匹配起点的剪切流替换热对流初值后，三种子有符号读出的剪切流整窗 MSE 降低 **25.00%**，等能量运动读出降低 **22.96%**。有符号读出的剪切流误差仍比冻结严格历史高 **23.69%**。锁住同一个岭组合，显式真实 DiPred 查询比同容量历史查询的剪切流误差高 **2.69%**，热对流原协议和活动面板分别低 **1.19%** 与 **0.50%**。扩源大幅恢复了剪切流上的纠正能力，主干查询的有效性仍依赖任务与加回点。 [配对风险](shear_source_transfer/replication/paired.csv) · [锚点和查询交叉](shear_source_transfer/anchor_query/paired.csv)

## 真实源覆盖检验

- 训练用 8 件已经登记的剪切流原件、76 个合规窗口。剪切流开发用另 8 件原件的 32 个窗口。输入与目标完整哈希，以及投影后的非均匀单帧均在前一轮核验过。每个种子 480 次更新，每次只换一个热对流原协议窗。480 次替换全部对齐原始起点和采样率代码，保留其余七窗及全部实测监督。两类数值数据各自的 20 帧原始物理跨度为剪切流约 2、热对流约 5。训练源替换同时改变了流动条件和物理时距。 [源清单](shear_source_preflight/manifest.csv.gz) · [逐步替换](shear_source_transfer/42/substitutions.csv) · [实验约定](SHEAR_NEXT.md)
- 每个头 30,768 个参数，固定已有岭组合或严格历史加回点。原热对流和实测域的损失尺度继续沿用。剪切流的固定损失尺度由源训练原件中冻结岭组合的真实风险给出，留出原件只参与评分。完整对照共 7,200 次参数更新，全部复用已缓存的同一次原生轨迹。严格历史路径完全由当前过去窗生成，部署预算零次原生去噪。新增确认窗口为零。 [训练回执](shear_source_transfer/42/receipt.json) · [逐窗训练计划](shear_source_transfer/42/definition.json)

| 相对参考的 20 帧 MSE 降幅 | 热对流原协议, 10 件 | 热对流活动, 6 件 | 剪切流, 8 件 |
|---|---:|---:|---:|
| 扩展到剪切流的有符号头比原有符号头 | −1.19% [−2.16, −0.44] | −0.80% [−1.00, −0.49] | +25.00% [10.59, 41.48] |
| 扩展到剪切流的运动头比原运动头 | −1.40% [−2.37, −0.66] | −0.65% [−0.86, −0.36] | +22.96% [10.76, 38.13] |
| 扩展后的有符号比等容量运动 | −0.46% [−1.12, 0.28] | +0.34% [−0.29, 0.72] | +0.78% [0.22, 1.08] |
| 有符号比旧发布奇响应 | +1.43% [−0.85, 3.46] | +0.78% [−1.55, 2.53] | +17.65% [7.29, 28.75] |
| 有符号比严格历史 | +8.82% [7.42, 11.00] | +6.93% [3.27, 10.18] | −23.69% [−66.74, −5.69] |

区间为先对种子及同原件窗聚合、再按原件配对 bootstrap 的 95% 区间。热对流两面板共享部分原件。主比较的绝对 MSE 依照表中顺序为有符号 **0.015228、0.019002、0.001628**，严格历史 **0.016702、0.020417、0.001316**，原生 DiPred **0.021468、0.026975、0.006330**，SimpleRes **0.021353、0.027040、0.006406**。剪切流的经验组合为 0.001969，旧岭组合为 0.001886，显式历史查询且仍加回岭组合为 0.001586。新头超过剪切流的弱主干和部分组合，严格历史仍最有竞争力。 [绝对数值与全部参照](shear_source_transfer/replication/absolute.csv)

### 改善来自哪里

剪切流上同一有符号头相对旧训练在 240 步即已改善 **13.59%**。480 步时首帧、前五帧和末五帧 MSE 分别下降 **33.00%、55.16%、21.75%**，窗均和去均误差分别下降 **33.20%、8.00%**，lag1/lag4 分别下降 **9.30%、5.80%**。以冻结岭组合的误差为分母，剪切流净改善为 28.77 个百分点，对齐贡献 9.99，动作能量下降贡献 18.78。主要收益是减少过度修改，并伴随可测的时变误差下降。纯历史神经头在同样扩源后相对其热对流训练版降低剪切流 MSE 15.53%，绝对误差接近冻结严格历史。这两项证据都支持源暴露的重要性。 [完整动态与预算](shear_source_transfer/replication/paired.csv) · [物理能量分解](shear_source_transfer/replication/utility.csv)

### 加回点和显式查询分别提供了什么

固定岭组合并将显式历史查询换回同次真实 DiPred，热对流原协议和活动的整窗效应为 +1.19% [0.55, 1.95] 和 +0.50% [0.06, 0.97]，剪切流为 −2.69% [−4.75, −0.40]。换成严格历史加回后，显式 DiPred 查询相对纯历史神经模型的效应为 −1.02% [−3.08, 0.31]、−1.05% [−1.26, −0.69] 和 −0.11% [−1.02, 0.52]。剪切流严格历史锚点的显式查询产生了约 0.49% 的动态下降，整窗比较仍跨零。当前同步读出没有建立“同一方法在热对流和剪切流都超过实际强参照”的结论。 [四角全表](shear_source_transfer/anchor_query/paired.csv) · [扩源和查询交互](shear_source_transfer/anchor_query/query_interaction.csv)

固定严格历史与扩源后的 Native-aware 两点，在剪切流上等权混合相对严格历史仍高 4.12%，逐窗离线理想系数可下降 4.24% [0.62, 10.28]。热对流原协议和活动上，逐窗理想系数相对 Native-aware 强点的额外空间分别是 1.20% 和 0.64%。分别优化窗均和去均系数仅小幅扩大该空间。离线系数使用真实未来，作为下一阶段验证合法预测的上限。来源比较参考了时变潜在组合对偏差与交叉依赖的建模。这里使用同一次预测的物理速度点误差，输入没有连续真实未来反馈。 [真实逐窗余量](shear_source_transfer/complementarity/paired.csv) · [McAlinn 与 West 原文](https://arxiv.org/abs/1601.07463)

## 复现

```bash
source env.sh
export OPENBLAS_NUM_THREADS=1
for study_seed in 42 7 109; do
  python -u fit_shear_transfer.py --seed "$study_seed" --arms aligned matched_motion history_only ridge_history_query
done
python -u score_shear_transfer.py
python -u fit_shear_factorial.py
python -u probe_shear_headroom.py
```

分解最初核对发现历史锚点档案和岭锚点档案的动作参照不同。现有动作能量表只比较以前和现在都相对同一冻结岭组合的档案，历史臂保留全套物理 MSE 和动态指标，训练结果无需重做。所有主表都由原始逐帧物理误差计算。 [剪切流 MSE](shear_source_transfer/replication/shear_flow_transfer_480_mse.png) · [剪切流相对 Native 修正率](shear_source_transfer/replication/shear_flow_transfer_480_correction.png) · [热对流原协议](shear_source_transfer/replication/rayleigh_benard_canonical_480_mse.png) · [热对流活动](shear_source_transfer/replication/rayleigh_benard_activity_480_mse.png) · [完整 20 帧数值](shear_source_transfer/replication/curves.csv)
