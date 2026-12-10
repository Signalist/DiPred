# 冻结融合上可学的帧间残差空间

在固定的自适应融合上，投影的有符号并行头在热对流原协议、活动面板和剪切流分别降低了 **0.75%、0.59%、0.56%** 的 20 帧物理 MSE。增量保持整窗均值，并正交于两点预测在四个五帧块内的全部重加权方向。相对融合的去窗均动态误差分别低 **1.42%、1.03%、1.24%**。首帧分别退化 **9.13%、11.84%、14.52%**，一帧增量也未得到共同改善。剪切流相对严格历史的整窗优势为 **1.28% [−1.98, 2.21]**，仍缺稳定优势。 [冻结融合配对](anchor_score/paired.csv) · [逐轨迹逐帧](anchor_replay/physical_leads.csv.gz)

## 训练与信息流

- 从三个原件折用已有六个权重回放 1,305 个源窗。开发使用同一组此前已发的 seed-42 端点。三个新头的种子变化用于检验新增读出的优化波动，发报端点和自适应融合不重新挑选。原上游历史与岭读出的源暴露见旧回执。全部对照使用相同完整物理 MSE、冻结尺度、每步八个窗口和相同的两级读出。模型有 19,688 个可训练参数，零增量启动后检查内部梯度。独立确认集保持封存，拟合及开发评分使用缓存，新增 Native 去噪调用为零。 [架构和匹配](PROTOCOL.md) · [权重与缓存身份](fit/42/definition.json) · [逐步训练记录](fit/42/signed_recurrent/train.csv)
- 高通头每五帧去均，并去掉该块的两点分歧方向。慢头复用同一解码器和参数，从四个空间状态各读一次块均成分，再去整窗均与四块重加权方向。慢头多一次共享解码，保留五帧内和块间两种动态修正。两个方向的对齐与动作能量在真实原件逐窗核算。 [慢分量协议](SLOW_PROTOCOL.md) · [快慢贡献](slow_score/components.csv)
- 在同一个已拟合选择器上重放所有头。选择器只用过去合法协变量及当次发报，使用以前锁定的权重和端点。冻结场增量与两条端点的差正交，换加回点前后的逐窗风险改变量逐值核验一致。 [先验约定](ANCHOR_TRANSFER.md) · [物理恒等式检查](anchor_replay/risk_identity.csv.gz) · [选择器身份](anchor_replay/receipt.json)

## 高通、投影余量和可训练性

以常数融合的整窗误差为分母，五帧去均且去掉分歧方向后，三个开发面板还剩 **18.74%、14.97%、9.13%** 的真实误差能量。源原件留出训练的固定平滑对照在开发上只追回 **0.078%、0.034%、0.079%**。严格高通递推在三个种子上的整窗改善是 **0.065%、−0.001%、0.072%**。种子 42 的平行和等能量运动对照接近递推。 [正交能量和固定平滑](component_audit/summary.csv) · [高通三种子](high_replication/paired.csv) · [完全匹配的高通单种子](score/paired.csv)

双线性空间解码器的精确离线投影能表达目标高通动态的 **84.61%、89.09%、89.22%**，对应整窗 MSE 中 **15.85%、13.34%、8.15%** 的可表达空间。这是解码器张成空间的上限，训练头的可达到量需要实证。用真实前一帧残差构造的离线方向，在三个实际开发面板分别追回 **1.33%、2.02%、1.77%**。四帧诊断为 **1.20%、1.52%、1.40%**。这两种诊断使用部署时不可取得的真值，并沿用源折拟合的标量，侧重检验误差方向是否存在可传递分量。 [解码器与离线滞后诊断](decoder_audit/summary.csv)

第一个固定真实八窗的重拟合在原 480 步时，热对流样本平均只追回可表达量的 4.19%。从 480 步重启 AdamW 并延长到 1,440 步，热对流为 16.44%，实测源从 36.48% 到 52.79%。该小批剪切流样本的可表达量很小，增量反而增加误差。这是重复样本的拟合能力诊断。现有训练预算和读出能力都限制了可以从实际留出失败中作出的推断。 [固定八窗](small_fit/case_risks.csv.gz) · [有限延长](small_continuation/case_risks.csv.gz)

## 保留慢变化后的主要比较

以下次序均为热对流原协议、热对流活动、剪切流。先在原件内聚合样本与训练种子，再给原件等权。区间为原件级配对 bootstrap 的 95% 区间。

| 三种子慢快并行头，480 步 | 热对流原协议，10 件 | 热对流活动，6 件 | 剪切流，8 件 |
|---|---:|---:|---:|
| 相对常数融合整窗降幅 | +0.75% [0.40, 1.03] | +0.59% [0.10, 0.95] | +0.52% [0.26, 0.89] |
| 相对同模型递推整窗降幅 | +0.14% [−0.08, 0.36] | +0.08% [−0.13, 0.22] | +0.52% [0.11, 0.94] |
| 有符号回测相对等能量运动并行头 | +0.11% [−0.14, 0.37] | +0.01% [−0.05, 0.05] | +0.15% [−0.08, 0.39] |
| 显式 Native 查询比历史查询整窗降幅 | −0.06% [−0.15, 0.02] | +0.05% [−0.06, 0.14] | −0.13% [−0.22, −0.02] |
| 加在固定选择器上，相对该选择器整窗降幅 | +0.75% [0.38, 1.04] | +0.59% [0.12, 0.97] | +0.56% [0.26, 0.94] |

组合后的绝对 MSE 为 **0.014868、0.018859、0.001299**，原生 DiPred 为 **0.021468、0.026975、0.006330**，SimpleRes 为 **0.021353、0.027040、0.006406**，严格历史为 **0.016702、0.020417、0.001316**。完全匹配的慢快并行重训没有建立有符号输入的独立整窗效用。换掉新增头的显式 Native 查询后，固定融合和投影基仍依赖同次 Native-aware 端点。 [全部参照的绝对误差](anchor_score/absolute.csv) · [显式查询与运动对照](slow_score/paired.csv)

慢快并行头相对常数融合的首帧误差高 **8.94%、11.08%、25.70%**，早段收益弱，末五帧约低 **0.84%、0.91%、0.86%**。整窗 lag1 分别高 **0.80%、0.90%、0.45%**。跨越五帧块的实际三处变换上，lag1 MSE 分别多 **5.00%、5.15%、2.86%**。块内去掉慢分量与保留慢分量的 lag1 逐值相同。块边成本解释了大部分整窗 lag1 退化。 [边界与块内实测](block_edges/inside_and_crossing.csv) · [逐物理跃迁](block_edges/physical_transitions.csv.gz)

固定权重，将已经学到的慢增量重构为三个连续余弦模态，仍排除整窗均值与四个分歧方向。相对分块慢头，lag1 改善 **0.92%、0.83%、0.64%**，且保留整窗收益。首帧反而再高 **3.94%、5.06%、5.81%**。因此时间边界可以解释 lag1 损失中的一部分，首帧问题需要单独诊断。连续重构只是开发诊断，下轮需要匹配重训与合法初态对照。相关工作讨论神经网络的频率依赖学习速度与同化中的模型误差估计。本实验的可达量来自解码器的直接空间投影，输入沿用一个观测窗和一次发报。 [连续重放](continuous_diagnostic/paired.csv) · [频谱偏置原文](https://proceedings.mlr.press/v97/rahaman19a.html) · [模型误差估计原文](https://doi.org/10.1029/2020MS002232)

## 复现与数值核验

慢分量的初次正交性检查发现索引将各源块的分歧错误放到目标块，初步提高数值精度也未通过约束。修正后直接核验任一块的原始差场内积、整窗均值和快慢分量的能量恒等式。前两次中止保留为实现失败，评分仅使用通过约束的训练。 [标准输出的投影核验](slow_fit/42/slow_signed_parallel/train.csv)

```bash
source env.sh
export OPENBLAS_NUM_THREADS=1
python -u block_data.py
python -u fit_block_state.py
for research_seed in 7 109; do
  python -u fit_block_state.py --seed "$research_seed" --arms signed_recurrent
done
for research_seed in 42 7 109; do python -u fit_slow_state.py --seed "$research_seed"; done
python -u fit_slow_query_control.py
python -u fit_slow_parallel_motion.py
python -u score_block_state.py
python -u score_block_state.py --seeds 42 7 109 --output high_replication
python -u score_slow_state.py --seeds 42 7 109
python -u audit_projection_limits.py
python -u fit_small_check.py
python -u extend_small_check.py
python -u replay_slow_anchor.py
python -u score_anchor_replay.py
python -u audit_block_edges.py
python -u probe_smooth_lift.py
python -u infer_projected.py observed.pt correction.pt --seed 42 --arm slow_signed_parallel
```

独立入口接受 `[N,2,20,32,64]` 的物理速度历史，输出选择器基底和完整场增量。在线只做一次原生发报。对一条已登记源窗的实际检查记录四次去噪，在线结果与缓存重放的 RMS 差为 **1.16×10⁻⁶**，包含相关模型读出的单次实测约 **1.44 秒**。这次检查用于核验接口与预算。 [推理入口](infer_projected.py) · [在线回执](online_smoke.json)

所有曲线均读取真实逐帧风险，20 帧完整，图宽高比 5:2。 [剪切流 MSE](anchor_score/shear_flow_transfer_480_mse.png) · [剪切流相对 Native 修正率](anchor_score/shear_flow_transfer_480_correction.png) · [热对流原协议](anchor_score/rayleigh_benard_canonical_480_mse.png) · [热对流活动](anchor_score/rayleigh_benard_activity_480_mse.png) · [完整曲线数据](anchor_score/curves.csv) · [连续时间输出与初态对照](NEXT_CONTINUOUS.md)
