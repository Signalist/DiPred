# 独立学习首帧误差，再预测后续帧间变化

冻结 DiPred，输入 20 帧、输出 20 帧。相对已有强神经融合，独立首帧估计加后续直接修正在热对流原协议、热对流活动面板和剪切流上分别降低整窗物理 MSE **1.02%、0.89%、0.82%**。给原件等权的精确配对区间分别为 **[0.83, 1.34]、[0.62, 1.11]、[0.51, 0.99]**。剪切流相对严格历史的区间跨零。首帧使用同次发报的 Native 轨迹查询，在三个面板均有额外效用。后续空间递推只在活动面板有额外整窗收益，前两处帧间跳变仍偏大。三个面板此前已用于开发。 [精确原件配对区间](original_bootstrap/paired.csv) · [首帧 Native 查询对照](first_native/paired.csv)

## 统一整窗评价

先聚合同一原件中的窗口与模型种子，再计算原件等权 MSE 和原件级配对区间。三个面板分别有 10、6、8 个原件。冻结发报、源尺度和开发窗口对所有方法相同。新增模型种子为 42、7、109。表中为物理速度 MSE。

| 方法 | 热对流原协议 | 热对流活动 | 剪切流 |
| --- | ---: | ---: | ---: |
| Native | 0.02146776 | 0.02697506 | 0.00632962 |
| 匹配 SimpleRes | 0.02135264 | 0.02704039 | 0.00640638 |
| 经验加权 | 0.01970396 | 0.02454191 | 0.00196912 |
| 严格历史 | 0.01670205 | 0.02041650 | 0.00131624 |
| 既有强直接 corrector | 0.02154812 | 0.02716675 | 0.00688630 |
| 已训练的 Native-aware 端点 | 0.01511533 | 0.01907384 | 0.00167583 |
| 冻结学习型融合 | 0.01498034 | 0.01897091 | 0.00130674 |
| 源折外首帧场加逐帧标量参照 | 0.01486349 | 0.01884111 | 0.00130073 |
| 独立首帧加非递推直接后续场 | 0.01482702 | 0.01880214 | 0.00129607 |
| 独立首帧加空间递推后续场 | 0.01482221 | 0.01873524 | 0.00129762 |

直接后续场相对 Native 的降幅为 **30.93%、30.30%、79.52%**，相对 SimpleRes 为 **30.56%、30.47%、79.77%**。相对严格历史为 **11.23%、7.91%、1.53%**，剪切流区间为 **[−1.85, 2.60]**。相对经验加权为 **24.75%、23.39%、34.18%**，剪切流区间也跨零。保留早先冻结的线性、强直接、学习型组合等同窗参照。 [全部绝对值](transport_score/absolute.csv) · [逐原件风险](transport_score/files.csv.gz)

## 误差可预测性、联合读出与传播

1. 连续慢模态比五帧常数块改善 lag1 **0.89%、0.80%、0.61%**。相对冻结融合的整窗收益为 **0.81%、0.60%、0.44%**，首帧误差却增大 **14.87%、19.93%、18.01%**。首帧慢修正与目标同向，但其能量支出超过对齐收益。普通读出换成只访问第一个块的首坐标后，首帧有部分恢复，仍落后冻结融合。合法的最后回测误差初始化也未修复。延长至 960 步，seed 42 的首帧退化扩大到约 **52%、74%、32%**。源批次梯度审计在活动面板出现较多首帧与整窗目标冲突，另外两组较少。 [连续对照](scores/paired.csv) · [首帧分解](boundary_audit/summary.csv) · [预算对照](budget_score/paired.csv) · [梯度记录](gradient_audit/summary.csv)
2. 首帧监督的同容量运动探针，三个种子下首帧 MSE 降低 **13.88%、15.94%、7.15%**，剪切流区间跨零。用等能量观测运动替换有符号回测后，两组热对流首帧改善 **2.09%、3.87%**，剪切流差值跨零。保持冻结融合和端点分歧固定，显式 Native 轨迹在首帧把误差进一步降低 **1.69%、2.02%、1.31%**，三个精确区间均为正，分别为 **[1.29, 2.32]、[1.21, 3.82]、[0.18, 2.97]**。相比同容量严格历史首帧网络，Native-aware 版本的降幅为 **11.13%、21.04%、27.54%**。严格历史和 Native-aware 版的基底一起变化。联合连续整窗头的显式 Native 查询没有同样收益。 [首帧回测和运动](first_probe/paired.csv) · [条件 Native 与严格历史](first_native/paired.csv) · [整窗查询对照](scores/paired.csv)
3. 对每个源原件使用排除该原件监督的首帧预测，用源配对矩拟合逐帧标量参照。参照相对冻结融合的整窗收益为 **0.78%、0.68%、0.46%**，首帧改善 **13.27%、16.02%、11.47%**。单种子训练中，把这个首帧场写进联合状态仍损失首帧收益。分阶段模型独立发出已训练首帧，再学习剩余 19 帧。后续增量从零开始，第二优化步核验上游有梯度。空间增量对后续窗均和端点分歧正交，保留当前帧特征旁路。 [源折外首帧模型](initial_field/receipt.json) · [源拟合参照](initial_field/paired.csv) · [联合初态反例](transport_pilot/paired.csv) · [分阶段协议](CAUSAL_TRANSPORT_PROTOCOL.md)
4. 相对逐帧标量参照，直接后续场再改善整窗 MSE **0.25%、0.21%、0.36%**，去窗均动态误差改善 **0.46%、0.36%、0.81%**。首帧逐值相同，前五帧风险变化为 **−0.33%、+0.11%、−1.21%**，末五帧为 **+0.21%、+0.28%、+0.53%**，正值表示改善。lag4 改善 **0.37%、0.15%、0.42%**，lag1 却退化 **0.30%、0.28%、0.48%**。第 1→2 帧的 lag1 分别高 **6.56%、6.91%、18.39%**，第 2→3 帧也偏高。空间递推相对同参、同输入、可读完整合法前缀的直接模型，整窗变化为 **+0.03%、+0.36%、−0.12%**。只有活动面板的整窗区间整体为正。240 步时剪切流的递推效果与 480 步方向相反。 [整窗和动态对比](transport_score/paired.csv) · [逐物理跃迁](transport_score/edges.csv)

相对标量参照，直接后续头的波动能量变化在三面板均落在约 ±0.41% 内，相关增加约 0.0020、0.0032、0.0008。这个结果与其微小的去窗均 MSE 收益一致。用积分解码学习一帧增量的单种子对照，第 2→3 帧改善 **0.49%、1.52%、12.85%**，第 1→2 帧反而再差 **2.93%、3.34%、2.34%**，整窗变化 **+0.003%、−0.55%、−0.57%**。全程积分没有通过晋级条件。脚本首轮训练完成后在逐帧合并时报错，修正合并后重跑并保留结果。 [波动统计](transport_score/absolute.csv) · [增量积分协议](INTEGRATED_PROTOCOL.md) · [增量积分结果](integrated_pilot/paired.csv)

## 训练、复现与交付

源训练使用 1,305 个登记窗，按原始轨迹分三折。首帧头有 21,064 个参数，直接与递推后续头各 19,976 个，分阶段新增模型合计 41,040 个参数。后续头每次拟合 480 步，每步 8 个窗。匹配对照复用源批次、损失尺度和冻结端点，训练及开发评分使用既有缓存。归档 **25,440** 次优化更新，另有 3,360 次重复先导更新。原始日志记录每步整窗与分段 MSE、动作能量、状态方差和梯度。 [源数据与端点回执](causal_transport/42/definition.json) · [480 步训练曲线](causal_transport/42/causal_direct/train.csv) · [扩展预算记录](budget_960/42/signed_parallel/train.csv)

实际推理入口只读物理速度过去 20 帧，输入形状为 [N, 2, 20, 32, 64]。对一条登记源窗在线运行，记录 **4 次原生去噪**、1.31 秒发报和 0.15 秒新增模型及相关读出。与同窗缓存重放 RMS 差为 **1.15×10⁻⁶**。计时来自一次在线核验。 [独立入口](infer_causal.py) · [在线回执](online_smoke.json)

```bash
source env.sh
export OPENBLAS_NUM_THREADS=1
python -u fit_continuous.py --seed 42 --arms signed_parallel signed_recurrent motion_parallel boundary_parallel history_query_parallel boundary_motion
for experiment_seed in 7 109; do
  python -u fit_continuous.py --seed "$experiment_seed" --arms signed_parallel signed_recurrent motion_parallel boundary_parallel history_query_parallel
done
python -u fit_continuous.py --seed 42 --steps 960 --arms signed_parallel motion_parallel
python -u fit_isolated.py
python -u score_continuous.py --seeds 42 7 109
python -u score_continuous.py --steps 960 --output budget_score
python -u audit_boundary.py --include-source
python -u audit_gradient_tradeoff.py
python -u probe_observability.py
python -u audit_first_native.py
python -u prepare_initial_field.py
python -u fit_transport_state.py
python -u causal_transport.py
python -u score_transport_pilots.py
python -u score_transport_pilots.py --pilot --output transport_pilot
python -u fit_integrated.py
python -u audit_exact_originals.py
python -u infer_causal.py observed.pt corrected.pt --seed 42 --arm causal_direct
```

重训需要已授权流场缓存与仓库登记的上游权重。首帧折外场缓存可由命令重建。

全部 MSE 和相对 Native 修正率图使用 20 个真实帧值，图比例为 5:2。 [逐帧数值](transport_score/curves.csv) · 热对流原协议 [MSE](transport_score/rayleigh_benard_canonical_mse.png) 及 [修正率](transport_score/rayleigh_benard_canonical_correction.png) · 活动热对流 [MSE](transport_score/rayleigh_benard_activity_mse.png) 及 [修正率](transport_score/rayleigh_benard_activity_correction.png) · 剪切流 [MSE](transport_score/shear_flow_transfer_mse.png) 及 [修正率](transport_score/shear_flow_transfer_correction.png)

独立确认集仍封存。当前证据支持合法首帧估计和显式 Native 首帧查询，后续传播与有符号上下文均未达到晋级标准。与同样使用候选和回测的预测组合相比，首帧卷积头和后续场均直接修正物理速度。后续头在正交空间内读出，现有外推收益仍很小。下一轮优先区分第 2 帧误差的主干可预测性与场头的投影代价，先用源原件留出做最小判别实验。 [下一项判别](NEXT_TRANSITION.md)
