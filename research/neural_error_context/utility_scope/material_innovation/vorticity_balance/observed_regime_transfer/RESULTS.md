# 跨轨迹的 20→20 残差方向检验

本轮冻结已发布三读出预测 V，16 条已用数值受控圆柱原件继续按三个 Reynolds 外折。两个真实间隔均参与完整 20 帧评分。结果将问题进一步定位到**如何从当前已知输入识别局部修正符号**。在种子 42 的实验中，局部坐标归一化、预报质量更好的短辅助器、直接向量对应以及对已发轨迹的短一致性校准，均未使整窗稳定低于 V。12 条独立确认仍然封存。 [同原件和跨原件差别](../released_point_context/RESULTS.md) · [方向上限](projection_diagnostic/summary.csv)

## 固定方向上的诊断

将纯历史和 V 的差作为第一轴。去窗均 Native 差在局部四帧 × 8 × 8 块内移除同历史轴的投影，形成第二轴。两者均由合法输入计算，所有臂在相同物理预测、监督、每步原件、训练窗和更新数量下测量。未来真值只用作训练监督与单列离线诊断。整窗风险由真实逐帧物理速度评分，各时距先按原件等权。 [方向和输入协议](PROTOCOL.md) · [逐块系数](probe/42/signed_tiles.csv.gz)

- 在第二轴上用未来真值逐块选最优系数，完整 20 帧 MSE 相对 V 理论降幅为 **13.88%**。每窗一个真值系数时仅 **0.52%**，按四帧块取共同系数为 **1.40%**，按空间块共享全窗系数为 **4.98%**。局部时空选择影响可达收益。 [不同粒度的真实辅助上限](projection_diagnostic/by_rate.csv)
- 保留模型输出幅值、仅用真值确定符号，该 Native 轴可降低整窗 MSE **3.85%**。保留学习符号、换成真值幅值，误差高 **10.58%**。对当前输出逐窗仅拟合一个非负真值比例，降幅 **0.27%**。这些定量结果只说明现有方向和读出中的症结。 [符号与幅值拆分](projection_diagnostic/summary.csv) · [逐窗分解](projection_diagnostic/by_window.csv)
- 在相同实际 V 上，真实回测的固定方向读出到第 480 步的整窗 MSE 高 **2.01%**，显式回测幅值对照高 1.05%，源经验系数高 0.49%。加入回测向量对未来候选方向的直接时空匹配后，整窗仍高 **2.05%**，相对匹配错序读出差为 +0.02 个百分点，区间跨零。 [固定方向配对](probe_score/42/paired.csv) · [直接关系配对](relation_score/42/paired.csv)

## 可学习速度场和短时状态的交叉检查

| 相对固定发布 V | 160 步整窗 MSE 增加 | 480 步整窗 MSE 增加 | 480 步原件 95% 区间 |
| --- | ---: | ---: | ---: |
| 原有符号方向探针 | 0.27% | 2.01% | 0.67%–3.60% |
| 自由局部流向双轴读出 | 4.80% | 21.81% | 7.80%–36.11% |
| 使用新短预测器的有符号探针 | 0.01% | 1.83% | 0.51%–3.21% |
| 直接回测–未来方向匹配 | 0.48% | 2.05% | 0.82%–3.51% |

自由方向头使用局部轨迹注意力，输出不限于两条物理方向。世界单位、局部标量和双轴单位对照各为 15,188 参数。第 480 步双轴比世界单位读出高 11.29%，比局部标量高 3.11%。相对冻结 V，它的首帧、末五帧、去窗均和四帧增量分别高 45.95%、17.90%、18.82%、23.21%。取消世界坐标后的实际负结果只定位当前表示。已有 RevIN 与 RRN 分别研究实例和图上的可逆规范化，本实验独立实现由历史流向和向量运动尺度生成的物理坐标。 [双轴配对](frame_score/42/paired.csv) · [RevIN 原论文入口](https://openreview.net/forum?id=cGDAkQo1C0p) · [RRN 论文](https://arxiv.org/abs/2604.15838)

在当前真实观测内训练短预测器，在外折原件上四步 MSE 低 **50.91%**，原件区间 [47.62%, 53.90%]，按 Reynolds 组区间 [38.96%, 53.09%]。训练阶段的回测也采用内层分组交叉发报。到第 480 步，使用新回测的有符号读出比原回测读出低 0.19%，区间跨零，比新回测的幅值对照高 0.87%，比同局部能量的原回测符号对照高 0.47%。这把短辅助预测的真实精度和整窗符号传递分开。 [辅助器真实四帧](surrogate/42/short_leads.csv.gz) · [辅助器配对](surrogate_score/42/short_paired.csv) · [完整 20 帧配对](surrogate_score/42/paired.csv)

只使用真实当前观测的最后 16 帧发出真正未来四步时，新短预测器相对 V 的 MSE 约为快时距的 3.60 倍、慢时距的 3.03 倍。将它与 V 逐窗作真值辅助凸组合，四帧 MSE 最多下降约 1.04% 和 0.84%。把强点的已发未来作为合法查询，分别检查五个四帧区段时，学习到的短时一致性方向在完整 20 帧上的源拟合实测高 0.41% [−0.18%, 1.14%]，区间以 MSE 增加表示。逐四帧真值凸组合上限为 1.40%。这两条短查询路径的证据不足以触发新整窗网络。 [当前边界配对](boundary_assay/42/summary.csv) · [整窗一致性配对](consistency/42/paired.csv)

## 实验身份及复现

本批 16 原件的训练共 25,920 次更新。新头均为种子 42 的研究筛选，源侧和真实留出逐轨迹、逐帧指标全部保留。签发所有训练和离线评分复用既有 20 帧 Native 缓存，来源与权重按 SHA-256 绑定。实际入口对自由双轴和新短辅助有符号两臂各在两个时距发报，均是一条 DiPred 轨迹和四次去噪。在线对缓存的最大 RMS 差小于 8×10⁻⁶ m/s，审计不取真实未来。双轴首试通道数错误及边界首试批数不匹配均在正式结论前退出，分别以正确通道和相同八窗批次完成复算。 [在线日志与耗时](online.csv) · [初次通道错误](frame_smoke_channels_rejected.log) · [首次边界核验](boundary_assay_parity_rejected.log)

~~~bash
source env.sh
python fit_regime_probe.py --seed 42
python score_regime_probe.py --seeds 42
python diagnose_projection.py
python fit_frame_context.py --seed 42
python score_frame_context.py --seeds 42
python short_surrogate.py --seed 42
python fit_surrogate_regime.py --seed 42
python score_surrogate_regime.py --seeds 42
python boundary_forecast.py --seed 42
python fit_relational_sign.py --seed 42
python score_relational_sign.py --seed 42
python consistency_assay.py --seed 42
python issue_regime.py --audit
python issue_regime.py observed.npy forecast.npy --fold 0 --seed 42 --rate 2 --arm learned_signed
~~~

图幅均为 1500×600，曲线全部取实际 1–20 帧。 [短辅助器头的快时距 MSE](surrogate_score/42/surrogate_rate1_mse.png) · [快时距修正率](surrogate_score/42/surrogate_rate1_correction.png) · [慢时距 MSE](surrogate_score/42/surrogate_rate2_mse.png) · [慢时距修正率](surrogate_score/42/surrogate_rate2_correction.png)

## 新激励覆盖已发报

在旧不同激励的 13 条开发候选中，资格检查找到一条在当前保留登记内。它在读流场前被排除。其余 12 条均有旧开发使用史，每条使用四个不相交的中段，签发 96 个训练窗。每窗一个冻结 DiPred 轨迹及四次原生去噪，真实训练标签在签发后单独读取。2,880 张新向量帧与核验的 7,200 张旧端点和训练向量帧无完全相同内容。该数据包尚未用于训练补充覆盖的候选，独立确认仍封存。 [发报协议](COVERAGE_PROTOCOL.md) · [保留项排除登记](coverage/registration.json) · [逐窗账本](coverage/issued.csv) · [标签与排重核验](coverage/target.json)

~~~bash
source env.sh
python issue_broader_settings.py issue
python issue_broader_settings.py target
~~~
