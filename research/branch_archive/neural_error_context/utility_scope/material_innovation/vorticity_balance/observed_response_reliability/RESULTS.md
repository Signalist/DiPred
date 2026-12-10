# 观测内局部响应的可信度与残差传播

## 同一 20→20 协议的结果

本轮固定原发布 DiPred 的权重、归一化和单次发报四步，固定同一已发强点。实测和数值留出按原始文件及 Reynolds 组配对。未来真值只用于真实速度监督和离线评分。相同 Strong anchor、源预算及神经自由输出下，观测内可信度和预测状态递推均未给出相对匹配非递推的独立收益。新头的原实测物理 MSE 是 0.001035 (m/s)²，冻结强点是 0.001047 (m/s)²。

| 原实测有符号可信度模型，480 步 | 完整 MSE 降幅 | 按组区间 |
| --- | ---: | ---: |
| 对 Native | +51.5570% | [+47.5332%, +56.7618%] |
| 对同协议 SimpleRes | +51.4021% | [+47.4164%, +56.4486%] |
| 对同一冻结强点 | +1.1709% | [+0.8933%, +1.6721%] |
| 对已有同预算直接读出 | −0.3436% | [−0.8944%, +0.3972%] |
| 对已有更强有符号匹配 | −1.1236% | [−2.2265%, +0.2538%] |
| 对同容量有符号并行 | −0.0019% | [−0.0051%, +0.0012%] |
| 对同容量绝对值和旋转可信度 | +0.0044% / +0.0053% | [+0.0005%, +0.0085%] / [−0.0001%, +0.0092%] |
| 对同权重重置 | −0.4204% | [−0.6520%, −0.0420%] |

相对并行，首帧、前五帧、末五帧和去均动态的变化分别是 −0.0035%、−0.0032%、+0.0050%、−0.0017%。使用同样的混合源训练后，原实测相对冻结强点为 −0.5719%，相对非递推为 +0.0007%。四个数值面板上，纯实测训练比其相同冻结点高 6.14%–8.62%，混合训练差距收窄至 0.32%–1.59%。不同训练来源沿用各自原已发强锚。194 对共同时距的观测响应系数逐值相等。 [纯实测配对](score/measured_42/paired.csv) · [混合源配对](score/mixed_42/paired.csv) · [样本](fits/measured_42/training_roster.csv) · [逐帧动态](fits/measured_42/physical_leads.csv.gz)

## 判别可信度的价值

每窗的三个短误差对只来自已观测速度，逐一用其余两个截止点拟合局部早到晚响应。原实测在三个已用截止点的留出短误差，相对零误差预测降 **45.38%–49.68%**，相对保持早段误差均退化。该观测内验证进入合法终态方向读出后，整窗 MSE 相对同样输入、不读验证分数的拟合只低 **0.0323% [−0.0305%, +0.0485%]**，相对范数保持的旋转验证低 **0.0067% [−0.0517%, +0.0209%]**。同一终态方向的真值投影比冻结点低 **15.64%**。历史同秩方向的合法读出与真值投影分别低 0.63% 和 14.80%。 [短目标原值](probe/observed_late_error.csv) · [读出与离线上限](score/probe/paired.csv) · [分档诊断](score/probe/strata.csv)

保持训练权重，移除可信度读出只使原实测 MSE 上升 **0.0031%**，对应变化的 RMS 约为校正增量 RMS 的 **0.23%**。固定全部支持统一加权时，整窗 MSE 升 **0.0419%**。用真实未来在同一网络的软读出和三个单截止点读出中逐窗选择，原实测 MSE 最多低 **0.3665%**。这一数值约束这四个固定输出的逐窗选择。候选自身的微弱收益同时见于绝对值、旋转与并行重训。 [同权重干预配对](score/attention_measured/paired.csv) · [增量与状态敏感度](score/attention_measured/sensitivity.csv) · [混合源干预](score/attention_mixed/paired.csv)

## 把持久性之外的有符号变化读入状态

第二个模型把历史内可预测的变化和已观测意外变化加入所读取的向量值。相对冻结强点的 MSE 降幅为 **1.3422%**，相对直接读出为 **−0.1692%**，相对最强匹配读出为 **−0.9478%**。相对保持向量范数与内积的旋转，本模型低 **0.0588%**，相对原始变化低 **0.0414% [−0.0693%, +0.1259%]**，相对非递推低 **0.0031% [−0.0061%, +0.0097%]**。相对保持早段误差的观测留出诊断中，三个截止点分别为 −0.79%、+1.77%、−0.82%。因此读取变化的形式保留为机制参照，当前有符号分解与传播未达到晋级条件。 [实际配对](score/innovation_measured_42/paired.csv) · [观测内变化评分](score/innovation_measured_42/observed_skill.csv)

## 保留共有观测后补入额外真实快照

第一轮固定近端四张共同快照，另外四个槽位在共同前缀与额外观测之间替换。原实测快慢档的短回测 MSE 分别上升 4.37% 和 8.75%，完整预测相对共同前缀改变 −0.0057% [−0.0510%, +0.0255%]。这个配平比较同时替换了部分较早的共同观测，无法单独辨别额外观测的价值。 [槽位替换的实际结果](score/complementary_observations/paired.csv)

随后锁定完全相同的 14 个共同通道，控制组最后两个速度槽重复已有共同帧，实验组改用真实过去内未进入共同表示的两张快照，并保留实际时间年龄。原实测快慢档的短回测改善 **7.30% 和 7.29%**，四个数值留出面板两档改善 **3.30%–5.92%**。这一结果建立了额外过去对短代理的价值。 [嵌套短回测绝对值](nested_observations/paired_past_summary.csv) · [逐窗口逐截点](nested_observations/past_target_risks.csv.gz)

同样的两套已训练代理继续用于固定强点和匹配并行读出。相对共同表示，真正未来 20 帧 MSE 在原实测快慢档只低 **0.0468% [−0.0175%, +0.0585%]** 和 **0.0121% [−0.0413%, +0.0309%]**。两档等权的主比较为 **+0.0295% [−0.0255%, +0.0388%]**，新增观测模型仍比同预算强直接高 0.30%。以冻结底座 MSE 为分母，两个时距的两倍有符号内积只增加 **0.0654% 和 0.0176%**，新增能量分别为 **0.0192% 和 0.0056%**。因此主要缺口是短代理的改善没有转成真实未来剩余误差的对齐。短任务与未来任务收益按原件的探索性秩相关只有 0.21 和 0.28。 [嵌套整窗配对](score/nested_correction/paired.csv) · [逐原件对齐分解](short_to_future/summary.csv)

没有候选晋级。下一次切换验证问题，在使用史明确的源原件中，以同物理尺度、匹配观测近邻距离的历史与 Native 表征比较余差方向能否跨原件迁移。这个诊断可区分局部读出失配和所试观测表征邻域缺乏方向一致性，独立确认继续封存。

## 复现、成本及数据界限

采用种子 42 的短预算筛选，240/480 两个神经检查点。本轮共 31,680 次正式更新，其中短代理 5,760 次。参数匹配的纠正头均为 **22,102** 个可训练参数。前两组的三个训练折分别为 208/196/188 个实测窗口和 416/392/376 个混合窗口，每次更新 8 个窗口索引。原始训练记录保留每次更新的首帧、前后段误差、状态方差、修正能量及分支梯度。真实小样本审计确认零初始速度增量、第二步梯度、观测内交叉留出和非递推的常系数等价关系。四个实时输入窗口验证各自原生四步，合计 16 次去噪，最大在线回放 RMS 差 **5.04×10⁻⁶ m/s**。原训练及离线诊断均复用已有合规缓存。12 条独立确认继续封存。 [实测在线成本](online/measured_response_signed/windows.csv) · [混合源在线成本](online/mixed_response_signed/windows.csv) · [模型、数据和训练回执](fits/measured_42/receipt.json)

末次能量分解的初始逐位比较因 FP32 加回再减去带来的 4.66×10⁻¹⁰ (m/s)² 误差退出，改为显式记录参照差并核对数值容差。 [原始拒绝日志](short_to_future_fp32_rejected.log)

真实 20 提前量原始表用于绘制 1500×600 图。[原实测 MSE](score/measured_42/measured_original_1_mse.png) · [原实测相对 Native 修正率](score/measured_42/measured_original_1_correction.png) · [数值逐帧曲线](score/mixed_42/curves.csv)

```bash
source env.sh
python probe_response_reliability.py
python score_response_reliability.py probe
python fit_response_reliability.py --smoke
for role in measured mixed; do
  python fit_response_reliability.py --role "$role"
  python score_response_reliability.py fit --role "$role"
  python issue_response_reliability.py --role "$role" --audit
  python audit_response_attention.py --role "$role"
  python score_response_followup.py attention --role "$role"
done
python fit_relative_innovation.py --smoke
python fit_relative_innovation.py
python score_response_followup.py innovation
python test_full_observed_support.py --smoke
python test_full_observed_support.py
python score_full_observed_support.py
python check_nested_observed_support.py
python fit_nested_observed_support.py
python score_nested_observed_support.py
python analyze_short_to_future.py
```

独立发行接口读取 `(2,20,32,64)` 的物理速度数组，并写出校正后的 20 帧。时距参数 `1` 为 0.02 秒，`2` 为 0.04 秒。

```bash
python issue_response_reliability.py --input observed.npy --output predicted.npy --rate 1 --role measured --fold 0
```
