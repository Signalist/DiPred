# Native 局部对应、回测误差和纠正方向

固定 20 帧实际过去、20 帧实际未来、原 DiPred 权重和一次轨迹的四阶段发报。在三个既有 Reynolds 外折上分开核验局地方向是否有真实可达收益、合法信息能否识别方向，以及有符号的观测误差是否改善强预测之后的完整物理 MSE。源与验证保持原件级隔离。混合源及纯实测源沿用各自固定、逐帧核对的强点。Poitiers 仅作已用设施复核。12 条独立确认原件保持封存。 [匹配登记](PROTOCOL.md) · [冻结锚点身份](fits/measured_42/definition.json)

## 可达收益与合法定位

在合法、逐窗变化的候选向量 Native 减严格历史旁，以 4 帧、8×8 格为块，线性离线诊断从源真实残差拟合签名系数，同时按该方向局地能量配权。普通读出读取相同的速度尺度、历史活动量、背景变化及物理时距。候选还读局地相关的强度、中心一致性及观察误差响应。对照替换局地键位置或替换匹配查询。效用按物理 MSE 从真实场独立计算，且每块以对齐和修正能量恒等式复核。

原实测纯实测源的真实局地方向及大小允许 **12.09%–12.53%** 的整窗改进。固定真实目标后的有效系数仅作上限。实际合法几何读出快、慢档的改善是 **0.36%、0.22%**，相对普通活动读出的增加约 **0.12、0.02** 个百分点，错配键仍有 **0.31%、0.23%**。数值端点和宽激励面板的合法结果保留在原件表。 [纯实测逐原件配对](score/direction_measured/paired.csv) · [混合源逐原件配对](score/direction_mixed/paired.csv)

保持合法预测幅值，给诊断计算正确目标块的符号，原实测两档整窗改善 **1.62%、1.35%**。保持自由读出的符号，给其真实目标幅值，整窗 MSE 分别增加 **6.56%、7.99%**。只提供上一四帧块真实符号并保留本块合法幅值，改善 **1.15%、0.61%**。只提供首块符号改善 **0.17%**、增加 **0.05%**。前三项的额外真实信息全部隔离在离线诊断。正确方向未识别时扩大幅值会增加代价。上一块正确方向也只有部分可复用。 [符号与幅值原件区间](sign_ceiling/measured/paired.csv) · [混合源上限](sign_ceiling/mixed/paired.csv)

## 使用相同观察和 Native 的检索

**普通局部匹配。** 将已发行速度和观察前缀都编码成局地向量，用相邻九格、六个已观测支持时刻的相似度读取有符号误差。额外保留完全合法的逐帧直接路径。原实测纯实测源的 20 帧 MSE 为 **0.00102821 (m/s)²**，较同一强点低 **1.70%**，较 Native 和 SimpleRes 低 **51.87%、51.71%**，较旧同种子直接矩低 **0.20%**，该项区间跨零。相对错配、加性匹配及历史查询臂的 MSE 分别高 **0.23%、0.07%、0.12%**。混合源仍比自身冻结点高 **0.45%**。 [实测全部配对](score/match_measured_42/paired.csv) · [同种子直接读出](score/match_measured_42/matched_original.csv) · [混合源全部配对](score/match_mixed_42/paired.csv)

**双向归一化。** 每个过去位置的查询使用量参与归一。保持同权重时，原实测快档的支持位置使用方差从 **0.01979** 降为 **0.00141**，慢档从 **0.02532** 降为 **0.00167**。相同匹配位置及保规模错配分别重训后，原实测较独立检索的 MSE 高 **0.01%**，较错置归一权重高 **0.45%**。改变读取重复度可以核验，实现的强基准收益仍小。 [参数与空间对照](BALANCE.md) · [固定权重及重训使用量](reuse/measured/average.csv) · [完整整窗配对](score/balance_measured_42/paired.csv)

**两侧有符号响应。** 在同一通道预算内，把部分历史误差的正匹配响应与反匹配响应相减。种子 42 原实测较同一强点低 **2.27%**，较绝对值及等能量错配分别低 **0.75%** 和 **0.77%**。较旧同种子直接矩低 **0.77%**，组区间 **[−0.003%, 1.33%]**。混合源的绝对值对照差为 **0.12%**，区间跨零。 [双侧结构和幅值对照](SIGNED.md) · [原始实测单种子](score/signed_measured_42/paired.csv) · [混合源单种子](score/signed_mixed_42/paired.csv)

以种子 7、109 完整追加四种匹配重训后，三种子原实测整窗 MSE 为 **0.001052 (m/s)²**，较同一最强冻结点低 **2.28% [1.36%, 3.08%]**，较同种子旧直接矩低 **0.17% [−0.10%, 0.46%]**。相对普通中心化、绝对值及等能量错配，整窗分别高 **0.31%**、**0.11%** 和 **0.15%**。去窗均动态和末五帧较锚低 **1.75%** 和 **2.29%**，首帧及 lag1 分别高 **2.33%** 和 **0.18%**。单种子的方向优势未复现。 [三种子完整配对](score/signed_measured_42_7_109/paired.csv) · [同种子匹配直接矩](score/signed_measured_42_7_109/matched_original.csv) · [各种子绝对物理值](score/signed_measured_42_7_109/seed_absolute.csv)

**显式局地符号监督。** 同一预测输出保留自由速度修正及 Native–历史差值方向上的局地系数。对加回方向做辨识的 MSE 训练、带正确符号监督及错位符号监督三组参数与算量相同。原实测快档中，正确符号监督使按真实方向强度加权的命中率从 **54.72%** 升为 **59.24%**，慢档从 **57.77%** 升为 **59.26%**。完整物理 MSE 较相同分解的仅点预测训练高 **1.07% [0.34%, 1.76%]**。进一步冻结自由速度输出及预测幅值，仅对同一个 13 参数符号头重训，得到的完整 MSE 比点目标重训高 **0.38% [0.14%, 0.63%]**。方向判别准确率的改善不足以支撑本方案的物理预测。 [完整动作模型配对](score/action_measured_42/paired.csv) · [符号辨识与增量能量](score/action_measured_42/action_metrics.csv) · [仅改符号的比较](score/isolated_sign/paired.csv)

**已用设施。** 固定种子 42、外折 0，在 Poitiers 的五个已用文件和 35 个窗上封存预测后计分，实际 0.10 秒资料沿用 0.04 秒模型档。混合源普通匹配比同锚低 **1.48%**，比同源直接矩高 **0.26%**，比最强学习型组合高 **4.14%**。两侧符号臂在混合源回放较锚低 **1.22%**，相对绝对值高 **0.52%**、相对学习型组合高 **4.42%**。纯实测源的原普通匹配相对同源直接矩低 **1.10%**，相对等能量错配高 **0.79%**。以前评分日期及目标使用史保留。 [复核实测文件](facility/issue.json) · [完整强组合与原件配对](facility/paired.csv) · [20 帧图](facility/poitiers_mse.png)

局地相关在光流中已有成熟实现。本实验复用相似度构造的基本思想，键值分别使用已观测前缀条件和相应实测短误差，查询来自同一次冻结 DiPred，预测目标是完整未来的有符号速度增量。 [FlowNet 原始论文](https://openaccess.thecvf.com/content_iccv_2015/papers/Dosovitskiy_FlowNet_Learning_Optical_ICCV_2015_paper.pdf) · [RAFT 原始论文](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123470392.pdf)

## 实际发报和复现

正式训练共 **54,000** 次更新。实测锚和混合锚分别在两档真实采样间隔重新运行独立入口。每窗四次原生去噪，合计 16 次，最大与单轨迹缓存复算的速度 RMS 差小于 5.1×10⁻⁶ m/s。真实发报无未来读取，Poitiers 全部使用已有单轨迹缓存。全部实测数值图用真实完整 20 帧及 5:2 比例。离线幅值核对的第一次失败源于对物理 FP32 场与 FP64 恒等式用了更严的绝对容限。保留原记录，使用与物理场分解一致的绝对容限完整重跑。 [单轨迹物理误差](online/) · [实测快档 MSE](score/signed_measured_42_7_109/measured_original_1_mse.png) · [实测慢档相对 Native](score/signed_measured_42_7_109/measured_original_2_correction.png) · [离线第一次误差](sign_ceiling_float32_parity_rejected.log)

```bash
source env.sh
python fit_match.py --role mixed --smoke
python fit_balance.py --role mixed --smoke
python fit_signed_match.py --role mixed --smoke
python fit_action.py --role mixed --smoke
for role in mixed measured; do
    python fit_match.py --role "$role"
    python direction_utility.py --role "$role"
    python sign_ceiling.py --role "$role"
    python fit_balance.py --role "$role"
    python audit_usage.py --role "$role"
    python fit_signed_match.py --role "$role"
    python fit_action.py --role "$role"
    python score_match.py match "$role"
    python score_match.py balance "$role"
    python score_match.py signed "$role"
    python score_match.py direction "$role"
    python score_action.py --role "$role"
    python issue_match.py --audit --role "$role"
done
for seed in 7 109; do
    python fit_signed_match.py --role measured --seed "$seed"
done
python score_match.py signed measured --seeds 42 7 109
python isolated_sign.py
python score_isolated_sign.py
python replay_match.py
python issue_match.py --role measured --rate 2 --input observed.npy --output corrected.npy
```
