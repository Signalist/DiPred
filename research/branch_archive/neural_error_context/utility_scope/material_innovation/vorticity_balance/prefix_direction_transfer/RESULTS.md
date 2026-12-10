# 观测内有符号响应与双源终态修正

全部真实比较观察过去 20 帧，预测未来 20 帧。每个窗口共享同一原始 DiPred 权重、归一化、一次原生轨迹及四次去噪。使用五个已用开发面板，所有原件配对按物理时距和原文件分组。Poitiers 有既往使用史。十二条确认原件保持封存。

## 严格前缀能预测已观测后缀，校准方向仍不稳定

快档偶数观测帧和慢档后十帧完全一致，以此构成 0.04 秒的共同时间轴。第 4、6、8 个共享观测时刻各预测两个已观测的后缀帧，辅助模型只读截点之前的观测，训练标签也来自过去的 20 帧。扰动截点之后的帧不改变该截点预测。纯实测与纯数值终态读出各自独立拟合，新增校准头使用另一介质的真实未来监督。两个冻结终态头均按原文件和 Reynolds 外折隔离。 [协议](PROTOCOL.md) · [真实信息流检查](prepare_smoke.log)

原实测留出短预测相对末帧持续性在 0.04 和 0.08 秒分别低约 **60.0%**、**69.4%**。四个数值面板的两个提前量分别低 **88.9%–89.2%**、**83.7%–84.3%**。因此辅助器能拟合其实际短预测任务。

从辅助预测增量和真实已观测误差构造有符号局地双分量响应。保持冻结 Native 余带预测，神经头从零加回出发，用响应决定末次隐藏依赖分量的缩放和旋转。相同信息比较原始末帧与观测、绝对响应、保逐点误差范数的错时刻响应、只缩放和自由速度读出。纯实测终态交给数值校准后，原实测整窗相对同一余带强点高 **0.07% [−0.55%, 0.80%]**，比固定实测终态本身高 **15.48% [10.39%, 20.87%]**。相对原始观测读出的整窗降幅为 **−0.24% [−0.59%, 0.12%]**。数值终态交给实测校准后，四数值面板相对同一余带强点高 **4.32%–5.94%**。 [实测头配对](score/measured_42_480/paired.csv) · [数值头配对](score/numerical_42_480/paired.csv) · [辅助预测逐文件逐截点](fits/measured_42_480/observed_short_forecast.csv.gz)

独立的 4 帧×8×8 区块诊断使用完整评分真值求最优局地轴向和垂向系数。以纯实测头的隐藏分量为候选，原实测完整 MSE 的轴向离线上限为 **23.82%**，允许转向后的上限为 **33.75%**。四数值面板允许转向后的上限为 **26.46%–28.57%**。这些上限仅表示该分量的方向空间有余量。相同源和留出上，使用实际观测的加权岭读出，相对余带加回点在原实测仅 **−0.013%**，相对匹配原始观测 **+0.089%**。方向空间的量级和真实留出可识别性之间的差距仍大。 [逐区块投影](orientation/measured_42/projection_oracles.csv.gz) · [纯实测头方向审计](score/orientation_measured_42/) · [纯数值头方向审计](score/orientation_numerical_42/)

## 双源交叉拟合与隐藏贡献

每个外折先用八个源 Reynolds 组构造两个互斥的四组内折。纯实测、纯数值下的两个终态专家，只为没使用过的内折原件生成校准训练特征。校准神经网络合并即时方向、终态依赖方向和自由速度增量，输出只来自相同 20 帧过去、实际原生预测以及其内部特征。比较相同宽度的有符号响应、原始观测、错时刻、无真实隐藏方向和自由读出。无隐藏方向组可读取两条即时预测及其正交方向，保留合法原生物理查询和容量。 [交叉拟合协议](ENSEMBLE_PROTOCOL.md) · [按原件的校准数据成员](ensemble/42_480/nested_roster.csv.gz)

首个种子 42 的原实测整窗相对同容量去隐藏低 **7.28% [4.96%, 9.70%]**，去窗均动态低 **6.12% [4.06%, 8.30%]**。相对相同有符号容量的原始观测整窗为 **−0.074% [−0.219%, 0.141%]**，对错时刻组为 **−0.071% [−0.147%, −0.004%]**。相对固定纯实测头的完整 MSE 仍高 **7.22% [4.39%, 10.28%]**，四数值面板相对冻结 Native 余带强点高 **2.52%–2.95%**。 [种子 42 配对](score/ensemble_42_480/paired.csv) · [原实测 20 帧 MSE](score/ensemble_42_480/measured_original_1_mse.png) · [相对 Native 修正率](score/ensemble_42_480/measured_original_1_correction.png)

以同权重保留两个实际内折的专家，在每个留出窗分别发报再等权平均。相对部署时使用外折全量专家，纯实测的完整 MSE 降幅 **0.33% [−1.21%, 1.35%]**，四数值面板为 **0.04%–0.35%**。内外源专家覆盖差异仅解释部分误差，没有恢复到各面板的强头水平。此比较只复用已采集的一条轨迹。 [固定权重替换](expert_coverage/42/paired.csv)

## 即时量和终态递推量存在显著抵消

固定纯实测终态头，两部分在原实测单独加回时，整窗 MSE 分别升高 **10.36%** 和 **0.83%**。合并则降低 **13.04%**。同一窗的负交叉能量贡献相当于固定加回点 MSE 的 **24.23%**，由预测与评分标签的逐窗平方误差恒等式逐项核验。四数值面板也有部分抵消，合成后仍比同锚点明显差。该结果解释了为什么取出递推分量单独做异介质方向校准，会丢掉纯实测头的一部分收益。

固定同一交叉拟合来源、权重初值、优化步骤、输入及 11,070 个可训练参数，改为对同一个终态专家的即时和状态分量共享局部系数。原实测整窗相对独立系数的原始观测头低 **0.79% [0.28%, 1.37%]**，比固定纯实测头仍高 **6.29% [3.22%, 9.69%]**。四数值面板相对独立系数的差异为 **−0.11% 至 +0.14%**，相对冻结 Native 余带强点 MSE 仍高 **2.26%–2.86%**。单种子的结构结果支持保留分量相消关系作为后续设计约束。 [逐窗分量功率](coherent/42_480/component_cancellation.csv.gz) · [配对及四分量绝对 MSE](score/coherent_42_480/) · [完整逐帧修正率](score/coherent_42_480/measured_original_1_correction.png)

## 独立推理核验

有符号响应校准和双源融合各在原实测同一旧文件的两档真实时距运行。每个样本各四次去噪，前缀辅助预测没有调用 Native。两种模型对完全缓存的预测复算最大 RMS 差分别约 **5.1×10⁻⁶** 和 **4.3×10⁻⁶ m/s**。一共 16 次新去噪只用于这四个独立入口审计。支持预测以及终态、校准权重、输入哈希和完整物理逐帧评分有独立回执。初次归一检查漏用了低维展开，方向区块审计曾有局部变量遮蔽，两次均在正式评分前修复并保留日志。 [校准入口](online/measured_42_response_signed_480/receipt.json) · [融合入口](online/measured_42_ensemble_signed_480/receipt.json) · [首次归一核验](prepare_smoke_unindexed_scales.log) · [首次方向审计](audit_head_shadow_rejected.log)

## 旧 Poitiers 的单种子复放

预先固定源第 0 外折、480 步和种子 42。复用已发行的旧设施轨迹及相同观测，外设施真实间隔 0.10 秒沿用源等效 0.04 秒。35 窗的预测张量先封存，然后才读取单独登记的评分未来。新融合模型完整物理 MSE 为 **0.00080693 (m/s)²**。相对 Native、SimpleRes 分别低 **37.87%** 和 **38.11%**，相对同源折同容量无隐藏头低 **1.87% [0.61%, 3.65%]**。相对普通源观测读出仅 **−0.08% [−0.22%, 0.03%]**。相对既发强直接高 **0.12%**、旧实测递推高 **1.16%**、已发岭回归高 **6.10%**，三项区间均跨零。既发强点的训练折和本轮源折不同。已有同窗隐藏信息的外部信号在当前强点水平附近，完整迁移优势仍缺少证据。 [目标隔离回执](poitiers/42/issue.json) · [旧设施原件配对](poitiers/42/paired.csv) · [完整 20 帧 MSE](poitiers/42/poitiers_mse.png) · [相对 Native 修正率](poitiers/42/poitiers_correction.png)

## 原始记录与复现

```bash
source env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python prepare_prefix_direction.py --smoke
python prepare_prefix_direction.py
for role in measured numerical; do
    python fit_direction_readout.py --role "$role"
    python score_direction_readout.py --role "$role"
    python audit_orientation.py --role "$role"
    python score_nested_ensemble.py orientation --role "$role"
done
python prepare_nested_terminal.py --smoke
for seed in 42 7 109; do
    python prepare_prefix_direction.py --seed "$seed"
    python prepare_nested_terminal.py --seed "$seed"
    python fit_nested_ensemble.py --seed "$seed"
done
python score_nested_ensemble.py nested --seeds 42 7 109
python audit_expert_width.py
python fit_coherent_experts.py
python audit_intact_terminal.py
python score_coherent_experts.py
python replay_prefix_ensemble.py
python issue_observed_response.py --arm response_signed --audit
python issue_observed_response.py --arm ensemble_signed --audit
python issue_observed_response.py --input observed.npy --output corrected.npy --rate 1
```

## 三种子结论与下一轮优先级

双源融合三个种子在原实测的整窗物理 MSE 为 **0.00110761 (m/s)²**。相对 Native、SimpleRes、冻结强直接及同容量去隐藏分别低 **48.15%、47.97%、8.49%、8.02%**。相对去隐藏的原件区间为 **[5.95%, 10.18%]**，去窗均动态低 **6.79% [4.80%, 8.76%]**，末五帧低 **8.37%**，lag1、lag4 分别低 **2.05%、4.43%**。有符号响应相比同容量原始观测仍高 **0.21% [0.03%, 0.36%]**，相对错配组变化 **−0.03% [−0.08%, 0.05%]**。相对固定实测终态的整窗 MSE 高 **3.58% [1.55%, 6.03%]**，四个数值面板相对强 Native 余带点高 **2.76%–3.20%**。 [三种子主配对](score/ensemble_42_7_109_480/paired.csv) · [逐物理帧与种子](score/ensemble_42_7_109_480/) · [三种子整窗逐帧 MSE](score/ensemble_42_7_109_480/measured_original_1_mse.png)

用同一离线误差恒等式保留纯实测头即时和递推分量的合成方向。在全部原实测留出窗，合成方向和剩余真误差有正内积。应用到四个数值面板，仅约 **50%–60%** 的原件等权窗口同号。允许逐窗使用未来真误差选择最优非负缩放时，整窗的可达降幅也只有 **0.63%–0.95%**。结合区块转向的离线余量，这把下一轮的重点放在保留有用实测分量的同时改变跨介质方向。单纯置信度收缩的改进空间有限。 [合成方向离线符号与最优缩放](coherent/oracle_intact/summary.csv)

计划用冻结全局强点开始，仅检验同次内部激活的局地时间位相与历史速度增量能否建立跨介质匹配的有符号方向。第一组对照共享完整即时读出，比较容量匹配的直接增量、保范数的真实状态错配、只调幅和可转向的时空响应。以原件留出的整窗及动态误差作为晋级依据。确认原件继续封存。

本轮正式训练合计 **87,840** 次更新，分为短前缀和纯数值头 12,960，异介质神经校准 17,280，嵌套双介质终态 34,560，双源融合 21,600，保留成对分量的约束读出 1,440。实际推理审计计 16 次原生去噪。所有附加训练、已发窗口复放和诊断均复用此前缓存。 [分量离线诊断入口](audit_intact_terminal.py)
