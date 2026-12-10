# 跨原件近邻、残差方向与配对训练

## 真实邻域提供了多少修正

保持冻结 DiPred 的原权重、归一化及四次原生去噪。每个样本只输入当前 20 帧历史，评分保留未来完整 20 个物理提前量。纯实测与混合角色各自使用既有冻结强点，同一角色内全部方法固定同一强点。三个 Reynolds 外折只评已使用的开发轨迹，原始文件等权。

在最近的八条不同供体轨迹组成的四个历史距离组中，各方法每组只取一条。比对源内拟合、给各方法相同物理修正范数后的原实测结果如下。

| 比较 | 完整物理 MSE 降幅 | 按组区间 |
| --- | ---: | ---: |
| 纯历史近邻方向相对冻结强点 | +1.3575% | [+1.1119%, +1.6356%] |
| Native 近邻方向相对冻结强点 | +1.1124% | [+0.8671%, +1.3449%] |
| Native 相对等能量纯历史近邻 | −0.2490% | [−0.3572%, −0.1981%] |
| Native 相对等能量错置 Native | −0.0172% | [−0.2157%, +0.2564%] |
| 同一允许方向集的未来真值选择 | +5.0089% | [+4.7835%, +6.2093%] |

混合角色下，原实测等能量纯历史近邻相对其同角色冻结强点降 **2.9611%**，相同介质供体相对跨介质供体降 **3.1413%**。同一角色内都保留距离匹配和实际竞争方法。供体真实误差仅用于诊断；未来真值只参与已标记的离线方向选择。 [实测配对](score/measured/paired.csv) · [混合角色配对](score/mixed/paired.csv) · [实际供体使用](diagnostic/mixed/source_original_use.csv.gz)

冻结强点后的纯源均误差能解释 **0.6063%** 的降幅，区间跨零。纯历史近邻减去该源均误差仍有 **0.9060% [0.6419%, 1.1952%]** 的整窗收益。只保留每窗平均修正时低 **1.0712%**，只保留去窗均方向时低 **0.4285%**。等能量动态 Native 和错置的改进分别为 **0.2959%** 和**0.3373%**。这说明当前合法的历史近邻含有微弱的跨原件动态方向，同时窗均场贡献更大。 [去均与源均分解](score/components/paired.csv)

近邻设计参考了物理状态后续演化的类比检验与从已发模型预测找历史近邻的工作。本轮固定历史距离组，衡量同一强点之后有符号残差的真实效用。神经预测只保留训练得到的权重。 [Lorenz 的原始类比诊断](https://wind.mit.edu/~emanuel/Lorenz/EdLorenz/Atmos_analogues_69.pdf) · [Analog Ensemble 原先方法](https://doi.org/10.1175/MWR-D-12-00281.1)

## 不检索源标签的神经修正

在训练中，用不同原件、同倍率、不同 Reynolds 组的真实强点剩余误差夹角监督潜状态，仍用完整未来物理 MSE 监督模型输出。训练目标直接来自真实速度。预测从同一合法窗口和一次发报读取特征，输出自由校正场，无供体库。五臂分别比较实际配对、同预算纯点 MSE、保配对目标边际的错位、替换显式 Native 查询、等范数过去运动替代。固定同源顺序评估 240、480 和 960 步。长预算重放先前登记的 480 步索引，所有同预算臂同时延长。

种子 42 在 960 步下比匹配点 MSE 低 **0.5449% [0.1788%, 1.1256%]**，比错配低 **0.9953%**，比等能量运动低 **0.2913%**，比已发 480 步有符号强点低 **1.4188%**。分倍率的点回归优势为 **−0.0323% 和 +1.1221%**。快档的新增校正能量和两倍对齐同时下降，慢档增加了两倍对齐并减少修正能量。种子 7 的点回归比较在快慢档为 **−0.3095% 和 −0.3148%**。 [固定种子物理比较](score/pair_measured_42/paired.csv) · [物理对齐和能量](gain_breakdown/measured_42/by_file.csv) · [逐步预测与训练日志](fits/measured_42/receipt.json)

把 960 步下潜状态用于已固定的四个历史距离组并保持每块动作能量，合法近邻相对同网点 MSE 潜状态低 **0.0513% [−0.0522%, +0.1630%]**，相对直接用历史物理特征高 **0.1907%**。这个诊断没有证实独立的组外邻域辨识提升。混合源种子 42 的原实测结果比同预算直接低 **0.5164%**，相比同锚点升 **0.1363%**，并落后于该角色的纯历史供体诊断。 [学习资格与等能量的迁移检验](score/learned_retrieval/paired.csv) · [混合配对](score/pair_mixed_42/paired.csv)

三个实测种子在 960 步的预定汇总相对同预算点回归为 **+0.1832% [−0.1220%, +0.3710%]**，相对错配为 **+0.4650% [−0.1421%, +0.9009%]**，相对等能量运动为 **+0.1801% [−0.0029%, +0.3151%]**。相对冻结强点为 **+3.8983%**，相对既有 480 步有符号修正为 **+1.6543%**，两组训练预算有差异。相对同预算点回归，去窗均动态及 lag4 的变化分别为 **+0.1076%** 和 **−0.0318%**，区间均跨零。快档相对点回归升 **0.1668%**，慢档降 **0.5331%**。混合模型在四个数值留出面板均高于自身冻结底座，误差升幅 **0.58%–1.81%**。不把单种子或较短预算比较作为配对目标的独立收益。

三个种子中，替换新增显式 Native 查询后，相对保留 Native 的完整 MSE 高 **0.5992% [0.0889%, 0.9303%]**。这项对照的两个头共用原生感知冻结点。严格零 Native 的另一路从实际纯历史场出发，保持同容量及 960 步预算。种子 42 的 Native 感知预测相对该纯历史配对头低 **14.2245%**，这个差距包含加回点和显式输入的联合作用。两档现场审计共四个真实输入窗，均一次原生发行、四个去噪步骤。预测与缓存复放的最大速度 RMS 差 **5.05×10⁻⁶ m/s**。 [三种子原始配对](score/pair_measured_42_7_109/paired.csv) · [真实零 Native 对照](score/strict_zero_native/paired.csv) · [预测能量分解](gain_breakdown/measured_42_7_109/by_file.csv) · [单次发报实测回执](online/measured_42_pair_aligned_960/receipt.json)

## 已使用外部设施和推理约束

固定种子及第 0 源折重放旧 Poitiers 的 5 条原件、35 个实际窗。先用已登记的合法观测和原生缓存固定全部输出身份，再读取已有的评分标签。真实对照时间间隔 0.10 秒，评分用物理速度。实测训练版本比强学习组合的完整 MSE 高 **12.66%**，比匹配点回归低 **0.30%**，两个文件区间均跨零。混合源模型比同一强学习组合高 **4.80%**。实测模型相对自身冻结点只改善 **0.0016%**，两倍对齐与增量能量各约为冻结点误差的 **5.49%**。固定方向后，用真值逐窗选 0–1 的幅度，整窗最多降低 **2.46%**；这项离线幅度上限不足以覆盖与旧强学习组合的差距。混合源相对自身冻结点只低 **0.864%**。独立确认档案仍封存。 [旧设施配对](facility/measured/paired.csv) · [冻结输出回执](facility/measured/issue.json) · [混合源旧设施对照](facility/mixed/paired.csv) · [旧设施同冻结点的逐窗分解](facility_alignment/measured/window_terms.csv)

## 决定与复现

本轮完成 **63,360** 次正式神经更新。源内固定预算下，已证明试验设置内的显式 Native 查询有小幅独立增益，历史近邻也可提供少量同域残差方向。当前配对损失未取得跨种子、跨介质和旧外部设施的独立提升。下一项转向解释一个具体反例，在固定冻结点后，纯历史近邻的动态方向仍有小幅收益，相同能量的真实 Native 匹配却未超过错置。先用具有共同物理时刻的窗口，把已发预测中与历史一致的方向和独立创新分开，检验独立部分能否提供跨原件、取决于符号的动态余量。保持独立确认封存。


```bash
source env.sh
for role in measured mixed; do
  python diagnose_analogues.py --role "$role"
  python score_analogues.py "$role"
done
python split_analogue_actions.py
python score_analogue_followup.py components
python fit_pair_state.py --smoke
for seed in 42 7 109; do python fit_pair_state.py --seed "$seed"; done
python fit_pair_state.py --role mixed
python score_pair_state.py --seeds 42 7 109
python score_pair_state.py --role mixed
python audit_pair_embedding.py
python score_analogue_followup.py learned_retrieval
python fit_zero_native_pair.py
python score_zero_native.py
python decompose_pair_gain.py --seeds 42 7 109
for role in measured mixed; do
  python issue_pair_state.py --audit --role "$role"
  python replay_pair_state.py --role "$role"
  python facility_alignment.py --role "$role"
done
```

独立推理输入为 `(2,20,32,64)` 的物理速度。`--rate 1` 表示 0.02 秒，`--rate 2` 表示 0.04 秒。按每个发布样本固定一次冻结原生预测，不加载供体数据。

```bash
python issue_pair_state.py --input observed.npy --output predicted.npy --rate 1 --role measured --fold 0
```

曲线由真实逐帧误差绘制，图幅 1500×600。[原实测 MSE](score/pair_measured_42/measured_original_1_mse.png) · [原实测相对 Native 的修正率](score/pair_measured_42/measured_original_1_correction.png) · [源内配对记录和检查点](fits/measured_42/receipt.json)
