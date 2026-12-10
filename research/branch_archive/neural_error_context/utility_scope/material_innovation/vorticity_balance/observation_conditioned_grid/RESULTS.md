# 从单窗口观测调节细网格速度残差

同一个双分支模型，在已有 20→20 开发面板上同时保留了实测和数值收益。相对冻结逆 MSE 融合 V，三个种子的实测整窗物理 MSE 低 **1.69%**，四个数值面板低 **9.97%–10.47%**。实测的等能量运动和冻结残差分支对照给出相近分数。旧普瓦捷回放仍未超过 V。当前证据支持开发分布内的来源适配，尚未建立可迁移的有符号回测状态。 [双分支三种子配对](score_experts_42_7_109/paired.csv) · [原件生效时段](score_experts_42_7_109/file_scores.csv)

## 单读出与来源差异

固定 V、两条预测分歧的物理投影、16×32 残差架构与上轮匹配来源批次。推理只读过去 20 帧、该窗中可验证的短误差和同次 DiPred 查询。全窗条件用十张共同过去快照产生连续观测特征。按本介质、同采样率错置特征时，五个留出面板的两个时距均达到 100% 跨原件错置。源内拟合的介质探针按留出原件汇总，原观测统计和回测统计各自均可把已用实测与数值原件区分开。该诊断衡量的是当前数据中的介质信息。 [输入协议](PROTOCOL.md) · [跨原件错置记录](score/42/permutation_coverage.csv) · [介质探针](score/42/medium_probe_summary.csv)

三个种子的全窗真实条件头相对 V 实测低 0.042%，相对时钟头低 1.76%，相对等能量运动高 0.021%，相对本介质错置低 0.029%。后两种配对区间跨零。训练时给已知介质的诊断头在种子 42 也基本持平。将两介质、两时距的训练损失按源 V 的风险配平，实测改善由 0.13% 变为 0.50%，数值改善约 8.68%–9.13%。同样的风险配平也让时钟对照的实测结果约从 −1.60% 到 +0.06%。另一个同容量实验把未观测前的局部速度增量二阶矩用于坐标重参数化，实测相对 V 为 −1.82%，数值改善 8.27%–8.67%，均低于单位坐标的点结果。 [三种子全窗统计](score/42_7_109/paired.csv) · [样本风险配平](score_risk/paired.csv) · [局部坐标](score_metric/paired.csv)

## 双分支与显式 Native 信息

双分支从各自仅用真实速度训练的域专门头初始化。组合端从零修正起步，全部联合训练臂接收相同物理未来监督。模型在发报时不读取文件或介质标签，逐提前量组合权重来自合法过去。联合臂共有 26,282 个参数，冻结分支对照仅训练组合层和幅度，共 1,174 个参数。两者都执行两条残差分支。每个外层种子沿用同一对已登记的监督初始化，重新初始化组合层并重训。以下物理 MSE 先按原件等权、分时距评估，再等权平均相对改善。区间由原始组配对重采样。

| 原实测参照 | 学习两分支的整窗改善 | 95% 组区间 |
| --- | ---: | ---: |
| SimpleRes | +56.002% | [+50.915%, +60.085%] |
| 强纯历史神经专家 | +21.521% | [+19.367%, +22.847%] |
| 冻结逆 MSE 融合 V | +1.691% | [+1.390%, +2.237%] |
| 相同容量，仅时钟 | +3.620% | [+2.809%, +4.585%] |
| 纯实测单专家 | +0.045% | [−0.076%, +0.258%] |
| 冻结两分支，仅训练组合 | −0.061% | [−0.256%, +0.250%] |
| 相同容量，等能量运动 | −0.048% | [−0.077%, +0.084%] |

四个数值面板相对纯数值专家改善 0.37%–0.51%，相对冻结分支组合改善 0.30%–0.47%，等能量运动复现了其中绝大部分。原实测首帧 MSE 上升 2.00%，前五、末五帧分别下降 0.42% 和 1.77%，去窗均动态下降 1.32%，四帧增量误差下降 0.75%。一帧增量改善只有 0.02%，区间跨零。

种子 42 下，固定 V 与两条投影方向，用同初始化和预算重新训练两种查询消融。真 Native 查询比粗格 Native 插值低 0.20% 实测 MSE，比改读真实历史查询低 1.19%。数值面板上，真 Native 比历史查询低 0.85%–1.12%，细节优势区间跨零。这里只衡量组合器新增显式查询的条件贡献。冻结 V 和投影仍使用 Native。 [双分支协议](EXPERTS.md) · [Native 查询配对](score_query/paired.csv) · [逐原件的两分支权重](expert_fits/42/gate_values.csv.gz)

## 旧设施检查与实际发行

旧普瓦捷的实际间距为 0.10 秒，按已有源等效 0.04 秒发行。固定种子 42 下，学习组合整窗比 V 高 0.70%，比旧强学习融合高 3.58%，文件区间跨零。组合给实测分支的窗口平均权重约 96.0%。完全使用实测分支时相对 V 仍高 0.90%，数值分支高 9.44%。由旧设施真值逐窗在两个已发增量之间选择最佳凸组合，整窗误差仍高 0.20%。当前两个已发修正方向的跨设施效用有限。 [旧设施回放](facility/poitiers/paired.csv) · [离线组合上限](facility/routing/paired.csv) · [先签发快照](facility/routing/issue.json)

在线使用两个真实时距各重新发行一次，保留 DiPred 四次原生去噪 `[99,66,33,0]`。缓存与原生路径最大速度 RMS 差低于 3.4×10⁻⁶ m/s，读取未来次数为零。训练和其他评分复用已核验的缓存。研究验证仍限于已使用的开发数据，独立确认封存。 [实时回执](online/measured_42_expert_aligned_480/receipt.json)

## 复现

```bash
source env.sh
python fit_conditioned.py --smoke
python fit_conditioned.py
python score_conditioned.py
for seed in 7 109; do
  python fit_conditioned.py --seed "$seed" --arms conditioned motion_fingerprint within_medium_shuffle clock_only
done
python score_conditioned.py --seeds 42 7 109
python fit_metric.py --smoke
python fit_metric.py
python fit_relative_risk.py
python score_followups.py metric
python score_followups.py risk
python fit_experts.py --smoke
for seed in 42 7 109; do
  python fit_experts.py --seed "$seed"
done
python score_followups.py experts
python score_followups.py experts --seeds 42 7 109
python fit_expert_query.py
python score_query.py
python replay_conditioned_poitiers.py
python diagnose_poitiers_routing.py
python issue_conditioned.py --audit
python verify_conditioning.py
```

独立入口 `python issue_conditioned.py --input observed.npy --output predicted.npy --rate 1`。合法输入为物理速度数组 `(2,20,32,64)`。 [完整实测 MSE](score_experts_42_7_109/measured_original_1_mse.png) · [相对 Native 修正率](score_experts_42_7_109/measured_original_1_correction.png) · [完整逐帧数据](score_experts_42_7_109/curves.csv) · [方法近邻](SOURCES.lock.json)
