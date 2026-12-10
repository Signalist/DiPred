# Native 查询可信度与强实测参照的互补

等能量的内部查询路由未能同时保住数值圆柱精度和实测收益。另一个真实场值对照有可复核的互补性。把此前已训练的实测 motion 专用头和 Native 加法状态头固定等权平均，两个旧实测面板的整窗物理 MSE 分别比实测专用头低 **2.19%** 和 **6.32%**，旧 Poitiers 低 **5.83%**。等权场值组合成为后续必须超过的竞争参照。它由两个既有神经输出组成，本轮未训练一个能超过该组合的新模型。

## 内部查询路由的匹配对照

一次冻结 DiPred 四步发报，固定强组合锚点、20 帧真速度监督、完整混合样本槽、初始权重及 1440 步 AdamW。两个追加查询是实际 Native 方向和两个实际历史预测器的差，后者用逐提前量的 Native 范数匹配。五个重训组分别使用固定等权、低维标量校准、全局神经路由、局部有符号路由、同容量局部无符号路由。局部和全局神经路由均为 19,761 个参数，原加法读出为 19,616 个。路由只改变神经残差头内部的查询。混合后匹配逐提前量总查询能量，弱化角度相消所造成的调幅解释。 [固定协议](PROTOCOL.md) · [真实样本能量、早段和批次核验](inference_cache.json)

种子 42 的完整原件留出下，局部有符号路由相对全 Native 查询在原实测面板低 0.81%，区间 [−1.03%, 1.48%]，在扩展面板低 1.63%，区间 [0.37%, 2.05%]。相对简单学习标量分别多错 0.13% 和 0.06%，相对同容量全局路由分别改善 0.04% 和退化 0.07%。无符号与有符号差值量级同样小。该局部头在普通数值圆柱和数值流固耦合分别比全 Native 查询多错 4.25% 和 11.54%，旧普通圆柱数值复放多错 6.48%。旧剪切流改善 8.25%，固定等权查询本身改善 7.67%。实测端仍落后于真实实测专用头或匹配纯历史查询。局部头两个实测面板的 Native 查询平均权重为 0.581 和 0.613，显示本轮方案大体维持内插。训练收敛过程中存在真实路由梯度，整窗预测未超越简单机制。按预登记不晋级多种子路由复核，继续保留所有失败工况。 [数值留出](scores/pilot/source_released/paired.csv) · [实测原面板](scores/pilot/measured_original/paired.csv) · [实测扩展](scores/pilot/measured_expanded/paired.csv) · [旧开发压力](scores/pilot/development/paired.csv) · [逐原件门值](scores/pilot/measured_original/routes_by_original.csv.gz)

两个既有查询端点的最终预报在窗口内使用后验最优凸权重时，相对两端点中较强者在原、扩展实测面板最多降低 3.17% 与 1.60%。固定已经拟合的 Native 加法头，只改变内部查询权重并针对每窗使用后验最优的七点网格，两个实测面板最多降低 0.93% 与 0.70%，普通数值圆柱为 0.13%。这些是给定预测、给定网格的离线诊断。 [两端点输出余量](endpoint_opportunity/physical_risk.csv) · [固定头内部方向扫描](frozen_query_response/physical_risk.csv)

## 直接跨预测器的场值互补

重新发行已发表的实测 motion 专用头在原组外折上的真实场，逐行匹配过去观测、目标和原生预报的物理速度字节。所有模型处于此前实际存在的训练状态。实测原面板 16 条原件、64 个窗口，扩展面板 8 条原件、32 个窗口，旧 Poitiers 5 条原件、35 个窗口。三个种子先在各原件内汇总再平均风险，等权系数始终为 0.5。旧 Poitiers 采用原来的逐帧有效测速掩码，两头均复核旧逐帧分数。

| 已用实测队列 | 等权 MSE，m²/s² | 相对实测专用头 | 原件组配对 95% 区间 |
| --- | ---: | ---: | ---: |
| 原面板 | 0.0011914 | +2.19% | [0.57%, 4.02%] |
| 扩展面板 | 0.0014209 | +6.32% | [3.57%, 10.17%] |
| 旧 Poitiers | 0.0007491 | +5.83% | [0.49%, 8.56%] |

旧 Poitiers 相对最强岭回归点估计低 1.51%，配对区间 [−6.28%, 12.21%]。与实测专用头相比，原与扩展面板首帧分别改善 16.15% 和 13.07%。去窗均动态在原面板多错 0.17%，在扩展面板降低 4.90%，旧 Poitiers 降低 2.74%，后者区间跨零。相对岭回归，旧 Poitiers 的 lag4 改善 4.67%，末五帧多错 3.56%。等权竞争模型在已有原件上具有互补性，动态优势和跨设施强参照优势仍有边界。 [配对实测原件](specialist_envelope/paired_physical.csv) · [Poitiers 窗口](specialist_poitiers/paired.csv) · [Poitiers 真实 20 帧 MSE](figures/fixed_half/poitiers_rate2_mse.png) · [相对 Native 修正率](figures/fixed_half/poitiers_rate2_correction.png)

使用真值在旧实测场的两个真实预测之间选择最优单窗凸权重，相对实测专用头的后验参考为 4.77% 和 8.76%，逐帧系数对应 5.73% 与 9.82%。该对照将有用余量定位在真实最终预测的差异上。普通等权在这两个面板已提取部分可利用的误差抵消。 [实际场值及离线余量](specialist_envelope/physical_summary.csv)

## 共享发报回执与复现

25 个路由模型共训练 36,000 步，75 个迭代检查点。旧缓存用于全部拟合和离线评分，保留各帧段的梯度、风险和真实训练耗时。固定等权组合另有共享运行入口。过去 20 帧发出一次原始 DiPred 后，两头重用该次结果。分别用一个 0.02 秒和一个 0.04 秒的旧实测窗口进行端到端核验，最终场相对缓存回放的 RMS 差均低于 4×10⁻⁶ m/s。两个在线核验窗合计八次原生去噪，每窗精确为 [99, 66, 33, 0] 四步。未使用未来，也没有独立确认数据开封。 [共享运行入口](shared_field_blend.py) · [在线回执](shared_live_audit.json) · [原始耗时](actual_training_cost.csv) · [阶段核验](verification.json)

    source env.sh
    python fit_query_gate.py
    python fit_query_gate.py --deploy
    for scope in source_released measured_original measured_expanded development simulation; do
      python score_query_gate.py --scope "$scope"
    done
    python endpoint_opportunity.py
    python frozen_query_curve.py
    python infer_query_gate.py --cache-smoke inference_cache.json
    python plot_query_gate.py
    (source ../mixed_piv_state/measured_archive_env.sh && python specialist_envelope.py export)
    python specialist_envelope.py compare
    (source ../mixed_piv_state/measured_archive_env.sh && python specialist_poitiers.py)
    python plot_specialist.py
    python shared_field_blend.py smoke shared_live_audit.json 42
    python verify_query_gate.py

等权固定参照可通过 `python shared_field_blend.py run observed.pt output.pt 1 42` 发行，其中参数 1 或 2 指物理采样档，最后一个整数为已训练种子。后续学习型修正保留该固定参照，优先识别在真实两支输出差方向之外的有符号余差。

经既有授权训练登记核验，还有 15 条开发原件未用于这两套最终修正头的拟合，四折按 Reynolds 组排除后分别可用于 14、12、10、9 条。此项只检查名称、旧角色、时间元数据与坐标，实际内容排重与训练发行尚未执行。它们有开发使用史。接下来的候选将固定同窗等权未来点作为底座，用这些合格原件的真速度监督试验离开两预测差方向的动态修正。 [旧开发原件登记](refinement_support_metadata/receipt.json) · [外折训练候选](refinement_support_metadata/held_group_eligibility.csv)

    (source ../mixed_piv_state/measured_archive_env.sh && python register_refinement_support.py)
    python verify_query_gate.py
