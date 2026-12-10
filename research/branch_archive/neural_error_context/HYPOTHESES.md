# Mechanism cards

已运行的独立判别包括同一实际目标的快慢两档误差、时距签名共享修正、适配收益选择的低秩末端，以及整套零 Native 重训。假设是两档同点误差的可重复方向能被已观测前缀辨识。源组平均二阶矩确实稳定，误差能量投影和真正可预测的纠正方向没有一致对应。单种子每臂 480 步，未达到匹配直接、错配和更强组合的晋级条件。 [共享时钟及有符号效用对照](utility_scope/material_innovation/vorticity_balance/paired_physical_residual/RESULTS.md)

| Route | Hypothesis and legal signals | Strongest rival and experiment | Advancement, stop, budget |
|---|---|---|---|
| A, signed | Local signed past forecast errors identify a direction transferable to an actual issued forecast. Use causal proxies and match contextual query to support errors. | Same field decoder and candidates with raw X, squares or mismatched support. Project the residual back onto candidate span offline to measure independent out-of-span gain. Retrain without q. | Use complete physical MSE, early/late and signed utility; advance only if faithful raw/square/mismatched controls and absolute strong competitors warrant. 900-step true-data screen, 1,800 or longer matched fits and three seeds on signs of benefit. |
| C, adaptation | Inner fits on observed motion-law error calibrate episode-specific coefficients that correct the history/DiPred trajectory or their increments. | Same support and budget plain empirical, regression, frozen prior, matched no-adaptation and history-only retraining. Check X-history reset and measure support-to-lead transfer. | Sufficient decrease at the field level, useful backbone direction, competitive with inverse error weighting. First train an auxiliary causal dynamics model then bounded readout, three seeds if the source signals persist. |
| B, frequency and lead | Orientation of an auxiliary error in local Fourier coordinates estimates how to transport a reference innovation, including a phase shift orthogonal to the original direction. Predict true remaining field error relative to the empirical reference with source-trained complex filters. | Same eight paths, including the frozen BIV, learned history and empirical reference. Compare square-only vs signed, X-only, misplaced evidence, and real-only action. Same library learned combination and reference-only baselines. | Look for actual signed, out-of-span utility and full physical gain, not power changes. Start at 1,500 updates; separately assess real-foil only and genuine simulation-enriched source. Archive if close controls explain the effect or backbones disappear across all regimes. |
| E, source support | Single-geometry training may confound whether a deployment correction is learnable with whether the source contains different reference reliabilities. | Same new upstream numerical training, validation and selection opportunity for correction models and empirical/learned combination competitors. Entirely separate measured data and physical-cadence test. | Condition-specific superiority only if same-source comparisons and actual target performance survive. Compare against original-only fit and split by original file. |

A frozen cross-frequency X-only transfer operator is a mandatory additional history reference S for the final comparison. Its true-data source-only deployment score improved substantially over the six-history mixture on used external sets while losing to BIV on original source. A second learned head starts at S, measures signed displacement from proxy errors at observed cutpoints, and may use local spatial gradients or temporal changes of q−S to forecast residual outside the convex hull. Matched q/H/E/S blend and amplitude-only refits test added directional freedom; all strong combination controls receive S. No geometry routing. Evaluate source-only and simulation-enriched fits separately.

On a frozen direct forecast, the aligned Native query may induce a more useful rank-two correction space than an observation-only query or the spatially displaced Native innovation at matched energy. Train identical direction and coefficient heads on real 20-frame targets and include a full-field head with the same parameters. Separate actual point error from coefficient-constrained oracle geometry. Locate coefficient loss by comparing a positive ray, signed line and plane at the same local energy. A scoped numerical advantage must survive the frozen strong direct anchor and early-lead comparisons. [Matched experimental protocol](utility_scope/material_innovation/learned_directions/PROTOCOL.md)

After a frozen spatially corrected forecast, a recurrent low-band correction uses the same issued Native trajectory beyond the information available to a history query. Current controlled-cylinder evidence supports scoped Native-query and recurrence effects. The strongest observed-motion state retains a first-frame excess-energy error. Test a learned, legal confidence state for the whole 20-frame residual using matched observed motion, delayed support, and parallel controls. [Fit and attribution](utility_scope/material_innovation/vorticity_balance/residual_state/RESULTS.md)

### 匹配抗扰训练与两个真实神经预测的误差抵消

真实跨时钟预测差提供结构化应激，但等能量空间错配的风险表现大体相近。此路线的强反证是正常真实发行和同容量错配在三个原件组外折上的结果。对两个真实神经预测，预期先由它们的误差内积决定平均后的改善，再由可识别的条件风险差决定是否值得动态分配。主要比较必须在真正同时发行的相同预测上做，直接等权和源拟合权重均需有组外参照。 [研究记录](utility_scope/material_innovation/vorticity_balance/issued_forecast_stress/RESULTS.md)

### 动态方向能否跨物理时钟，与 Native 显式查询是否互补

固定扩源日程和首帧的数值圆柱信号可能依赖更长的回测及物理推进时距。四件同一训练原件的共同末观测和十个公共时刻提供物理尺度对照，完整两个 20 帧协议共同保留。固定首帧和标量预测的纯观测查询用于衡量当前显式 Native 的增量，而前一轮的等能量反射仍检验顺序。优先评价完整 MSE、lag1、lag4，保留测量翼型和流固耦合的负面效应。最多 64 次新的源缓存去噪，每个授权源输入一次原生预测。继续对独立数据封存。 [可复核条件](utility_scope/staged_source_coverage/NEXT_CLOCK.md)

### 固定实发等权组合后的有符号剩余

两个物理发报的误差可互相抵消，圆柱上等权已大幅优于各单点。保留同一强真实组合和四次原生去噪，按训练原件分折检验动态剩余能否从当前窗口中的有符号回测和两点的物理动力分歧学习。与同预算的合法标量读出、运动和去 Native 查询重训共同评价，并单列组合中两点分歧所能解释的改善。实测流固耦合的真实 Native 强反例保留。 [冻结源与判别](utility_scope/staged_clock_query/NEXT_STATE.md)

### 学得的纯历史场之后是否还有独立的 Native 有符号方向

当前空间修正在普通圆柱相对固定组合的净收益几乎全在两点差之外，已学习的严格历史同样达到该风险。受控圆柱保留 Native 复放的真实优势。下一次应零增量起步于已学历史，采用六组实际双折排除发报去除间接评分标签影响，匹配原时距、强实际两点组合、误差幅值和纯观测查询。分开检验原始强点与局部有符号剩余。 [已完成权重登记](utility_scope/staged_blend_state/nested_pair_bank/index.json) · [下轮判别](utility_scope/staged_blend_state/NEXT_HISTORY_ANCHOR.md)

### 分离两点分歧方向与观测剩余场

Native 提供有价值的分歧方向，纯观测表征负责两点差之外的误差。当前实际等范数方向替换在数值圆柱与受控圆柱支持这一解释，合并后实测流固耦合仍落后标量，因此用同一实际标量起点直接训练剩余场，比较同容量观测、运动和 Native 查询。能否从观测效用信号识别合理动作是并行假设。 [方向对照与限定](utility_scope/learned_history_anchor/RESULTS.md) · [实验选择](utility_scope/learned_history_anchor/NEXT.md)

### 固定最佳已发点后的动态预测

点优势集中在圆柱较早的帧段。当前候选相对强分离组合仍落后末五和 lag4。正确时间对应的 Native 空间方向对 lag1 和 lag4 有独立作用，原生 DiPred 方向可替代当前后处理方向。下一次检验状态持久性是否保留这部分信息，使用严格观测时间序列、已发 Native 缓存、零增量初始和容量匹配并行读出。 [时间对应与残差诊断](utility_scope/scalar_residual/RESULTS.md)

### 后程状态收益能否转移到实测流场

真实上一帧余差的离线正对照远强于只给真实首帧。学习状态提供数值圆柱收益，但在实测条件下随训练长度出现反转。下一项匹配实测训练覆盖、合法原生方向和观察点置信度，考察由接近实测的监督生成的状态是否可以保住后程收益并缓解首帧损失。仍以完整点预测、充分训练直接头和真实经验组合为评价主线。 [真实余差正对照与长预算](utility_scope/split_state/RESULTS.md)

### 混合监督的跨工况代价是否源于共享更新

同设施增加实测监督有明显收益，混合头仍损害多个数值和实测工况。首先以原件为单位测量相同采样间隔的两种监督梯度及其分层内积，比较纯数值头与混合头所在位置。若梯度竞争可复现，再固定所有八槽及其风险尺度，检验可观察条件的共享和特化更新。用组外真实未来比较强直接头、强实测读出和岭回归。 [覆盖对照与失效](utility_scope/mixed_piv_state/RESULTS.md)

### 修正已发报细节能否脱离复杂强锚点

普通线性读出中的一部分数值增益可由当前强场自身细尺度和历史预测查询解释。原生输入在相同强锚点上的局部显式贡献不确定。候选将各折严格历史预测作为共同锚点，检验同容量网络能否利用 Native 提供历史预测没有的物理改善。细尺度约束不再承担证明符号回测有效的任务。 [最新对照](utility_scope/fixed_phase_tangents/coarse_spatial_readout/observed_gradient_frame/RESULTS.md)

### 最后观察与第一预测的 Native 作用是否依赖正确的时间对应

在同一个纯历史锚点上，显式 Native 查询在实测第一帧获益明显，在数值面板主要体现为较小的 lag1 改善。候选应检验正确时序能否在更强冻结点上转换成动态增益，同时保留非递推匹配对照。 [当前跨介质限制](utility_scope/fixed_phase_tangents/coarse_spatial_readout/observed_gradient_frame/HISTORY_RESULTS.md)

### 粗尺度残差中可预测的帧间分量是否被窗均偏差抵消

真实前序残差揭示粗尺度的条件价值，但实际先前的粗校正扩大了跨介质误差。固定同一个强点和编码，单独允许粗尺度去窗均后的动态变化，保留两种参数匹配的读出，评价完整 20 帧。 [已证实的条件传播范围](utility_scope/fixed_phase_tangents/coarse_spatial_readout/frozen_fine_temporal/RESULTS.md)

### 观测跨度与物理时距是否决定合法误差上下文的迁移

相同真实目标、相同最后观测场的两种采样档仍得到方向不同的首段效果。下一版需要从实际观测的短预测误差中辨别覆盖时长与目标物理时距，先验证在共同真实目标上的独立益处。 [已对齐的 194 对窗口](utility_scope/fixed_phase_tangents/coarse_spatial_readout/frozen_fine_temporal/BUDGET_AND_CLOCK_RESULTS.md)
