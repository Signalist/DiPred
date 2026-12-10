# Reproduce the latest experiments

本轮在相同 1440 步下确认普通圆柱单状态相对强并行低 3.68%，旧数值复放低 2.76%，末段改善与首帧代价并存。实测仍是反例，下轮核查和匹配已经发行的实测训练原件。 [完整结果和运行命令](utility_scope/split_state/RESULTS.md) · [下轮数据及对照](utility_scope/split_state/NEXT.md)

本轮冻结标量后，普通圆柱的整窗源发布 MSE 下降 3.08%，旧复放仍比强分离组合高 1.33%。交叉拟合和单窗口效用判别排除了两条主要解释，下一步直接检验实际强点后的末段动态。 [结果和复现](utility_scope/scalar_residual/RESULTS.md) · [后续协议](utility_scope/scalar_residual/NEXT.md)

固定已学纯历史后，三种子普通圆柱源留出相对实发等权低 2.43%，相对等幅双历史低 1.67%。旧受控圆柱上，同范数纯观测垂直场配合 Native 条件标量比标量改善 2.12%。下轮用同一实际标量点训练剩余空间场，并保留实测翼型、流固耦合和热对流反例。 [结果与复现](utility_scope/learned_history_anchor/RESULTS.md) · [后续判别](utility_scope/learned_history_anchor/NEXT.md)

显式有符号场在圆柱开发集相对真实等权点降 16.08% 整窗 MSE，与完全零 Native 的匹配历史网络接近。旧受控圆柱的实发复放支持相对该历史点 3.04% 的改善。普通圆柱的符号分量比无符号幅值更有用，保留有符号均值的时序反射复现了原机理优势。下一轮将已学纯历史作为起点，用源内成对剔除的真实发报比较 Native 的独立贡献。已完成六组双折排除权重及验收登记。复核命令为 `cd utility_scope/staged_blend_state && source env.sh && python -u complete_nested_pairs.py`。 [本轮结果](utility_scope/staged_blend_state/RESULTS.md) · [后续物理判别](utility_scope/staged_blend_state/NEXT_HISTORY_ANCHOR.md)

同一末观测的训练粗档在圆柱上改善 Native 和纯历史两条路径。正确显式 Native 时序相对完全观测查询只剩 0.18% 点效应。同一纯历史端点的固定等权混合中，真实粗档 Native 后续场相对冻结两点组合降低 3.71% 整窗 MSE。下一项固定这组实发强组合，对已排除扩源八件原件的四折 130 条源原件，比较条件标量、合法回测状态的有符号动作和等能量运动。复核登记命令为 `cd utility_scope/staged_clock_query && source env.sh && python -u register_state_source.py`。独立确认保持封存。 [本轮真实结果](utility_scope/staged_clock_query/RESULTS.md) · [新状态判别](utility_scope/staged_clock_query/NEXT_STATE.md)

等量扩源三种子在已用数值圆柱相对首帧加标量降低 1.09% 整窗 MSE 和 4.07% lag1。等能量 Native 时序反射降低了收益，有符号回测的平均点误差未超过等能量观测运动。已经登记并实测四件圆柱训练原件的 16 个共享末次观测，每对共同的十个未来物理时刻真值完全一致。后续先为这些源观测补同一次冻结主干缓存，再进行共同物理时间的重训对比及同容量纯观测查询重训。复核当前边界的命令为 `cd utility_scope/staged_source_coverage && source env.sh && python -u verify_clock.py`。独立确认继续封存。 [本轮结果](utility_scope/staged_source_coverage/RESULTS.md) · [后续判别](utility_scope/staged_source_coverage/NEXT_CLOCK.md) · [真实源时钟配对](utility_scope/staged_source_coverage/next_clock_verified/alignment.csv)

互斥原件上的有符号净效用读出未超过强静态参照。五个旧几何的现有续场即使真值给出最佳非负幅值，整窗可达量也都不到 0.09%。相同容量的 Native 差分读出未稳定改善点预测。下一轮执行严格等量的地理和物理工况来源覆盖对照。在本轮目录运行 `source env.sh && OPENBLAS_NUM_THREADS=1 python -u preflight_sim_source.py && OPENBLAS_NUM_THREADS=1 python -u register_coverage_schedule.py` 可重建训练登记和已选槽位。 [本轮结果](utility_scope/staged_action_utility/RESULTS.md) · [下一项](utility_scope/staged_action_utility/COVERAGE_PROTOCOL.md)

原生物理顺序在三个匹配重训中改善 lag1。实际相邻帧监督在旧复放四个几何降低 lag1，数值圆柱整窗增加 1.20%，新增场在五几何均未超过首帧标量参照。下一轮在未参与拟合的源原件上检验从合法过去估计带符号修正效用，保留冻结尺度和真实后续强参照。在本轮目录运行 `source env.sh && OPENBLAS_NUM_THREADS=1 python -u analyze_lag_fit.py && OPENBLAS_NUM_THREADS=1 python -u replay_opened_geometries.py` 可复核已归档结果。 [本轮结果](utility_scope/staged_native_phase/RESULTS.md) · [下一项](utility_scope/staged_native_phase/NEXT_TRANSFER.md)

第 2 帧位置和首个跃迁可在热对流局部学习，剪切流的首跃迁仍退化。同容量纯历史下，完整 Native 的热对流优势几乎都来自融合基底。固定首帧和基底后，显式 Native 查询在两组热对流有 lag1 小幅改善，整窗区间跨零。下一轮保留这些强对照，只重训等能量错时序的后续查询。在本轮目录运行 `source env.sh && OPENBLAS_NUM_THREADS=1 python -u fit_crossed_queries.py && OPENBLAS_NUM_THREADS=1 python -u attribute_route.py` 复核目前可复现的对照。 [结果](utility_scope/early_residual_transition/RESULTS.md) · [下一对照](utility_scope/early_residual_transition/NEXT_NATIVE_ORDER.md)

独立首帧与直接后续场在三面板上使冻结融合的物理 MSE 再降 1.02%、0.89%、0.82%。显式 Native 在首帧建立独立贡献。首个跃迁仍退化，积分对照未修复。下一轮保留已学习的首帧，从源原件留出区分第 2 帧的合法可预测性与场头的投影代价。在新目录运行 `source env.sh && OPENBLAS_NUM_THREADS=1 python -u fit_integrated.py && OPENBLAS_NUM_THREADS=1 python -u audit_exact_originals.py` 可复核当前已有权重和配对证据。 [本轮结果](utility_scope/continuous_projected_state/RESULTS.md) · [下一项判别](utility_scope/continuous_projected_state/NEXT_TRANSITION.md)

在固定选择器之后，超出两点逐块重加权空间的场更新在三种子分别下降三面板的整窗 MSE 0.75%、0.59%、0.56%。递推与显式 Native 查询均未增加独立效用。初始帧变差仍严重，块间不连续解释了主要 lag1 损失。固定权重的三余弦重构能改善 lag1，首帧变差反而扩大。下一轮分别重训连续投影和合法初态对照，保持完整 20 帧物理 MSE、相同强端点与预算。执行 `cd utility_scope/projected_dynamic_state && source env.sh && python -u audit_block_edges.py && python -u probe_smooth_lift.py` 核对现有物理跳变与连续对照，再试验匹配的连续场和初态模型。独立原件仍封存。 [真实逐帧及强参照](utility_scope/projected_dynamic_state/RESULTS.md) · [后续协议](utility_scope/projected_dynamic_state/NEXT_CONTINUOUS.md)

等预算补入剪切流后，相对旧读出的剪切流整窗 MSE 降低 25.00%，有符号扩源头仍比严格历史高 23.69%。源原件组外选择器在固定三组端点上重放，整窗有符号与运动的差都未稳定。五帧块真值选择相对整窗真值选择仅多出 0.24%–0.56%。下一轮固定组外端点及源常数组合，检验经过块内去均值并投影出两点分歧之后的剩余动态能否由合法历史和同次 Native 预测。保留同预算直接头、等能量运动和纯历史参照。先运行 `cd utility_scope/source_relative_reliability && source env.sh && python -u replay_relative_endpoints.py && python -u probe_lead_headroom.py` 核对来源、权重和组合空间，独立确认继续封存。 [覆盖与加回点](utility_scope/rayleigh_member_extension/SHEAR_RESULTS.md) · [折外选择器和真实逐帧](utility_scope/source_relative_reliability/RESULTS.md) · [动态场预登记](utility_scope/source_relative_reliability/NEXT_FIELD.md)

固定旧完整源训练时加入 30 个内容独立热对流初值，有符号和严格运动在两热对流开发面板均改善。相同加回点下实际 Native 查询保有约 1% 的独立效用。显式时间顺序与有符号支持之间的整窗交互不稳定，剪切流仍落后强历史。下一项从已经发报的剪切流训练原件核对实际时距与速度内容，用相同更新和原件采样预算检验剪切流退化能否由源覆盖解释。保持相同的运动、纯历史和岭组合参照并继续监控热对流收益。复查源身份与排重命令为 `cd utility_scope/rayleigh_member_extension && source env.sh && python -u shear_source_preflight.py`。25 个未分配热对流试验原件和独立确认速度维持封存。 [扩源及交叉机制证据](utility_scope/rayleigh_member_extension/RESULTS.md) · [剪切源预登记](utility_scope/rayleigh_member_extension/SHEAR_NEXT.md)

同 Prandtl、同物理跨度的 Rayleigh 覆盖交换未建立稳定增益。固定成员和匹配起点得到相反的活动选择效应，观察目录中的严格可比源原件较少。同一训练呈现数从 40 扩至 80 个不同热对流窗，原协议/活动面板降低 3.86%/2.65%，120 窗额外收益区间跨零且仍落后已发完整源强点。保留不同源原件内初值成员的剂量问题。下一项按冻结名单在十件已有训练原件内增加三名真实初始条件，保持文件、起点、测量样本和原生四步不变。先核对观测和真实未来内容指纹，再建单轨迹缓存。重建冻结清单的命令是 `cd utility_scope/rayleigh_source_coverage && source env.sh && python -u inventory_source.py && python -u register_member_extension.py`。独立测试速度维持封存。 [覆盖、窗数和后续范围](utility_scope/rayleigh_source_coverage/RESULTS.md)

同一次原生四步的条件响应在热对流有局部真值可达量，但两套完整源监督读出都未稳定超过冻结强点。折外接收器修正了源残差暴露，低容量局部读出留出变化很小。现已归档该方向作为主候选，保留同一正向图、匹配方向和首阶段诊断。下一轮将检验同一流动族内不同源工况覆盖能否提升合法残差状态的迁移，优先控制相同模型和物理时距，保留相同源数据预算的简单与强直接预测，显式比较历史和 Native 互补及源样本不足。已登记的 25 个未分配热对流文件只读取元数据，等候新候选冻结。恢复命令为 `cd utility_scope/native_conditional_sensitivity && source env.sh && python -u future_rayleigh_metadata.py`。使用原件等权和完整 20 帧物理 MSE。 [本轮结果及未来范围](utility_scope/native_conditional_sensitivity/RESULTS.md)

冻结强点后的零窗均四状态递推在三种子上未通过。热对流活动配对相对冻结强点、并行分别高 0.264%、0.029%。同容量状态探针的单种子信号也未复现。首帧动作能量偏高在展开前已出现。原生隐含噪声差与实际干净场差经实测符合确定性调度恒等式，普通内部解码激活在小样本中也未超过冻结强点。下一项先检验同次四步中的条件响应敏感性是否能区分实际正确方向和等能量替代。只读取同一发报的激活及可缓存导数，保持原权重和采样预算，并单列额外计算耗时。目标仍是冻结强点后真实速度的动态净收益。恢复核验命令为 `cd utility_scope/dynamic_state_context && source env.sh && python -u score_dynamic.py fits_42_480 fits_7_480 fits_109_480 --output replication && python -u aggregate_probe.py`。 [三种子与首帧归因](utility_scope/dynamic_state_context/RESULTS.md) · [同次内部激活](utility_scope/native_trace_features/RESULTS.md)

有符号效用读出在所有面板均未稳定超过同一源常数。直接奇响应在热对流活动面板低于等范数错配 1.07%，在原协议面板仍弱于偶对称。固定同一运动底座后，单种子活动面板改善 0.77% [0.62%, 1.07%]，相对偶对称的去窗均误差仍退化。当前保留局部均值修正证据，归档两个固定端点的条件混合。下一轮优先把局部状态与活动强度、观测窗均偏差分开。固定直接底座和物理速度 MSE，用窗口均值锁定和去均动态读出比较真正的时间信息。先重放逐帧及同原件动态检查，命令为 `cd utility_scope/conditional_observed_context && source env.sh && python -u inspect_response.py && python -u within_activity.py`。仅在独立的动态方向和真实强参照上同时出现可重复收益时再扩训练与确认，沿用单轨迹预算。 [当前实验证据和可复现入口](utility_scope/conditional_observed_context/RESULTS.md)

同一源选岭组合之后，当前模型在热对流原协议和活动开发面板的三种子完整误差分别低 3.74% 和 2.94%，主要来自窗均。固定岭组合时，完整 Native 查询相对同容量历史查询低 1.12% 和 1.17%，但固定纯历史时无一致收益。剪切流和圆柱冻结转移未胜实际强参照。严格运动对照的三种子重训保留热对流活动面板约 0.78% 的有符号回测优势，原协议未改善。下一项固定已发强点，按源原件交叉拟合两种合法回测输入引发的实际修正效用差。用观测内误差、纯历史与已发场的相容性考察能否预计有符号状态的独立作用。保留同容量运动、同一误差范数和完整 20 帧 MSE 对照，重点检验热对流反转窗口和剪切流反例。 [三种子、严格对照和冻结转移](utility_scope/native_phase_transfer/RESULTS.md)

同次 DiPred 的阶段关系可协助估计部分 lag4 局部关系。合法直接余差差分与对应真供体的方向余弦为 −0.019 实测、−0.029 数值。固定真实供体的离线试验显示，条件关系的局部新息优势在累积后消失。源时滞表的离线整窗改善为 3.34%/2.50%。对齐递推与相同信息并行的整窗差仅 +0.003%/−0.001%。后续应在现有开发资料中 Native 与纯历史互有胜负的工况，优先区分合法有符号估计、物理变化和强发报后动态增益。保持整窗、逐原件和同成本匹配。 [本轮诊断、训练与推理入口](utility_scope/material_innovation/vorticity_balance/conditional_residual_links/RESULTS.md)

同目标跨预测器迁移、实际发报前缀重训和首帧参数隔离已完成。独立首帧头相对冻结强组合的首帧 MSE 低 1.46% 实测、7.76% 数值，完整 20 帧变化为 −0.327% 和 +0.076%。首帧全部消错也只能解释强组合整窗的 0.721% 和 0.339%。归档这两条整窗候选，保留首帧优化证据。后续首先在第 2–20 帧上检验条件联合误差结构的可预测性。以匹配的边际误差风险和相同终态为控制，只改变跨帧方向以及同次原生阶段的时间配对。用训练原件拟合并逐原件留出，在发现可独立进入真实点修正的信号后再跑神经头。冻结强组合、单轨迹预算和独立确认沿用。当前结果可在新目录运行 `source env.sh && python partition_budget.py` 和 `python summarize.py` 复核。 [本轮结果和重放](utility_scope/material_innovation/vorticity_balance/predictor_error_transfer/RESULTS.md)

四个实测目标的相位响应与局部运动迁移已完成。观测内，局部运动校准超出实测固定凸收缩 15.07%；严格真实 20 帧中，相位神经读出未超过冻结强组合。已验证的局部运动作用在同一短辅助器的粗尺度加回点可改善 0.57% 实测、0.84% 数值，换到强组合只差 +0.028% 和 −0.045%。数值源系数在两个加回点符号一致反转。下一项固定验证目标，换严格可发行的辅助预测源，检查区分预测器相关误差和可跨预测器的共同状态。保留相同原始观测、运动幅值及预测能力对照。 [相位、神经读出和双中心结果](utility_scope/material_innovation/vorticity_balance/observed_phase_response/RESULTS.md)

已完成强组合动量的精确拆分和合法系数筛选。实际混合与端点动量线性组合的离线差在实测和数值分别为 0.00020 与 0.00361 个百分点。两轴上限来源可区分，合法系数相对强组合只低 0.053% 和 0.138%，有符号回测没有独立净益。归档这两条路线。下一项改测同窗严格短前缀中，实际小幅物理扰动引起的误差响应能否从更早的观测目标迁移到后段观测目标，并对照等能量扰动方向和原始回测误差。主干仍只发一次。 [动量分解、系数训练和方向分解](utility_scope/material_innovation/vorticity_balance/blend_momentum_interaction/RESULTS.md)

研究已恢复。空间交换在两个实际窗通过单次四步发报与缓存一致性核对。块内动量张量的五臂筛选及同权重干预已完成。三项散度来源采用同算子后，实测强组合方向的有符号离线可达降幅为 5.64%，同套强组合在数值为 8.85%。Native 和严格历史的对应值均已保留。下一项把强组合的解析动量拆为两端点动量及其二次交互项，先核对精确恒等式，再用同秩和错时序对照检验交互项是否能贡献可迁移的额外方向。只有在合法输入可估系数且超过来源匹配参照时才进入候选比较。 [在线核对](utility_scope/material_innovation/vorticity_balance/learned_state_exchange/online_verification/online.csv) · [通量筛选和同算子对照](utility_scope/material_innovation/vorticity_balance/subfilter_flux_context/RESULTS.md)

上一阶段完成了末观测坐标、无惩罚拟合和空间交换三折短预算。无惩罚居中递推在源折已高出冻结强组合 87.35% 实测、516.46% 数值。学习邻边交换在 240 步后相对冻结强组合为 −0.462% 实测、+0.119% 数值，未通过匹配机制判据。复现命令、权重记录和原始逐帧曲线见各目录。 [速度坐标与拟合诊断](utility_scope/material_innovation/vorticity_balance/observation_centered_state/RESULTS.md) · [空间交换与匹配对照](utility_scope/material_innovation/vorticity_balance/learned_state_exchange/RESULTS.md)

相同物理时距、支持条数和记录能量下，最近的有符号回测相对较早回测的整窗改善为实测 −0.044%、数值 +0.091%，分组区间都跨零。快慢档共用目标的创新已逐元素分解。保持相同合法初态时，绝对速度递推的整窗 MSE 分别高 112.43% 和 486.82%，差异在后续更新产生。下一项固定空间算子和合法输入，仅用末观测速度场作坐标原点，分别回放源拟合误差和留出误差，判断坐标偏置和组外风险的影响。继续保留相同预算的直接读出、原残差递推与冻结强组合。 [回测年龄对照](utility_scope/material_innovation/vorticity_balance/physical_support_age/RESULTS.md) · [物理创新分解](utility_scope/material_innovation/vorticity_balance/common_innovation_target/RESULTS.md)

完整合法逐帧递推与并行、仅首步构造驱动的分支在冻结强组合后整窗差不到 0.03 个百分点。按 0.02 秒拟合得到的逐步创新可在实测和数值改善约 6.45% 和 4.72%，直接对这些估计进行递推却使完整 MSE 分别高 5.47% 和 2.41%。同一线性读出按完整闭环拟合可缓解该差距，仍没有稳定超过直接读出。重新估计每帧状态水平使数值动态指标略有改善，整窗仍未通过登记。下一项固定参照及匹配训练数据，检验实际发报时距下的共龄回测能否更准确预测逐帧创新方向。快慢档与中段/靠近发报支持应按真实物理时间、记录数量及范数对齐。独立确认保持封存。 [训练、持出物理分数和闭环误差](utility_scope/material_innovation/vorticity_balance/driven_residual_state/RESULTS.md)

源组强组合上的 2,880 步匹配阶段试验完成。内部变化相对物理对照的整窗差不足 0.03 个百分点，恢复真实跨边界速度差亦未减少首帧退化。另用同一冻结组合拟合局部一步诊断，持续给真实前帧时后 19 帧低 55.56% 实测、69.09% 数值，仅给真实首帧并自由递推则高 0.55%、3.54%。下一项训练随合法发报新信息更新的残差创新，保持相同加回点、整窗访问与源划分，对同容量并行读出和只用合法首帧状态的分支。不能用离线刷新分数替代合法发报。 [完整阶段训练](utility_scope/material_innovation/vorticity_balance/blended_residual_edges/RESULTS.md) · [状态因果诊断](utility_scope/material_innovation/vorticity_balance/blend_state_transition/RESULTS.md)

数值强正交预测与实测专家组合已经重放，四条逐提前量有符号回测相对等容量运动的改善均约 0.04%，没有超过冻结强点。旧纯历史三头集成是更强的数值竞争方法。源组拟合的介质和时距组合比数值纯历史低 2.69% 配对 MSE，同时保留实测强点，现纳入正式参照。下一项冻结该组合，先在源组与留出原件上量化组合之外额外 Native 表示的符号增益，采用相同合法历史、等能量和匹配容量的对照。外推和自由空间修正先证实独立价值，再开启长预算或独立确认。 [强点回放、真实训练和单次发报](utility_scope/material_innovation/vorticity_balance/frozen_anchor_residual/RESULTS.md)

同工况、同端点和时距的实测与数值对照已完成。三种子等样本替换训练介质后，数值专训相对冻结专家组合改善 10.63%，相对现有最强数值正交参照却高 22.50%。混合训练的实测误差比对应强专家组合高 3.09%；有符号支持与同能量运动的差距不足 0.05 个百分点。下一轮先在批准的源折重建现有强数值参照，实测保留现有强组合，利用同物理尺度数据定位预测组合之外的真实有符号余差，再决定训练。 [介质、时距与物理频带复核](utility_scope/material_innovation/vorticity_balance/physical_medium_alignment/RESULTS.md)

观测终点振荡读出的两批实测重放均已完成。原队列降低 0.360% 的整窗 MSE。另 8 条同 Reynolds 组外迫端点原件上相对同折强 p 低 0.209%，组区间跨零，三个种子均输给固定同向对照。使用档案频率仅额外降低 0.127%，奇回测独立增益仍未建立。归档学习读出并保留固定对照。 [实测结果](utility_scope/material_innovation/vorticity_balance/actuation_state/RESULTS.md)

上游延迟在观测内超越三种同延迟错配，但弱于持续性。强 p 后前五帧中部波带的已测供体方向做无约束真值调幅，也只有 0.010% 的整窗空间。 [上游到达和离线边界](utility_scope/material_innovation/vorticity_balance/observed_wake_arrival/RESULTS.md)

空间尺度读出的三种子重训已完成。480 步时合法 Native 查询比等能量观察运动和同原件错窗低 0.301%、0.438%，完整 MSE 仍比强 p 高 0.276%。两带零窗均的真值投影能表达 35.98% 的未来余差。观察端积分前段好转，完整 MSE 相对 p 高 0.642%。同一动作换到已发逆 MSE 参照后全窗仍未改善，480 步两参照的逐窗对齐相关为 0.9955。归档该读出。下一项优先用已用实测及数值圆柱，在相同物理时距和空间尺度下分开测有符号对齐与增量能量，定位观测条件或介质覆盖对可迁移状态的影响。 [空间尺度、积分及锚点核验](utility_scope/material_innovation/vorticity_balance/spatial_scale_residual/RESULTS.md)

神经局部时间方向已完成。原实测相对最强 p 为 −0.246%，相对同容量自由头为 +0.175%，原件组区间均跨零。实际时间系数与离线最优半帧系数的余弦只有 0.016–0.025。下一轮把同一 p 冻结，核对已发的实测中段训练窗能否按相同原件与时距恢复匹配特征。继而用相同训练样本呈现数和同容量直接对照，区分可增加的测量数据覆盖与方向估计瓶颈。已经使用的扩展资料保持开发身份，独立确认封存。 [阶段结果](utility_scope/material_innovation/vorticity_balance/learned_forecast_phase_error/RESULTS.md)

观测内同目标正反向辅助预测已通过五帧索引、方向差目标扰动和真实原件留出检查。双向自由头相对实测最强 p 退化 3.95%，相对同容量正向头的组区间跨零。离线局地时间方向在移除预测分歧后，半帧幅度内可降低原实测整窗误差 4.53%。用合法输入学习该方向上的作用，同时保留旋转方向、正向条件与完全自由正交输出对照。 [当前证据与复现](utility_scope/material_innovation/vorticity_balance/bidirectional_observed_error/RESULTS.md)

同次 DiPred 去噪的逐帧内部变化已完成匹配的真实、错窗、物理去噪差与能量重训。内部变化在四个数值面板相对物理对照最多改善 0.172%，组区间均跨零，实测比强 p 高 5.105%。下一轮转向同一观测段内的正反向辅助回测，分离相位与观测扰动，并直接以实测强 p 为 add-back 参照。对称的观测支撑、相同原件留出和预算先固定，测试未来不进入辅助器。 [完成的内部去噪筛选](utility_scope/material_innovation/vorticity_balance/lead_conditioned_denoising/RESULTS.md)

冻结学习组合 p★ 后，全窗正交零均值和相邻帧传递均完成三折短预算。匹配并行读出复现了递推结果，实测整体误差未降低。真值投影表明现有解码空间可表示相当比例的余差。下一轮先检验同次 DiPred 去噪中内部激活与每个物理预测帧的对应能否恢复有符号方向。固定强组合，在相同局地能量和相同网络预算下比较实际内部变化、同原件错窗及物理去噪场变化，保持独立确认封存。 [当前结果与复现](utility_scope/material_innovation/vorticity_balance/orthogonal_dynamics_after_span/RESULTS.md)

同目标共同误差的自由速度修正已完成三个种子与来源、查询、子空间对照。大型数值收益主要来自学习型局地预测组合。独立重训的正交余量在新的最强数值组合上仍有约 0.64%–1.28% 的动态收益，但原实测为负。接下来把学习型预测分歧组合固定为更强数值参照，研究合法观测是否能恢复真正正交的动态误差。先核对原件覆盖与匹配直接场，再用已用实测设施的前后段方向误差核对迁移。独立确认保持封存。 [本轮结果与复现](utility_scope/material_innovation/vorticity_balance/observed_error_diagonal/RESULTS.md)

显式误差状态监督相对同容量当前读出只有 0.00024% 的原实测差距。末次激活的自由增量在数值面板改善 0.79%–0.98%，实测原件与旧普瓦捷均退化。新假设转到同一观测验证时刻的共同有符号误差。辅助器已完成三折训练和严格截点扰动核验。下一步复用这些权重，固定强已发点，以相同观测、网络和训练预算比较真实共同误差、等局部范数错配和仅有预测间分歧，继续用完整 20 帧评分。 [当前边界](utility_scope/material_innovation/vorticity_balance/supervised_residual_state/RESULTS.md) · [新辅助器和复现](utility_scope/material_innovation/vorticity_balance/observed_error_diagonal/RESULTS.md)

同冻结强已发点的旋转、白化、空间状态重训和离线误差供体已完成。原实测固定角度参数时，真实前一帧余差带来 8.54% 的整窗降幅，真实首帧仅 0.12%。合法四状态相对同容量并行改善 0.004%。下一实验固定同一已发点，用源真实未来残差监督一个具有明确物理量的局地状态，按原件留出检验状态读出和真正预测两件事。用匹配直接模型、训练目标时序错配和前向状态移除定位是否存在独立机制，完成短预算测试后按证据筛选。上一轮从新目录执行 `source env.sh && python verify_dictionary.py` 可复核。 [实现与逐帧证据](utility_scope/material_innovation/vorticity_balance/observed_direction_dictionary/RESULTS.md)

局部匹配、双向分配和显式符号检验完成。新目录的 `python score_match.py signed measured --seeds 42 7 109` 和 `python score_isolated_sign.py` 可复核。后续优先比较方向来源，而非同一差值的另一种符号参数。固定原单轨迹和强冻结参照，在既有跨组资料上对真实 Native 终态、终态阶段差与等能量纯历史方向做逐原件可辨效用分析。只有合法读出能稳定兑现真实完整误差收益时才冻结候选。 [本轮结论](utility_scope/material_innovation/vorticity_balance/local_native_correspondence/RESULTS.md)

共有实际时刻的秩与时钟约束试验已结束。复核入口为新目录下的 `python score_pairs.py factor measured` 和 `python score_zero_native.py`。接下来先分解单窗已发 Native 和最强纯历史的互补误差，固定物理时距与已登记网格，同几何按观测覆盖、真实运动和残差能量构造成对条件，检验加入当前窗几何局地对应后，原件外能否预测有符号净效用。强对照必须使用同样的可观测历史、Native 候选及预算。只在该机制比普通直接读出与经验组合更强时冻结候选，并继续保留 12 条独立确认。 [本轮结果和复现](utility_scope/material_innovation/vorticity_balance/paired_physical_residual/RESULTS.md)

完成观测后缀回归、物理时距对齐和双目标试验。实际复现从新目录执行 `source env.sh` 和 `python score_episode.py episode --role measured --seeds 42 7 109`。下一项在已使用源数据上，分开诊断同一个已发多帧强基准的剩余速度方向与局部风险大小。先冻结观测编码及直接对照，检验用一部分原件测得的有益方向能否在线性可达上限和合法直接读出中分别迁移到互斥原件。对照保留相同输入的逐帧读出与保范数错配。 [当前统一证据](utility_scope/material_innovation/vorticity_balance/episode_kernel_response/RESULTS.md)

中间去噪学习、固定最终中心补充对照，以及前缀相同的4/12帧观测验证均已完成。显式阶段或更多短误差都未胜过匹配强参照。下一项改变学习问题，先在官方源训练轨迹上构造共享观测终点的不同真实采样间隔，并始终为每个触发窗口只运行一次原生主干。比较同中心普通物理MSE与按同轨迹两种时距匹配的稳健修正。以前开封队列保留开发角色，12个新队列速度保持未开封。[阶段完整复现](utility_scope/stage_field/RESULTS.md) · [4/12帧时长与三种子](utility_scope/stage_field/HORIZON_RESULTS.md)

本轮差分速度头能从源数据学出真实库外修正，但删除观测内误差后收益几乎不变。两处已开封设施上，即使都固定同一强历史参考，保留全部主干输入仍明显输纯历史。下一项把现有单轨迹四步的中间去噪表示引入可学习的新速度残差，保持中心及场解码结构公用，同先前固定方向的阶段相关实验区分。先核对旧 score_covariance 的合法特征与冻结身份，再构造配对最终场、阶段特征、错配、历史重训。12个未开封网格记录保持元数据状态。[差分源结果](utility_scope/differential_residual/RESULTS.md) · [残差与主干在同中心后的归因](utility_scope/differential_residual/FOLLOWUP_RESULTS.md)

固定工况与强普通组合后的实验都已完成。原实测的主干超出纯历史候选，但普通组合之后能实现的额外物理收益很小。下一项试新学习方向，固定强岭中心，比较从有符号回测学习的涡量／散度局部速度修正、同容量直接向量预测和独立 X-only 重训。先用受控圆柱及原实测源检查是否降低帧差误差，外部队列保持保留。上一实验的复现从 `python operating_data.py source_selection sim_validation valid fit sim_fit train` 开始。[固定工况](utility_scope/fixed_operating/RESULTS.md) · [强组合后的方向](utility_scope/fixed_operating/RIDGE_RESULTS.md)

已完成合法观测内回测、时间跨度桥接和等秩监督拟合。下一个判别优先用旧开发数据固定几何与采样间隔，匹配观测运动幅值，在有登记驱动量时检查驱动条件。同窗比较 DiPred、强纯历史和普通组合，先用候选投影区分「主干本身几乎没有额外方向」和「有额外方向但合法输入没选到」。用整文件留出、固定采样间隔与观测特征对照，保留诊断上限和实际预测的差距。[本轮回测](utility_scope/support_match/RESULTS.md) · [等秩监督对照](utility_scope/support_basis/RESULTS.md)

源时间尺度、频域相位与单轨迹阶段关系的三组实验均结束。当前阶段相关图在原实测有残差结构信号，固定方向不能兑现物理收益。下一实验将共享历史回测和预测端的误差状态表征，先检验合法短回测的局部误差能否支持按原始文件留出时的补偿。 [时间尺度](utility_scope/turnover_transfer/RESULTS.md) · [频域对照](utility_scope/spectral_native/RESULTS.md) · [去噪阶段](utility_scope/score_covariance/RESULTS.md)

固定共同窗均值后的三种子动态核验已经完成，综合源验证相对无图像的独立改善只有 0.10%–0.36%。下一个判别问题是可观测的流动特征时间能否在同几何内识别主干修正收益，并在整文件或整族留出上超过仅用原采样间隔或持续性的模型。 [去均控制与复现](utility_scope/dynamic_isolation/RESULTS.md)

已完成 96 个同轨迹不同采样间隔的 20→20 窗口。调整采样使水槽上相对纯历史的输赢反转，数值圆柱却维持历史领先。现在检验固定基础预测的窗均值，回推图是否仍能改善真正的动态误差。[配对采样实验](utility_scope/sampling_transfer/RESULTS.md) · [去窗均控制登记](utility_scope/dynamic_isolation/PROTOCOL.md)

两处冻结评价均已完成。后续把同一采集中最后观测帧固定，再改变 20 帧样本的间隔，检验主干相对历史的落后是否在短时距已存在。 [双设施结果](utility_scope/reverse_observer/FACILITIES.md)

本轮从实测与预测参照的切分得到一个具体分叉：自参照在热对流有利于末五帧，在普通圆柱则增加误差。已在查看任一新设施的速度前固定所有 509 个依赖，两设施用同一批发布头分别报告文件等权物理误差。 [源数据、模型及匹配对照](utility_scope/reverse_observer/RESULTS.md) · [成对误差来源诊断](utility_scope/reverse_attribution/RESULTS.md)

**当前研究决策。** 在首尔和热对流上，即使按未来真值逐窗选择一个系数，当前扣除历史预测方向后剩下的一条整窗方向也只能改善 0.16% 和 0.32%。下一项应比较局部可学习方向与等秩历史方向的可达收益，再投入新的主架构。这里的上限只适用于所试方向与系数范围。[已执行的方向投影诊断](utility_scope/fixed_center/RESULTS.md)

**固定基础预测的后续检验。** 在新登记的 10 条热对流轨迹上，三个种子相对固定仿射中心的改善为 −0.16% 至 +0.83%，全部落后于纯历史重训。主种子的整窗微升来自窗均场，末五帧和去均动态误差上升。[训练、独立验证与复现入口](utility_scope/fixed_center/RESULTS.md)

**更新。** 周期剪切流两批与首尔实测的冻结结果均已完成。在这三组上，使用 DiPred 的完整候选未超过容量匹配的纯历史重训。[新数据、全部对照与逐帧曲线](utility_scope/RESULTS.md)

**数据使用史更正。** 两批输出都在本轮候选权重冻结后计分。跨仓旧评分记录表明，第一批 59 个文件中有 12 个已用于 Corrector 评分，另有 1 个用于拟合；第二批 50 个中有 8 个已用于 Corrector 评分。剩余文件也有其他评估或官方训练池使用史，严格按整个项目首次接触计，目前可认证的文件数为零。下列原始分数保留为冻结重放结果。实际训练池成员身份不能证明该文件曾产生过梯度。[逐文件使用史](utility_scope/cohorts/v5_history_files.csv) · [重新筛选后的结果](utility_scope/cohorts/v5_history_sensitivity.csv)

Use `source setup.sh` in this directory. The five v4 field panels are development evidence. Source and simulation splits, file-equivalence ledgers and all target-free model identities are versioned. The first prospective archive was opened after the SHA-256 lock had been generated and verified by the reader. The local Git commit recording that lock completed after the cache writer had begun, following a concurrent Git index lock. The model and evaluator digests were already fixed, and are reverified by each scorer.

```bash
python issue_v5_cache.py confirmation
python lineage.py sim_fit sim_validation confirmation
python unified_score.py confirmation point
python unified_score.py confirmation law
python report_fields.py confirmation freeze_confirmation.json
python cadence_test.py confirmation freeze_confirmation.json
```

The first and second prospective cohorts have now both been scored. Reproduce the second by substituting replication in the commands above, and including confirmation before replication in the lineage command. Run `python prospective_summary.py replication`, `python exact_seed_sensitivity.py replication`, `python seed_report.py` and `python band_score.py replication --check band_replication_freeze.json`. The independent reviewer compared the issued fields and complete raw losses with the locked hashes. See RESULTS.md and the two rebuttals.

The next unresolved question is which observable, within one geometry, predicts a benefit from the DiPred-conditioned field over the strongest independent history forecast. The two archives in this release can now be used to generate hypotheses about failure modes, with fresh trajectories or a new frozen predictor needed to independently confirm such a selector. Retain the generic residual and exact-budget 12-member comparison. The historical three-seed field controls and the current source-trained secondary frequency analysis are complete.

### Paired physical cadence result

The paired cadence study used the same numerical observation endpoint at both rates, identical common snapshots and unchanged single-trajectory DiPred. The two new objectives are archived. Verify the matched-budget finding from the saved model identities, file-level intervals and complete lead curves. [Cadence results and reproduction](utility_scope/cadence_train/RESULTS.md)

The next question is whether lawful observed motion identifies a **useful signed backbone direction at a common physical target time**. Keep the whole-window MSE decision and the history-only and learned-combination references. Use a file-cross-fitted diagnostic on common times with native and history forecast directions at equal energy. Separate the conditional signed alignment from estimated amplitude and cross-rate agreement. An interval with no reproducible advantage over equal-capacity observed persistence and ordinary combination stays in development. A fresh independent run requires a fixed model and a preregistered context that does not select trajectories from their future errors.

### Signed-direction and coordinate audit

The common-time experiment established an identifiable source effect of signed correspondence for the free decoder. This effect does not meet the source and external promotion criteria. The reflection constraint also failed to fix the dynamic gap. [Signed experiment data](utility_scope/signed_transfer/RESULTS.md)

The next discriminating comparison is a causal residual-increment state versus a direct full-vector decoder from the same established center. Give each the same local covariates and history refit, and isolate whether the signed channel restores real one- and four-frame dynamics. Check complete physical MSE before introducing any extra dynamical objective.

### Causal retained correction

Causal carry improved one-frame increments over the matched head. Re-centering on the stronger frozen X-only forecast improved aggregate source point risk over both previous references. The existing measured and development counterexamples remain decisive. [State and direction evidence](utility_scope/residual_state/RESULTS.md)

The next discriminating experiment is a local direction calibration trained on the observed-prefix error context and evaluated with whole-file holdouts. Measure how much a coherent alternative direction could recover on replay before spending more updates on scalar amplitude or memory. Keep the stronger frozen center and compare against the ordinary combinations on all 20 physical leads.


### 局部矩阵校准与覆盖

已完成等秩诊断、等样本量整族留出和普通圆柱内的雷诺数尾部留出。下游训练的覆盖改变了合法局部修正的方向收益，本轮的自由向量读出和末四帧回测确认均未改善已测到的跨设施迁移。 [当前结果与复现](utility_scope/direction_adaptation/RESULTS.md)

下一项优先用已登记窗口中的物理描述符做跨工况方向可预测性的诊断。固定源预测以及各档采样边界，从观测估计局部平流、涡量与可解析性，和训练覆盖距离及等容量纯历史预测一起做整组留出。元数据只用于定义整组切分。分析逐轨迹动态质量，在外层留出上保留普通强组合的比较。首条命令 `cd utility_scope/direction_adaptation && source ../shadow_operator/env.sh && python verify_records.py` 核对连用的物理分数与冻结读出；逐文件指标及其真实工况索引位于 `condition_files.csv`。


### 观测运动与隐状态输运完成

目前的 H+ 单原生残余方向即便逐块逐帧使用真值选系数，在原实测源也落后于普通凸组合。学得的隐状态输运未超静态坐标或非递推同容量对照，较长期初始扰动保留率低，高雷诺数尾部还出现整窗退化。 [两类机制与共同竞争参照](utility_scope/observed_kinematics/RESULTS.md)

下一步优先从与实际最强竞争参照的差距出发。保持普通凸/岭组合与完整自由场状态各自输出固定，在两个中心后对齐物理提前量并测等秩、等能量的历史库外方向。区分可被组合解释的模态与候选新增跨步方向。先用真值投影定位受限结构的上限，再用同一合法输入学习新增自由场。用已登记源内整组留出做机制选择，继续保留独立记录未打开。复核入口 `cd utility_scope/observed_kinematics && source env.sh && python verify_bundle.py`。


### 竞争中心后的帧间方向与幅值

固定此前的强全输入状态，普通数值圆柱存在三种子复现的帧间方向收益。删除高雷诺数训练区间后，原位的真实方向仍有上限，但学习读出的修正过强。原实测源没有得到收益。 [绝对评分、反例和配对分解](utility_scope/competitive_directions/RESULTS.md)

下一项测试能否用真实观测内回测跨工况估计系数可信度。先对旧训练数据原始轨迹做物理工况整组交叉拟合，构造与二级读出独立的训练误差。训练可学习的符号和幅值估计，对比正确回测、错位回测、活动量和只用历史的拟合，在同一方向及冻结中心上检验高尾部。执行入口 `cd utility_scope/competitive_directions && source ../observed_kinematics/env.sh && python verify_trial.py`。正式候选仍需在固定规则下同步保留同族、跨工况、实测及动态指标。


### 校准轮结束并定位工况覆盖影响

同样的源训练窗，在连续工况留出时的交叉拟合提案明显弱于工况交错、数量完全相等的提案。较长观测内回测、双系数校准与稳健分组训练都未把高尾部结果推过冻结中心。 [模型、数据和机制反例](utility_scope/episodic_calibration/RESULTS.md)

下一项从物理时间严格对齐检查方向。利用现有共享观察终点的两种采样倍率，比较快采样的偶数提前量与慢采样的前十帧。先核验方向本身的一致性与各系数误差，再检验按物理时间训练的签名能否保留同族收益并减轻整条件留出退化。旧的配对输出始终保持每次部署一条轨迹与四次去噪。可从 `cd utility_scope/episodic_calibration && source env.sh && python verify.py` 复核本轮的持久化证据。

### 公共物理时刻、空间切向与回测配对完成

已核对双倍率的公共快照及时间坐标。局部等能量互换损害高雷诺数预测，源内空间切向改进方向和增量误差。高尾部正确回测配对减少误差，完整候选仍输冻结强中心。 [结果和训练身份](utility_scope/physical_clock/RESULTS.md)

下一项先固定同一强中心，比较局部涡旋相位坐标、空间错位回测、活动量与纯历史外推对剩余误差有符号方向的可预测性。只在已登记源上按文件与整工况留出。若两个倍率出现同方向的整窗收益，再训练完整速度场并复核逐帧增量。保留 12 条未开封记录。先在 `utility_scope/physical_clock` 执行 `source env.sh && python verify.py` 锁定实际参照场和原始窗口身份。

### 涡量相位筛选结束，转向时间局部系数

慢采样的错误修正集中于长物理时距，公共时刻仍退化。在与现有模型相同的切向、节点及系数上限内，离线真值拟合留下 8.73% 的慢倍率整窗余量，整窗缩放只能有 0.72%。 [全过程与复现](utility_scope/vorticity_phase/RESULTS.md)

下一项保留固定中心和空间切向，学习一个跨提前量共享的读出，利用当前预测帧附近的原生及强历史变化和因果观测误差状态，逐提前量更新局部系数。对照同输入无递推读出、只用历史查询及错位回测，并保留三个时间节点的旧读出。先测共同物理时刻，再检验两个倍率完整 20 帧物理风险，特别是慢倍率末段。可在 `utility_scope/vorticity_phase` 运行 `source phase_env.sh && python verify_vorticity.py` 核对本阶段身份。

### 逐提前量读出完成，工况覆盖的效应已复现

在两个已登记的高尾文件上，三种子相对冻结中心的整窗 MSE 随相近工况覆盖从增多 4.29% 改为下降 9.50%。旧切向节点头保留相近工况后仍落后同覆盖的非递推头 2.79%。当前外推反例仍在。 [代码、波形和逐文件结果](utility_scope/lead_conditioned/RESULTS.md)

下一轮用多个已有圆柱工况的整组交叉拟合，等量控制训练文件与采样倍率，建立从合法观测估出的工况覆盖量。比较其能否在完整物理 MSE 下改善有符号修正，同时保留当前非递推、只读强历史查询、无附加原生特征及普通组合。区分相近工况内插值、整工况缺口及下游停用主干的价值。先运行 `cd utility_scope/lead_conditioned && source lead_env.sh && python verify_leads.py`核对现有证据，12 条保留速度暂不读取。

### 多区间覆盖已复现，观测相似性输入归档

保留相近工况与排除相近工况相比，三种子、八条圆柱开发轨迹的整窗 MSE 下降 7.57%。连续分块让全部查询距离落在新的训练距离第 95 百分位以内，新增距离的有符号读出依然没有收益。 [完整物理验证](utility_scope/coverage_conditioning/RESULTS.md)

下一轮固定同四个缺口、同预算和观测内回测，用独立 X-only 强历史中心重建同容量修正，端到端不计算 DiPred。在相同训练覆盖下和单轨迹主干版、同中心屏蔽原生查询的版本及普通组合比较。主表保留整窗、去均动态、末五帧和匹配物理时刻。首条命令为 `cd utility_scope/coverage_conditioning && source coverage_env.sh && python verify_conditioned.py`。12 条保留速度继续封存。

### 单轨迹贡献区分到了查询和可执行方向

全历史中心下，DiPred 查询在实测 MSE 只贡献约 0.6%，但第三条可施加的 DiPred 方向相对同查询的历史方向改善 10.06%。数值圆柱退化 1.68%，实测仍落后普通组合。换到冻结普通组合并允许离线最优系数时，DiPred 第三条相对历史第三条仍有 3.36% 的实测和 5.61% 的数值圆柱可达空间。第一条复现指令为 `cd utility_scope/true_history_control && source history_env.sh && python verify_history.py`。12 条新确认速度保持封存。 [完整对照、曲线和权重](utility_scope/true_history_control/RESULTS.md)

普通组合中心的两个匹配头已完成。数值圆柱相对组合改善 12.02%，但仍明显落后强 H。实测相对组合退化 0.41%，相对同查询历史方向退化 0.22%。归档固定中心的这次配方。下一项优先检查合法误差状态能否同时估计强 H 和普通组合之后的有符号逐帧剩余量。共用两种既有前向基准、同次数的 DiPred 和同一观测内回测，先做源留出匹配线性探针与方向符号误差分解，只有能分辨绝对强基准剩余误差的状态才进入非递推和递推重训。 [强中心配对原始结果](utility_scope/true_history_control/strong_base_learning/paired.csv)

### 固定损失尺度后，真实配对误差信号仍未穿过强基准

本轮的 40 个源留出系数拟合和两组各三个稠密网络已经核验。统一物理尺度修复了批次尖峰，却没有得到可同时超过强参照和空间错配读出的符号信息。复现从 `cd utility_scope/signed_residual_estimability && source estimability_env.sh && python verify_estimability.py` 开始。 [实验原件](utility_scope/signed_residual_estimability/RESULTS.md)

下一机制转向同一次 DiPred 预测的联合可靠性。先复用现有三阶段缓存，检验裁掉局部幅值与最终预测特征后，阶段间及跨物理提前量的一致性是否能在原始文件留出条件下估计修正的净效用。比较只看最终场、逐提前量独立可靠性、跨帧联合可靠性和时间错配重训。只允许用它改善有符号场修正或学习跨步误差状态，保留最强历史与普通组合的绝对门槛。12 条新确认速度继续封存。

### 联合阶段关系与强预报的局部互补性

在固定的单轨迹、两条冻结中心和四个同容量对照下，已记录去噪阶段的跨帧关系只带来约 0.13% 的额外整窗 MSE 收益，强基准对照未通过。对两条强预报直接学习效用时，联合阶段与只用最终场同分。真值诊断揭示逐空间区块明显优于只允许全场按提前量变化，且每块仍有独立的逐提前量余量。 [在线审计、逐帧和嵌套分辨率分解](utility_scope/native_joint_reliability/RESULTS.md)

下一机制优先预测局部强历史与原生相关预报的互补成分。先冻结两条参照，使用匹配的真实观测与预测特征，在原始文件留出上比较全场提前量读出、每块静态读出及局部可跨步更新的自由残差场。将配对位置错置及相同候选的普通学习型组合保留为对照。复现从 `cd utility_scope/native_joint_reliability && source joint_env.sh && python verify_joint.py` 开始。12 条独立速度继续封存。

### 局部跨步优势对抽样分布敏感

首轮局部跨步实测相对全场逐帧下降 8.77%，仍落后普通组合 25.86%。只增加实测抽样后，距普通组合缩至 2.20%，局部跨步落后静态及错配对照。平衡抽样下，替换短回测误差图的匹配重训未确认对齐信号。 [全部原始评分和成分交换](utility_scope/local_complementarity/RESULTS.md)

下一项优先检验训练得到的观测内创新状态。先让同一局部状态单元在已观测前缀内发出一步真实速度预测，再从随后实际观测的有符号创新更新状态，并沿用该单元读取冻结 DiPred 的未来预测来修正未来 20 帧。历史阶段的预测和未来阶段都用真实速度监督。对照保持相同状态及训练预算，分别替换为观测增量、绝对创新和位置错配创新。将冻结普通组合与纯历史、已登记的经验和数值强方向方法放在同一原始文件表中。现有区内短回测预训练和冻结转移证据应先核对，区别于需要跨样本未来反馈的在线更新。当前复核从 `cd utility_scope/local_complementarity && source local_env.sh && python verify_local.py --output balanced` 开始。12 条独立速度继续封存。

### 确认晚段可读性后，改查误差种类是否可迁移

逐提前量读取同一观测末状态，让强历史路径数值圆柱的末五帧状态重置差能量增加约 352 倍。实测普通组合相对自身在初始态版和逐提前量版仍退化 9.51% 与 11.05%，全过程观测增量重训在后者也更强。复核从 `cd utility_scope/observed_innovation && source innovation_env.sh && python verify_innovation.py --output persistent` 开始。 [原始配对、梯度和单轨迹回放](utility_scope/observed_innovation/RESULTS.md)

下一项先检验当前 20 帧能否辨识与真实未来基准误差相关的偏差种类。只在真实观测内用局部时移、平滑和剪切等可控操作生成误差辨识样本，监督标签使用该窗已观测的真实速度，匹配扰动能量及协方差但打乱对应关系。从训练文件拟合小型神经辨识器，保持同一原生预测和两条强中心，在原始文件留出上只计分真实未来残差及其帧差。保留原始运动、普通观测内回测及匹配打乱的同容量对照。若在实测和数值圆柱上均无真实剩余量的独立增益，停止该解释；若满足门槛，再用一致预算重训并测试真实二十帧物理 MSE。12 条独立确认数据继续封存。

### 偏差空间有局部余量，真实错开起点回放已启动

偏差预训练相对平移对照在强历史数值圆柱上改善 2.07%，整窗仍比冻结强历史高 5.93%。同一局部方向空间的真值余量约为 23% 至 27%，合法系数探针相对平移对照的改善最多 0.32%。复核从 `cd utility_scope/observed_error_types && source error_type_env.sh && python verify_error_types.py` 开始。 [自由读出、真值投影和合法系数](utility_scope/observed_error_types/RESULTS.md)

在 8 个已登记文件的 24 次真实回放上，已实现等物理时刻的配对，且更新普通组合相对 H 的组成项在两域的 MSE 均低于等能量空间平移。两条实测开发文件上的较晚组合胜 H，两条数值圆柱开发文件则由 H 胜出。先扩展到其余已登记实测与数值圆柱开发原始文件，固定间隔和整窗评估，检查已发组成项的正效用能否仅从当前一窗估计。候选训练只使用训练文件的真实结果，任何跨起点字段只供离线比较和监督。接续原件位于 `utility_scope/staggered_issue`，12 条独立确认数据继续封存。 [同步真实起点、逐文件结果和四次去噪复现](utility_scope/staggered_issue/RESULTS.md)

### 完成更新效用的三种子验证

102 条原始文件完成同目标回放。三种子在数值圆柱原协议相对冻结 H 低 2.07%，相对配对错配效用没有独立收益，仍落后矩阵响应。重设辅助标签锚点后独立增益小于 1%；空间分频的匹配原生方向读出也未通过强参照。复核从 `cd utility_scope/revision_risk && source revision_env.sh && python verify_revision.py` 开始。 [三种子物理误差及回放](utility_scope/revision_risk/RESULTS.md)、[空间分频](utility_scope/spatial_bands/RESULTS.md)

下一项基于现有可用的真实窗口，先按原始文件和共同物理提前量查找同一几何内有原生相对 H 优劣反转的组。当前错开起点面板里，普通组合胜 H 的窗口为实测 44/45、数值圆柱 0/24，跨域收益很容易被几何混杂解释。优先复用受控圆柱、连续多起点及匹配观测活动记录，在保留原始文件留出的前提下，比对合法签名风险读出、普通活动量与同容量原始状态读出，候选仍以完整 20 帧的实际强参照为准。12 条独立确认文件继续封存。

已核对原协议全部 372 个起点。原生相对 H 的原始文件内优劣反转出现在 4 条 Rayleigh–Bénard 文件和 3 条实测文件；受控圆柱的两个倍率中，分别有 4/24 和 3/24 个窗的普通组合胜 H，原生单独未胜。优先用具有原生反转的文件测试主干可用性，并把受控圆柱作为只检验组合效用的比较。 [分几何及采样倍率清单](utility_scope/revision_risk/records/preference_inventory.csv)

### 同文件排序及真实方向的后续

按固定原始文件留出完成了五个同容量臂、两个精确整窗效用臂和三个输运相容性物理臂。原协议热对流中，同文件神经监督不及预报分歧探针；观测输运相容性使 Native 排序达到 78.3%，但完整修正不胜空间错配，离线梯度余量仅 0.13%。对应实测排序低于活动和分歧探针。 [同文件完整证据](utility_scope/within_file_utility/RESULTS.md)、[物理方向证据](utility_scope/observed_transport/RESULTS.md)

下一轮先检验现有 Rayleigh–Bénard 和实测原始文件在观测活动转态处是否确有更大的动态余量。起点按当前可知的历史活动变化和全长合法性，在既有训练和开发文件中预登记，保留完整物理时钟、同一几何、逐文件留出和匹配无转态时段。新起点按已用文件的开发数据处理。先比较动态风险、已发强历史与组合之间的离线可达空间，以及邻近起点一致性。只有出现明确的动态空间再新增修正机制。12 条独立确认文件继续封存。

### 已完成观测转态配对和时序模态核验

在既有原始文件上预登记 66 对、132 个起点。热对流转态的真值时间系数上限明显大于只调幅，但匹配神经头和符号等变岭诊断都未稳定超过冻结组合。下一项保持相同点预测和空间投影，用投影后的物理矢量保留短回测的有符号时序信息，先检验整文件留出时能否预测真实 20 帧剩余动态的相位与方向。匹配错时短回测和等秩历史投影，仍用同一已发四去噪轨迹。 [转态复现、全部中间及最终证据](utility_scope/activity_transitions/RESULTS.md)

### 已完成投影回测的时序读出与强纯历史校验

真实观测回放中的时间对应与部署状态的误差已通过四步桥接拆开。进一步训练的神经匹配相对错时重训在圆柱低约 1%，相对纯历史重训高 3.17%；移除共线分量后，在更强纯历史点上也无实际改善。下一项不再从短回测中查找未来修正的矢量。用早段真实回测预测独立的观测末段误差转移，在同样的已发场、本地时间尺度、误差能量下与当前帧和错时状态比较。若存在可复核的跨步预测，再训练同容量的二十帧自由展开，使用实际点误差和动态误差评估。 [本轮复现及全部数据](utility_scope/projected_hindcast_phase/RESULTS.md)

### 已完成有符号转移、相同物理时距和初始切向

合法局部转移未稳定超过对应直接读出。把真实前帧持续项固定后，已观测回放的增量改善仍未转成自由整窗优势。离线噪声几何和一次四去噪的观测误差切向在实测转态的五帧块有同秩动态余量；同容量自由场联合训练没有兑现。接续用当前同窗的已训练充分强直接预测作为固定底座，禁止切向读出改动它，直接检验剩余误差中的有符号系数，匹配确定性方向和时间错配以及纯历史。 [本轮完整复现](utility_scope/error_transition/RESULTS.md)

### 已完成冻结神经底座和三种切向方向估计

冻结双神经点的匹配试验已验证。实测转态在固定 SimpleRes 上的切向系数上限约 1.70%，实际却未改善。固定输入幅度的离线伴随可以带来 24.62%，合法方向几乎正交，在中间去噪阶段更新也未胜强基准。转而检验观测内跨辅助预报器族的残差迁移。使用非重叠验证块分别评分可见了真误差的状态、仅预测器分歧和相同信息的运动强参照，避免在当前切向上反复调参。 [本轮实现、真实 20 帧曲线和验证记录](utility_scope/frozen_tangent_residual/RESULTS.md)

### 已完成整辅助预报器族留出与主干空间移位

按趋势、神经递推、FFORMA 和局部平流四个整族留出。在观测内独立目标的实测转态，真实有符号误差没有稳定超过测得运动及块内错时，强历史底座重训后亦然。真实完整 20→20 的离线传递确认空间输运能大幅改善已知误差的简单持续，冻结原生给出的额外位移只比强历史好 0.25%。下一项检验共享移位后新产生的误差是否能够合法估计。固定同一 SimpleRes，读取观察确定的位移及同一次原生场，对照无主干、容量匹配非递推和错时；自身状态展开，主损失仍是完整 20 帧物理 MSE。 [观测验证](utility_scope/forecaster_family_transfer/RESULTS.md)、[实际主干空间对照](utility_scope/native_carrier/RESULTS.md)

### 已完成随观察位移的神经状态与三种子

受控数值圆柱在 720 步相对并行和固定网格分别低 5.45% / 5.34%，相对上一强点的 3.35% 区间跨零。实测转态比 SimpleRes 高 1.53%。下一项只冻结现有权重，补九条既有登记的同设施受控圆柱文件，保持相同物理窗口并按雷诺数组配对。已有文件属相邻任务训练池；12 条独立确认继续封存。 [实验原件](utility_scope/material_innovation/RESULTS.md)

### 已完成九文件冻结补测和强底座复跑

同一冻结模型的 36 个窗口在受控圆柱超过主要匹配对照和强点，首帧仍明显退化。新文件的雷诺数与原拟合或开发组有重叠，保留 12 条独立确认。改为固定 prior_final 后，旧数值源首帧差距收窄但原生增量未超历史输入，实测也未超 SimpleRes。下一项固定实测 SimpleRes，验证观测能否辨明原生创新何时有独立价值。 [九文件、共同物理时刻及方向诊断](utility_scope/material_innovation/controlled_transfer/RESULTS.md) · [固定强底座检查](utility_scope/material_innovation/strong_recenter/RESULTS.md)

### 已完成有符号校准、方向上限和两项匹配训练干预

冻结三种已发点在实测转态逐段真值选择最多改善 1.04%，合法选择仍落后 SimpleRes 1.80%。允许局部签名、两秩及等能量时原生方向没有超历史控制。移动误差监督和按梯度冲突投影也均未胜相同真实预测。下一项使用固定 SimpleRes 对照，学习本次原生轨迹上的新的局部残差方向，比较同能量历史、位置错配和同容量全场回归。确认资料继续封存。 [条件校准和上限](utility_scope/material_innovation/conditional_reliability/RESULTS.md) · [移动目标](utility_scope/material_innovation/material_objective/RESULTS.md) · [梯度续训](utility_scope/material_innovation/gradient_transfer/RESULTS.md)

### 已学习局部基并在冻结强点上复核

实测转态新分支比冻结 SimpleRes 高 2.24%。同能量的合法方向仍高 0.86%，允许真值选择二维方向时可低 7.52%，纯历史及空间错配的真值上限接近。受控圆柱的匹配收益在冻结强点后消失。 [SimpleRes 匹配结果](utility_scope/material_innovation/learned_directions/RESULTS.md) · [固定强点](utility_scope/material_innovation/learned_directions/RECENTER_RESULTS.md)

下一项沿用固定实测 SimpleRes 和已用源窗，在训练原始文件构建局部观测及已发查询的近邻。匹配运动强度、提前量、位置和采样时距。分别检验只按观测、加入合法同次 Native 创新及同能量错配后的查询，在整个留出原始文件上能否前瞻预测剩余误差的方向和符号。保存各组仅在训练拟合的物理对齐及点预测误差；同一原始轨迹的错开起点只用于比较同目标残差的稳定性。两种近邻已匹配时若方向仍无复用性，优先转向条件分布下的依赖结构诊断；若 Native 邻域可稳定区分方向，才把该表示引入端到端学习并与相同合法信息的直接神经预测比较。12 条独立确认保持封存。

### 已完成跨文件残差方向与受控圆柱神经复核

实测局部方向的平均余弦比纯观测高 0.0114，整窗比 SimpleRes 仅低 0.042%，关联估计不胜训练无条件均值。受控圆柱已有三种子冻结强点收益，快慢为 18.59%/7.04%。慢倍率相对并行低 3.11%，历史、错配与首帧仍限制主张。 [可复用性诊断](utility_scope/residual_analogues/RESULTS.md) · [真实监督与三种子](utility_scope/residual_analogues/neural/RESULTS.md)

下一项优先用此前已登记的九条同设施圆柱做冻结复放，以离开这六条反复使用的文件。原生、历史和错配均冻结，逐雷诺数及真实共同物理提前量计分。此前九条文件属于相邻任务训练池，继续保留该使用史。并用同一次回放单独记首帧邻域风险，检验当前状态收益是跨帧记忆的效果，还是同几何训练学到的可平移修正。若匹配历史仍同样强，应保留受控圆柱的条件性增益，同时更换实测的训练覆盖与观测特征假设。独立确认 12 条不进入复放。

### 已完成九文件复放与实测回测读取

三种子的冻结网络在九条既有同设施文件相对强直接点低 16.72% 和 10.06%。慢倍率在完全一致物理时刻胜匹配并行 5.99%，原生条件仍不胜历史和错配。首帧退化发生在状态传播前，且主要来自分块内部。仅实测的支持读取在拟合低 4.10%，实测转态高 3.85%；各块用真值选幅上限仅 2.18%。 [九文件](utility_scope/residual_analogues/neural/frozen_transfer/RESULTS.md) · [冻结 SimpleRes 的实测读取](utility_scope/residual_analogues/neural/measured_support/RESULTS.md)

接下来分两个明确问题。实测继续冻结 SimpleRes。在原有实测拟合和开发窗上把剩余场分到相同边界处理下的旋转与梯度方向，配对检查哪些分量在跨原始文件留出仍能由观测与同次原生预报预测。保留未分解速度场作为等容量读出；平面实测的表观散度单独记录，先用实际样本核验表示再决定是否训练。受控圆柱比较匹配历史增量加到完全 X-only 的强点和原使用 Native 的强点，先沿用原文件切分重训，再用已登记九条原始文件冻结复放并计零/四次主干的成本差。后一项区分状态内部的原生增益与冻结底座中继承的原生收益。独立确认仍封存。

### 已完成底座交叉与实测分量重训

受控圆柱慢倍率的状态收益可由零 Native 路径获得，历史与原生相关点的普通各半已拿到几乎全部全窗混合可达收益。实测两种相同容量的物理分量重训各自仍比冻结 SimpleRes 高 3.57% 和 2.65%。 [底座、组合和计算](utility_scope/residual_analogues/neural/anchor_factor/RESULTS.md) · [实测物理投影](utility_scope/residual_analogues/neural/measured_components/RESULTS.md)

下一项固定圆柱各半预测为强竞争参照。先量化在与两个点之差正交的方向上，已有合法信息还能解释多少真实误差。对照相同能量、相同感受野的历史和空间错配，在原始文件留出和九文件两个已用开发组分别核验；任何额外分支始终读取同一次 Native。实测方向改为检验不同物理提前量的局部误差结构可辨识性，优先复用既有同物理目标的错开起点，分开共享测量目标引起的相关性与可从观察得到的预测信号。两条线均以绝对 MSE 和匹配强方法作为主比较，12 条独立确认不参加。

### 已分离混合余量、共享目标和部分起点覆盖

圆柱正交增量未通过同能量错配和首帧检验，匹配整文件交叉拟合增加误差。实测各起点独立生成的修正方向一致性弱，已有训练文件换起点就出现退化。增加真实起点覆盖的有符号头在 360 步于转态优于同预算重复起点，720 步差异减小且始终未胜固定 SimpleRes。 [圆柱正交增量](utility_scope/residual_analogues/neural/blend_residual/RESULTS.md) · [实测起点和同目标](utility_scope/residual_analogues/neural/shared_target/RESULTS.md)

下一项用已用实测文件检验相位误差能否跨起点复用。固定 SimpleRes，比较合法观测的局部相位和同次 Native 的相位偏移能否预测留出文件共同目标的有符号动态余量，并匹配活动幅度与物理提前量。将已发预测的局部运动配准用作小型读出诊断，比较位置与时间错配后的同容量读出；逐帧记录绝对 MSE、首帧、去窗均动态风险及方向对齐。新实验先用原有数据界定相位可辨识性，再决定是否改状态结构。12 条独立确认保持封存。

### 已完成时间奇偶、跨起点和三种子复核

时间系数真值在起点差 4 帧时能跨发行转移一部分，差 8 帧时失效。三种子神经整窗效果相对冻结 SimpleRes 不稳定，首帧的稳定改善也由偶项和历史查询复现。 [实测完整包](utility_scope/residual_analogues/neural/phase_identification/RESULTS.md)

下一项固定已有短辅助，改成观测内的重叠发行。两个不同观测截点预测同一物理目标，两个真值都位于当前 20 帧内。先检验已知误差的短时起点变化能否给出比幅度、当前观测运动和单个短发行更稳定的相位状态。保留相同时间错配对照，所有配对均按原始文件成簇。只用开发文件，独立确认保持封存。

### 已完成观测内同目标状态的真实前瞻筛选

共同观测目标上的早晚系数中度一致，迁移到较晚短发行乃至未来均未优于匹配对照。固定 SimpleRes 上真实未来整窗高 0.14%。 [原始文件配对与证据](utility_scope/residual_analogues/neural/observed_clock_bridge/RESULTS.md)

下一项更换剩余误差的坐标表示。用合法观测的局部形变和平均流向建立带符号的速度坐标，检查跨实测起点展开的旋转分量能否被留出文件的同次预报预测。先比较同维固定坐标、等能量错位坐标和只含观测运动的方向。固定 SimpleRes，强普通组合并列计分，避免只比较绝对值或局部几何重建。12 条独立确认继续封存。

### 已完成实测局部速度坐标与同能量核验

在相同物理目标，形变坐标降低了跨起点的真实剩余方向一致性。实测转态的形变读出相对等范数观测运动产生了局部收益，仍比固定 SimpleRes 高 2.73%。等能量并未解决真正的独立方向差距。 [七臂、条件对齐和完整真实发报](utility_scope/residual_analogues/neural/flow_frame/RESULTS.md)

### 已拟合新辅助并验证真实未来迁移

辅助在最短观测前缀上比 FFORMA 低 16.53% 的随后四帧 MSE。等容量出文件回测读出未优于固定 SimpleRes 或见过同文件的辅助误差读出，转态头高 6.19%。 [完整结果及使用身份](utility_scope/residual_analogues/neural/support_crossfit/RESULTS.md)

后续检查已发冻结点的误差尺度和可辨识性。复用三层正交 Haar 工具，把真实完整 20 帧后剩余场的风险和方向拆到正交空间尺度，按原始文件留出测量合法短程误差、观测运动及同次 Native 查询是否有独立的动态项增益。旧结果只比较了原生与历史候选的尺度替换。新评价固定 SimpleRes，并区分剩余误差中的符号和可稳定选择的幅度；同目标及空间错位置只用来排除共享真值和局部共线解释。独立确认继续封存。没有明确局部信号时，不追加各频带完整神经训练。

### 已完成分频、正交拟合和原实测格点复核

固定各半点在错开起点低于 SimpleRes 3.47%，低于普通组合 1.97%。约束在两点组合方向以外的拟合增量使各半点 MSE 高 1.03%。最细频带的真实余量与同位置的对称重建差有 0.363 的余弦，离线真值调幅的全窗内部上限为 3.85%。 [整窗和直接比较](utility_scope/residual_analogues/neural/band_transfer/RESULTS.md) · [原格点诊断](utility_scope/residual_analogues/neural/sampling_diagnostics/RESULTS.md)

下一项仅用当前 20 帧粗格历史、同次原生预测和既有基线，检验是否能预测离线定义的细尺度方向。按原文件等权拟合和留出，匹配粗网格运动、历史查询及空间相位错配。真实原格点只作为拟合或诊断标签。仍以固定 SimpleRes 和固定各半点的完整官方格点 20 帧 MSE 作为成功条件。独立确认保持封存。

### 已完成粗格可见性、神经细节和离线细格历史

合法读出降低重建差目标的 21.83% MSE，直接加回却使真实整窗增加 1.35%。真实速度 MSE 训练的细尺度空间状态在转态较各半点高 0.67%，并行和历史状态表现相当或更好。开放已观测真实细格的隔离诊断仍未优于粗格对照。 [完整实测证据](utility_scope/residual_analogues/neural/fine_detail/RESULTS.md)

下一项改看同一条原生去噪轨迹中的有序物理增量，在固定各半点和粗格可见方向之外还含哪些可验证误差信号。优先复用原实测已保存的四次采样轨迹。先在匹配档案中复核中间阶段取值与当前 X、Y、最终 B 一致，再显式区分末态差分、空间错位、时间乱序和真正的有符号新增方向。保持同一官方格点和固定 SimpleRes、普通组合及各半点。独立确认继续封存。

档案绑定已经通过。31 个训练原始文件、15 个开发原始文件各有一个可匹配起点。X 和 Y 逐值相同，最终 Native 最大差 1.79 × 10⁻⁷ m/s。其余 92 个已发起点没有内部阶段。下一次读出比较先只用这 46 个可匹配起点，避免重采样。 [对照记录](utility_scope/residual_analogues/neural/fine_detail/stage_binding/matched_windows.csv)

### 已完成有序去噪差与空间状态的实测复核

公开 31/15 原文件方向筛选、899/60 窗全缓存等参读出、冻结输出同能量比较和采样关系核验。候选比 SimpleRes 低 4.83%，比各半点仅低 0.11%，空间错位相当。首帧与一帧增量的退化定位在长程前，统一能量也未恢复阶段优势。 [实测结果与重现](utility_scope/residual_analogues/neural/stage_innovation/RESULTS.md)

下一项在首次原生调用同时捕获 clean99 和读出前的少量隐藏通道。先在既有开发实测窗口用固定各半点和同一物理 MSE 比较，依次控制末态、clean99 本身及同源空间错位的隐藏表示。使用原文件配对，控制通道数、空间尺度和读出预算，重点看官方全窗与首帧，以及隐藏部分是否能解释 clean99 无法解释的剩余误差。只记录同次预测已经计算的量。独立确认继续封存。

### 已完成首步隐藏读出和受控圆柱观测预检

实测首步隐藏的整窗物理 MSE 比固定各半点高 0.45%，与首步速度、空间错位和末步隐藏相当。首帧高 4.54%，等能量后仍高 1.88%。归档本读取机制，12 条独立确认保持封存。 [完整实测](utility_scope/residual_analogues/neural/early_hidden/RESULTS.md)

已在九条既有受控数值圆柱原文件上验证坐标和 144 个共同观测时刻。输运贡献对中心时间差分的宽度敏感，有效扩散拟合几乎无改善。下一轮在相同文件角色与共同物理提前量上，从冻结的各半点和 Native 发行轨迹求可见输运缺陷。先量化真值速度误差在缺陷的空间伴随方向上是否超出等能量错位和同阶运动，另用训练原文件拟合固定小读出及本次预测的合法误差状态。只有超过匹配末态差分及观测运动，并保留首帧与整窗的改善，才对新物理状态训练等容量神经读出。 [观测预检与重现命令](utility_scope/material_innovation/vorticity_balance/RESULTS.md)

### 已完成受控圆柱未来输运缺陷检验

在两倍率、分离的原始文件以及真实共同目标上，Native 输运读出最多使各半点整窗低 0.045%。离线用真实误差线性化后上限约 3%，实际缺陷方向几乎不对齐。空间读出语境改变了竞争分母，各半点低 3.38%–3.73%，只读历史的基线也获益。快速率首帧仍弱。 [完整数据、时钟、方向和对照](utility_scope/material_innovation/vorticity_balance/forecast/RESULTS.md)

下一轮冻结现有各半空间读出和历史空间读出。检查完整 20 帧的低空间频带剩余是否可由已观测回测误差预测，先比较同容量的全窗直接读出、空间递推、只读历史和空间错位。保留可直接读取当前帧条件的路径，按首帧、去窗均动态和同一物理目标评估。把常规空间改正和其后的时序增量分开计分。几何范围沿用旧开发数据，12 条独立确认继续封存。

### 已完成冻结空间底座后的三种子状态检验

运动加回测范数相对冻结各半空间点低 8.64%–18.76%，相对同输入并行低 1.97%–7.50%。同一底座和运动条件下 Native 查询相对只读历史低 3.02%–7.34%，共同目标仍低 1.44%–7.42%。有符号回测与空间错位、运动无法建立独立优势。首帧高 4.20%–7.31%，真实剩余与增量点积为正但增量能量过大。 [完整控制、真值诊断和真实发行](utility_scope/material_innovation/vorticity_balance/residual_state/RESULTS.md)

下一轮固定三种子运动状态和当前强空间点，验证只用观测和本次已发场推断修正可信度，尤其是状态初值和当前帧直接路径。匹配无回测误差、观测运动和时间错配条件，完整 20 帧物理 MSE 仍为主目标。优先检验合法头能否同时保留动态与整窗收益并修复首帧；同协议至少三种子、两倍率及原文件留出。独立确认继续封存，待候选在所声称的动力学范围和首帧条件满足后再冻结评估。

### 已完成初始修正可信度和局部动作检验

拟合的倍率与提前量参照使首帧相对冻结空间点低 5.85%–12.06%，保留整窗 8.88%–18.97% 和去窗均动态的收益。按雷诺数组留出的神经回测头不胜统一提前量。冻结相同帧能量后训练空间分配和方向旋转，仍无增益。训练内匹配头的少量整窗收益未改善首帧和 lag1 相对统一提前量的差距。 [结果与实际发行](utility_scope/material_innovation/vorticity_balance/correction_confidence/RESULTS.md)

下一轮按冻结单评价三种子运动状态和统一提前量参照的外推。先用元数据筛选尚未用于本项目逐帧评分的数值受控圆柱工况，要求原始文件及投影场内容排重，明确相邻训练池使用史。如果没有真正独立的同几何来源，继续用明确标记的同设施开发扩展，并寻找有兼容网格、动力学和采样的另一独立受控圆柱设施。冻结两个倍率、完整 20 帧、首帧和无 Native 物理参照，按当前目标分别验证实际收益和主干贡献。12 条现有独立确认保持封存。 [当前冻结单](utility_scope/material_innovation/vorticity_balance/correction_confidence/transfer_freeze.json)

### 已完成同设施追加激励设定的冻结评价

在 13 条数值轨迹的 52 个窗口中，冻结候选比同容量非递推低 3.45%，0.02 有 7.70% 优势，0.04 为 0.56% 且区间跨零。在相同十个真值时间上，差值仍为 7.60% 与 1.10%。下一项用已经开封的源窗，固定同一已发空间底座和 Native，基于实际存档的嵌套时间子序列做匹配读出。同跨度对比密采样和真实子采样，再固定采样间隔比较仅末段和更长历史。现有粗时距输入仅使用其真实观测，两个倍率用共同末段与共同未来作桥接；控制归一、输入掩码、参数和优化。主比较为留出文件整窗、共同物理时间及动态误差。12 条独立确认处于封存状态。 [真实 20 帧、配对及内容核验](utility_scope/material_innovation/vorticity_balance/calibrated_transfer/RESULTS.md)

### 已完成观测密度、跨度和物理步长的匹配检验

使用 28 条训练、6 条源留出和 9 条已登记回放。两倍率共五帧的真实观测输入以及十个共同未来速度逐元素一致。新读出的单容量并行和历史查询对照保留条件性差异，但完整观测与固定仅末帧的绝对差异在回放不足 0.4%。延长至 720 步后仍未超过已有校准运动。按时距缩放的潜更新在 0.04 的源留出整窗高 1.43%，回放低 0.44%，且首帧高 5.62%–5.91%。转向这个冻结强点之上的显式跨帧有向误差消息。先以现有最强点的真实剩余误差作监督，比较同次 Native 创新的当前时点、联合时间坐标和保能量重排。所有分支共享原生轨迹和当前帧输入，重排只用于匹配训练对照。优先查清哪一段的合法信息能预测有符号增量方向，核实任何新模型同时超过重新训练的当前帧解码和强冻结点。独立确认继续封存。 [嵌套观测实证](utility_scope/material_innovation/vorticity_balance/sampling_context/RESULTS.md) · [物理步长对照](utility_scope/material_innovation/vorticity_balance/physical_clock_cell/RESULTS.md)

### 已验证部署底座训练匹配与新残差的同设施转移

固定相同留出底座，训练上使用实际部署全拟合底座比组外底座改善 3.38%–8.73%。冻结历史消息头在 13 条追加激励文件上超旧强点 6.12%，首帧低 4.47%，但当前帧和 Native 正序消息的整窗差异落在配对噪声内。下一项用已发拟合窗口交叉两个选择。一个选择只决定监督误差 (y-v) 和训练加回点，另一个只决定 (b-v) 等条件输入，部署统一用全拟合冻结点。保持同尺度、同抽样和同结构，分析首帧与帧间动态，以及中心方向和正交方向。随后对新强点做只替换新增 Native 输入的等参训练，完全零 Native 的历史竞争继续入表。Caltech 两个低雷诺数组的文件头已验证，适合规划静止圆柱的单独压力测试。12 条独立确认仍封存。 [残差读出实证](utility_scope/material_innovation/vorticity_balance/aligned_innovations/RESULTS.md) · [外部数据资格](utility_scope/material_innovation/vorticity_balance/external_cylinder/RESULTS.md)

### 已完成训练底座四格与严格 Native 消融

目标和条件只在训练分开，所有四格统一用部署底座评价。全拟合目标是主效应，目标与条件匹配还有显著交互。追加 13 文件中，完整预测比严格零 Native 的等容量重训低 5.04%，比同底座历史替代低 1.01%；后者在 0.02 低 1.81%，在 0.04 低 0.52% 且区间跨零。下一项固定同一套全拟合强 Native 与强历史参考。按过去 20 帧的多个合法截点，预测已观测后缀，对比真实回测有符号误差、范数与错配向量。用两条强点的实际未来残差训练有符号空间修正，并检验短回测能否提升相对固定 Native、纯历史、经验权重和等容量普通直接头的收益，特别保留粗时距的失败例。Caltech Re 1890 的实测可见片段换算时距 0.08267 秒，与已训练时距不同，作为独立压力测试单列。12 条独立确认文件处于封存状态。 [配对结果与完整曲线](utility_scope/material_innovation/vorticity_balance/reference_exposure_factorial/RESULTS.md) · [外部观测时钟](utility_scope/material_innovation/vorticity_balance/external_cylinder/RESULTS.md)

### 已完成强 Native／历史混合与短回测的匹配控制

在同设施 13 条追加文件，两个冻结强点的源拟合混合相对 Native-aware 强点低 4.07%。新增正交原始观测修正较固定混合低 1.46%，三个种子均改善，去窗均动态 MSE 低 1.45%，首帧高 0.61% 且区间跨零。正交符号头与原始观测、普通直接头的整窗差接近零。下一项检验一次合法观察内适应能否直接改变剩余残差方向。先在已用源文件训练一个前缀长度可变的物理速度头，在互不重叠的截点预测短后缀，用真实已观测误差更新少量共享参数；把更新用于两条已冻结的强预测之上的正交残差条件。内层只读取当前 X，同一预算重训无适应和小型经验模型，并用分离的留出文件的完整20帧、首帧预算及共同物理时间评价。独立确认 12 条仍封存。 [实验、原始数据与完整曲线](utility_scope/material_innovation/vorticity_balance/relative_hindcast/RESULTS.md)

### 已分离短回测适应与部署剩余残差的目标错位

三种子复核中，新增无更新读出比冻结正交在源留出及登记回放低 1.84% 和 2.03%。正确梯度相对匹配无更新只改善 0.14% 和退化 0.03%，与错配重训接近。离线保持同一方向和同一已发前缀，更换加回点即可使四帧代理上的净收益变成冻结强点上的损失。下一项冻结当前无更新读出。让训练用实际未来剩余误差学习如何解释观测支持梯度，比较同容量原始观测状态、保范数错配与有符号梯度状态。观测后缀仍只用于生成窗口内状态。部署不直接把辅助速度改变量当成修正向量。评估时固定 Native 和历史锚点，并记录首帧、末五帧与共同时间。12 条独立文件继续封存。[结果、权重和复现命令](utility_scope/material_innovation/vorticity_balance/prefix_adaptation/RESULTS.md)

### 已把带符号状态与普通读出预算分开

局部观测梯度改为用部署剩余残差监督，正确符号仍与原始观测接近。将同总参数和 1,200 更新用于单一宽读出，相对串联在源留出、登记回放和追加激励低 5.34%、5.58%、3.80%。首帧各高约 2.7%–2.9%，lag1 变化小，末五帧及 lag4 仍改善。下一项冻结这条宽读出，先按提前量和窗均、动态、空间方向分解首帧的修正内积与能量。使用同源、等容量的自由残差与真实帧间增量对照，检验从观察末帧至首个已发帧的条件误差是否需要与稳态传播不同的表示。保留整窗 MSE 约束，并检查同次 Native 轨迹的时间对应能否在强底座之外提供独立方向。回放与追加激励都为已用证据，12 条独立文件仍封存。 [主表与复现](utility_scope/material_innovation/vorticity_balance/target_aligned_support/RESULTS.md)

### 首帧能量过冲已复核，增量结构仍有整窗取舍

宽读出相对串联的首帧修正方向正对齐，能量比两倍内积高 10.4%–11.3%。冻结宽读出，在新增分支使用历史查询的增量解码使三处已用面板首帧低 15.0%–16.3%，完整 20 帧低 2.46%–3.14%。同样历史查询下，自由场重训拿走大部分收益；增量再改善首帧 1.94%–2.68%，整窗则略退化。下一项保留同查询自由场作整窗主参照，固定这两种方法的权重，比较已发预测在观测到预测边界和窗口内部的误差姿态，并验证能否通过联合训练一个单一读出保住两者的收益。匹配训练总量和容量，避免再次把层数当作机制证据。先锁定实际单轨迹路径，再决定是否转入新工况。12 条独立确认仍封存。[首帧分解及等容量实证](utility_scope/material_innovation/vorticity_balance/lead_transition/RESULTS.md)

### 首帧训练信号可复现，联合精度仍缺独立整窗增益

同一结构增加归一化首帧监督后，自由场以近似相同的整窗 MSE 在三处已用面板改善首帧 19.06%–21.47%。同能量仍改善约 18%，支持修正方向改变。局部联合精度比时距和错位对照没有额外整窗收益，源拟合的两个冻结头凸组合仍为更强整窗参照。下一项冻结首帧训练自由场和强凸组合，在同一合法轨迹上按提前量估计跨帧残差的条件可预测性，先测试方向与 lag1/lag4 的匹配监督是否能增加完整窗口收益。对照应同时保持原始首帧质量和同训练预算。另核查外部实测物理时钟和原始采集身份，源外评价单列。12 条独立文件仍封存。[联合读出、首帧监督与等能量检验](utility_scope/material_innovation/vorticity_balance/joint_lead_readout/RESULTS.md)

### 空间频带收益已通过完全独立历史对照，跨帧监督仍小

在上轮首帧训练方案上增加 lag1/lag4 向量监督，整窗仅下降 0.09%–0.25%。冻结强点重训完整频带后，源留出、既有登记回放及追加激励上相对冻结混合低 3.36%、3.81%、2.68%，相对同参低带低 1.31%、1.30%、0.91%。追加激励上源拟合高带线性法及幅值法与完整频带接近，显式 Native 细节错移也几乎同分。完全严格历史端到端匹配低于完整方案，文件区间支持主干整体有用，已有冻结底座仍是重要贡献。下一项按已锁权重、完整 20 帧、严格历史和经验组合配对建立新的冻结发行方案，先核对未用文件的采集、内容指纹、物理时钟和上游使用身份。Caltech 0.062 秒只登记为时距外推压力测试，代理超时尚未获得 Re 2520 速度帧。12 条独立确认未开。 [结果、账本与算法冻结](utility_scope/material_innovation/vorticity_balance/residual_motion_objective/RESULTS.md)

### 同设施冻结复放已完成，上游主干优势仍需分解

在 16 条同设施数值轨迹上，算法冻结后发出 64 个单轨迹窗口。全频带比旧强混合低 3.60%，比完全严格历史低 10.25%。Re 1781 合计退化 0.74%，强经验高带仅落后约 0.85%。配平两条最终预测的共同误差参考后，上游锚点和后续修正的投影符号相反。下一项优先在已用源档案冻结同一锚点加回场，重训同容量上游读出，交叉替换真实对齐的 Native 查询、同窗保能量错时查询及独立历史查询。保留同源拟合强混合，报告整团雷诺数组留出、真实共同提前量和动态 MSE，先核对是否已有这组严格匹配的旧证据。独立验证需确认原文件身份、物理时钟及邻组使用史。 [结果、分解和复现](utility_scope/material_innovation/vorticity_balance/prospective_full_band/RESULTS.md)

### 已核对上游方向及跨步递推，独立物理工况仍是主要缺口

三个种子完成逐帧保幅重训、全时间 Gram 反射和等参递推四格。追加激励中 0.02 秒方向与递推交互 3.44 点，0.04 秒区间跨零。下一项先锁定正序、反射、并行四格和全频带强点的已发模型，用可核实采集及邻组使用史的独立原始轨迹验证。时钟不匹配的外部数据在登记前单列；如需新的研发证据，优先检验粗采样下用更合适的更新信用能否改善共同物理提前量，沿用原留出条件。 [机制与复现](utility_scope/material_innovation/vorticity_balance/native_query_timing/RESULTS.md)

### 已定位实际 PIV 上的失败环节，外部发报已开始

同工况 RealPDE 实测上，全频带相对 SimpleRes 低 11.61%，相对普通岭组合高 19.83%。相对旧混合，去窗均动态出现负对齐，真值调幅几乎无法恢复。普瓦捷两个原始记录已核对实际 0.10 秒采样并发出 14 个单轨迹窗口。完成另外三份已登记档案并锁定整批发报后才解码未来。未来研发优先在已用源档案固定普通岭锚点，核对实测方向学习与等预算数值训练在原始文件留出上的差；已有幅值控制作比较。 [实测失败、外部核验及续跑入口](utility_scope/material_innovation/vorticity_balance/independent_cylinder/RESULTS.md)

### 外部实测将增益定位到强组合之前

普瓦捷外部压力测试已完成。实测增量在固定普通岭后高 0.40%，同一纯历史锚点加入 Native 低 0.37%，两个区间均跨零。旧递推比并行高 2.02%。优先在具有明确采集史、视场位置和对齐物理时距的另一批实测原件上确认转移。如果先做开发消融，用已用实测原件固定档位与同一纯历史中心，分别改变视场映射及物理时距。比较条件化状态与等参数并行读出，保留普通岭与源拟合幅值。普瓦捷已有使用史，后续改动在此仅作复查。 [复现和指标](utility_scope/material_innovation/vorticity_balance/ridge_residual_modality/RESULTS.md)

### 粗钟和中心视域不足以解释外部退化，强纯历史留在主表

将新分支改为读取实际加回点已完成。原幅 Native 对等容量真零主干高 0.60%，整窗区间跨零，lag1 和 lag4 均退化。下一轮先用现有逐轨迹预测计算更强历史点之后的残差中，Native 的去窗均方向在同一未来时刻究竟还有多少可用的对齐效用，再对比从 20 帧可合法构造的回测状态。区分可用方向稀缺与读出没选对方向；只在留出条件存在净效用时为新的状态关系增加训练。Shang 与 Tu 公开 PIV 换算时距约 0.499 秒，新的三分量小体积数据仍缺整场几何可比性，暂未解码速度。 [配对物理时距](utility_scope/material_innovation/vorticity_balance/clock_view_transfer/RESULTS.md) · [实际加回点对照](utility_scope/material_innovation/vorticity_balance/conditional_native_scale/RESULTS.md) · [独立来源](utility_scope/material_innovation/vorticity_balance/clock_view_transfer/SOURCE_CHECK.md)

### 已定位强历史的训练剩余误差分布

同一实测文件由见过它的强历史锚点评分，剩余 MSE 比留出锚点低 24.54%，Native 的源拟合尺度也更小。已固化三个外层折各四个内层划分。下一项在各外层训练区域重新训练内层历史锚点，以未见该原始文件的内层模型预测构造出训练端的样本外残差。保持外层留出的历史锚点、原文件、物理时距、MSE 与合法输入一致；比较跨拟合和原同样本拟合、同样训练规模的内层重训，以及真零主干。若跨拟合仍无法兑现离线方向，用单预测轨迹误差的可辨识性指导下一种状态表征。 [当前结果与复现](utility_scope/material_innovation/vorticity_balance/native_remaining_signal/RESULTS.md) · [固定内外层划分](utility_scope/material_innovation/vorticity_balance/native_remaining_signal/inner_folds.json)

### 跨拟合路线保留为失败控制

整组和单文件跨拟合已完成。局部方向余量仍存在，按历史训练暴露改写下游任务未获得稳定整窗或动态增益。下一项在原已发工况上检查 Native 内部表示能否解释强历史剩余误差的条件方向。可先用缓存中的同一去噪轨迹检验局部比例和符号预测，配对仅最终场、同帧阶段、跨帧及错置阶段，维持真实独立纯历史训练。选择表示前先对照旧阶段实验的重叠档案。若旧表示和新的相同问题已覆盖，优先测试在一次实际去噪轨迹上形成的物理条件敏感性，验证可计算成本及其对局部动态误差的额外解释力。 [留出和输入目标分解](utility_scope/material_innovation/vorticity_balance/history_residual_crossfit/RESULTS.md)

### 局部修正符号

优先查明同一已观测目标由多个合法历史前缀预测时，符号一致性是否能解释留出文件的未来修正符号。先核对已有回测关系，再做匹配当前帧、错置与观测运动的低成本诊断。保留独立原始资料的封存状态。 [证据与复现](utility_scope/material_innovation/vorticity_balance/condition_error_tangent/RESULTS.md)

### 强历史方向的边际跨度

将当前方向余量与同时读取相同观测误差的纯历史方向做等秩嵌套投影。先核对已发布的容量与基底对照，用同一几何内现有可比较的帧间活跃度、历史模型差异和提前量研究剩余效用。分开单方向可达性、方向间冗余和合法选择的估计难度，保持独立确认封存。 [结果及可复核记录](utility_scope/material_innovation/vorticity_balance/matched_error_sign/RESULTS.md)

### 用窗均冻结对照分离后续残差动态

新增固定窗均竞争参照已核验在同一实测设施跨三种子有效。下一项先从已有数值与实测开发域识别原生 DiPred 与纯历史的相对失效区间，要求同几何、清晰物理时距；在固定窗均的前提下直接检验自由演化所需的可预测信号和错误保留时间。根据原件留出结果再决定动态模型训练或材料转移。 [完整证据和复现](utility_scope/material_innovation/vorticity_balance/matched_history_response/RESULTS.md)

### 以强基线确定动态误差的可辨识时距

先核对相同几何下原生与强历史何时发生可观测条件差异，并对快慢时距做真实物理时间匹配。将训练内的高收益与留出方向、强数值底座上的退化同时纳入设计。为新状态优先寻找在强底座之后、相对真正无主干重训和匹配直接读出仍能识别的动态量。保留独立确认封存。 [实验包和复现](utility_scope/material_innovation/vorticity_balance/residual_smoothing/RESULTS.md)

### 更换可预测残差的表示

相同物理过去和目标对齐未恢复强点后的动态收益，也不能解释已发动作的跨倍率差异。优先核对 Native 可能保留的空间位置、相位或联合置信结构，需在真实强点后与合法历史、时间错置及容量控制由同一真实监督检验。候选若在一域有稳定强基线收益，再考虑独立物理域的转移。 [结果、数据和复现](utility_scope/material_innovation/vorticity_balance/physical_support/RESULTS.md)

### 谱相位的可达余量与可预测方向

两域的保谱模对照已分清相位余量和动作错误。下一项核对单次主干中可取的、独立于当前谱相位的方向信息，重点比较强历史控制后的相位相关结构及同一局部时空块的载体一致性。坚持合法 20 帧与单轨迹，以当前强点后的实际整窗效果决定是否扩大训练。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/spectral_phase_residual/RESULTS.md)

### 将内部条件信息与最终速度方向分开

使用同一条四步轨迹，优先检验非输出等价的内部 score 或条件张量能否在固定强点之后预测有符号剩余误差。用严格的未来剩余误差留出读出，比较相同输入预算的历史特征、最终预测通道及错位置或错时间的内部张量。限制为单次主干，先在已开封原件检验。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/hodge_residual/RESULTS.md)

### 原生条件采样的跨帧几何

转向低成本离线可证伪试验。用少量同历史原生多采样诊断去窗均真实剩余方向是否偏向跨帧联合低秩空间。必须比较同频谱对角、独立种子重复、时序错配和同幅度历史方向，量化 MSE 上限。多采样仅用于离线分析，不生成监督或部署输入。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/bottleneck_residual_probe/RESULTS.md)

### 有符号状态的方向和自由递推失配

先核对旧真状态与自由状态实验是否使用同一个固定直接强点、相同后段权重和同一个前缀定义。只在缺失的条件上做配对，优先在训练端显式估计从真实残差状态到下一块的稳定性，再以同一读出的合法状态检验方向与预测误差分布。真实状态对照始终隔离，部署保留原单轨迹。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/native_covariance_geometry/RESULTS.md)

既有误差转移研究已评价真实前帧持续、定期真值刷新、冻结端点及自由运行的配对，不重复这些条件。校准运动递推在同设施不同激励数值文件上已有三种子 3.45% 的同容量非递推优势，收益主要在 0.02 秒间距。同一强点与运动递推的实测迁移和慢倍率机制仍需要证据，后续配对应优先从这些缺口出发。 [既有误差状态实验](utility_scope/error_transition/RESULTS.md) · [冻结运动递推的外折检验](utility_scope/material_innovation/vorticity_balance/calibrated_transfer/RESULTS.md)

### 在当前强点余差上从头辨识动态

冻结实测窗均强点与同种子数值全频带。先比较可由合法输入预测的低阶时空误差方向与拟合组真正剩余误差的演化，后续从真实目标共同训练状态编码和转移。与同信息并行、无主干重训共同评估，以共同物理时间或实际时距重复；旧状态只作对照。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/cross_cadence_state/RESULTS.md)

### 用更宽的已登记源条件区分余差样本量和状态机制

先审计既用更宽源档案上可统一的合法强点、真实采样时距和上游训练原件身份，严格区分拟合参考及留出标签。优先选择能改变方向的来源扩展小试验，配对独立强点、同容量并行及真无主干。当前训练内收益明显而留出对齐下降，避免仅加同样小面板的训练步。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/rotating_residual_state/RESULTS.md)

### 将剩余误差定义到已有强逻辑组合

先核对归档强组合与本轮训练窗身份和历史暴露，然后运行 `source env.sh` 与 `python fit_strong_anchor.py`。录入第 320/640 步宽、窄范围各自的并行与四状态对照。若没有独立收益，停止扩大这组旋转状态的源范围。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/source_coverage_state/RESULTS.md)

### 区分源监督梯度冲突和剩余误差信息

检查已拟合强点在两种端点上的几何梯度和首帧/其余帧夹角。`source env.sh` 后运行 `python audit_gradients.py`，保留训练与留出各几何的实际梯度。如果大误差源组主导且其他组方向冲突，以源训练几何尺度配平重新检验同一普通 MSE 对照。 [证据和复现](utility_scope/material_innovation/vorticity_balance/source_coverage_state/STRONG_RESULTS.md)

### 在强点余差上复核配平损失与主干独立价值

在 `source_coverage_state` 先用 `source env.sh` 和 `python score_balanced_loss.py` 核对种子 42。对 prior_final 后的普通与配平隔离并行补 7、109，以对应种子的相同步序和训练折计算权重。另对固定 H 训练同容量严格零主干候选，按留出原件比较当前最强的 prior_final 与普通逻辑组合。最后用过的留出面板仍为开发证据。 [证据和复现](utility_scope/material_innovation/vorticity_balance/source_coverage_state/STRONG_RESULTS.md)

### 控制真实时距后的几何留出

先运行 `source env.sh` 和 `python audit_transfer_directions.py` 重算基准效用。固定数值两真实时距及对应共同十帧，按训练端整几何留出重训相同合法模型，对重量配平和普通 MSE 都比较原件配对方向和增量能量。与已有宽源原件留出对比，用真实前态/合法状态的差距决定是否改用新误差表示。旧开发重放保持开发身份，继续封存独立确认集。 [证据和复现](utility_scope/material_innovation/vorticity_balance/source_coverage_state/REPLICATION_RESULTS.md)

### 跨几何辨别合法观测内误差方向

先用 `source env.sh` 和 `python score_cold_probe.py` 核对冷普通圆柱的合法状态读出。下一项采用外层整几何留出的同目标余差监督，让短观测内真实回测误差条件化一个从头学习的有符号状态更新。对照相同原始观测内容、按时间打乱的回测对应及无回测重训。如只能恢复实测内的调幅，保留冻结强点作为竞争参照并停止该弱机制。 [证据和复现](utility_scope/material_innovation/vorticity_balance/source_coverage_state/COLD_GEOMETRY_RESULTS.md)

### 同几何内配准主干有效与失效条件

先通过 `source env.sh` 和 `python audit_conditional_utility.py` 核对配对误差与强点选择余量。优先在现有授权档中按物理采集条件预登记同几何主干强弱组，并联合验证冻结强点与严格历史；以已实际发报的局部 Native 独立方向投影与空间或错时保持能量对照，筛选可监督的非组合方向。原 12 条封存保持封存。 [证据和复现](utility_scope/material_innovation/vorticity_balance/observed_error_transition/RESULTS.md)

### 定位同几何跨介质的首帧与有符号增量

使用已经评分的数值和实测逐窗数据，检查第一步边界跳变、末段退化与基线余差的关系。先以训练侧可取得的观测尺度和该窗的合法预测构造对应诊断，必要时在既有实测开发档按原件分折补有符号对齐和增量能量，控制时距并配对冻结运动、普通岭组合和纯历史。继续封存 12 条独立确认。 [证据和复现](utility_scope/material_innovation/vorticity_balance/deformation_residual/RESULTS.md)

### 在旧最强锚点辨别观测质量与方向辨识

保持实测冻结窗均强点、严格零 Native 点及数值已发全频带在各自精确档案。先用共同时刻的已观测前缀检查 0.02 秒中间点相对 0.04 秒局部插值的创新，按真实时距和已有 Reynolds 组控制运动幅值，随后用同窗未来仅离线核验它和已有单轨迹方向对齐的关系。用高低频增量与等功率错位控制区分观测质量和物理方向。若观察噪声解释不足，优先改用空间局部的跨帧状态辨识，保持匹配无主干头及发布强点作为晋级分母。独立确认集继续封存。 [证据和复现](utility_scope/material_innovation/vorticity_balance/boundary_transfer/RESULTS.md)

### 在实际强实测锚上验证局部条件效用

冻结原已发布窗均强点，保留同窗强零 Native 对照。在训练组内从共同十个已观测帧学习局部高频可信度和有符号场。按采集组留出做普通神经余差、加粗糙度、匹配空间错置、完全零 Native 重训。首先比较输出与实际剩余误差的对齐和能量，再比较全窗及前后段。 [证据和复现](utility_scope/material_innovation/vorticity_balance/observed_roughness/RESULTS.md)

### 扩大实测开发组并保持源和独立确认分离

先由旧元数据和使用史排除所有保留原件，到同设施未纳入当前 16 原件面板的 Reynolds 组核查两个时距和内容身份。真实原件使用史保留。用相同 Native、简单残差、严格历史和较强学习组合的冻结发行核验这些组能否改变方向假设，再考虑把短观测真实回测作为局部有符号残差状态。 [证据和复现](utility_scope/material_innovation/vorticity_balance/roughness_readout/RESULTS.md)

### 用现有合法观测预测强方法间的有符号余量

以扩展四个 Reynolds 组和已有十六原件的历史/岭全轨迹为竞争参照。先比较仅观测端的短预测误差、时距、观察内运动量和基线分歧能否按原件预测有符号 Native 余量，同 Reynolds 低高激励留作反例。若只有激励标签有效，保留其诊断价值并转向可由同窗真实观测估计的误差状态。 [证据和复现](utility_scope/material_innovation/vorticity_balance/expanded_piv/RESULTS.md)

### 固定真实监督坐标，复用上游独立交叉发行

复用 history_residual_crossfit 已有逐文件、整组及双锚点档案，避免重复重训内层旧模型。用同一真实未来物理速度给合法不同锚点监督，检查可共享的场预测能否减轻锚点身份变化造成的额外残差。对照原余差头、同容量零 Native 及实际较强冻结预测。继续以两个实测面板分别打分。 [证据和复现](utility_scope/material_innovation/vorticity_balance/piv_signed_utility/RESULTS.md)

### 同权重检验辅助锚的敏感性

固定 X、Native、回测和物理加回参照，逐一替换辅助锚为匹配的冻结零 Native 或严格历史预测。分别测量读出调整与加回点位移相抵多少，以及无干预时对真实余差的对齐和修正能量。扩展面板继续使用第 0 折；对照训练继续沿用原件切分。 [当前实验和复现](utility_scope/material_innovation/vorticity_balance/anchor_coordinate/RESULTS.md)

### 用同一原件中新起点区分样本不足与误差机制失配

同权重响应已证实共同加回能抑制辅助锚扰动。保持旧实测源原件和外层 Reynolds 分离，用精确不相交的训练窗累加合法监督；同预算比较完整、空回测、零 Native。若留出动态质量没有与完整物理 MSE 同步改善，再转向其它可验证误差表示。 [响应结果](utility_scope/material_innovation/vorticity_balance/anchor_coordinate/RESULTS.md#同权重替换辅助锚)

### 等窗数区分监督来源，并保留更强独立基线

先用同一缓存、同样每文件窗数及每步文件顺序，对照仅原边界、仅中间时间段以及同样窗数的混合，再与更宽训练窗结果配对。固定最强并行神经头及其同点历史查询，检查首五和末五帧的有符号对齐与误差能量。若改善主要随更难的训练目标出现，优先在同样训练覆盖下学习主干动态贡献的独立方向及可泛化边界。保留已开封实测组开发角色及 12 条封存原件。 [当前实测证据和复现](utility_scope/material_innovation/vorticity_balance/source_window_density/RESULTS.md)

### 将更强的等数据量控制带入快时距数值圆柱

此前快时距的数值预测有递推相对等参并行的旧增益。当前实测校准已恢复约八成两窗与六窗的误差差距。已核对 16 条既用数值受控圆柱的档案登记，原始时距 0.02 秒、每条 998 帧，原起点 38、956，200、400、600、800 四个中段可用且索引不交叠。下一轮先复用冻结数值强点签发训练中段的单轨迹缓存，再按原 Reynolds 外折匹配六窗并行、时间隔离校准、原已发的快时距状态及严格纯历史。慢时距和共同物理目标单列，两个有使用史的介质各自评分。若相同正序状态在快时距仍胜出，再测试它在不适配的物理位置和时距上怎样退回。 [数值原件登记](utility_scope/material_innovation/vorticity_balance/prospective_full_band/freeze.json) · [实测等预算结果](utility_scope/material_innovation/vorticity_balance/training_window_factor/RESULTS.md)

### 在相同强历史参考上拆开 Native 窗均与动态

直接从现有数值缓存读取单轨迹 Native，为训练中段取得相同发布纯历史读出的平均预测。固定同一历史参考与匹配预测头，分别使用原生查询、只替换窗均后保留 Native 动态、只替换去窗均动态后保留 Native 窗均，以及全纯历史查询。保持原件留出、完整 20 帧、同等训练覆盖，以发布三读出和此次幅值校准作竞争参照。12 条独立确认保持封存。本项尚未发报。 [上一轮证据和复现](utility_scope/material_innovation/vorticity_balance/numerical_window_density/RESULTS.md)

### 等预算分开原件跨时间与跨原件的方向迁移

固定已发最强 V 与 38、956 两个端点评价，新增 120、300、500、700 保留为合法有监督的开发时间段。在严格外折与添加留出同一原件的中段监督之间保持文件数、更新、每次时距和端点目标相同。首次主指标保留全部 20 帧，另外报告状态增量相对真余差的有符号内积与能量。看到评估同原件的训练是离线归因，真正的外折部署结果独立报告。独立确认仍封存。 [证据和复现](utility_scope/material_innovation/vorticity_balance/released_point_context/RESULTS.md)

### 同原件的时间迁移诊断

复用已验证的强点缓存和时间留出对照。下一实验先在训练原件中拟合由观测前缀的局部速度、流动活动量和短回测误差形成的条件状态，再按原件外折检验其对剩余误差方向的预测是否优于仅用时距及运动幅值。若有独立方向收益，再将其引入同容量残差算子重训。 [结果与隔离登记](utility_scope/material_innovation/vorticity_balance/released_point_context/RESULTS.md)

### 固定强点与窗数，比较替换训练激励范围

使用 coverage 的新中段及原原件外折，排除任何同组或近重复评价。先做匹配窗数的观测符号头与纯场值重训，检查放宽激励覆盖能否恢复严格留出的符号对齐；仅在有方向和整窗信号时增加训练量。保留 12 条独立确认封存。 [结果、证据与复现](utility_scope/material_innovation/vorticity_balance/observed_regime_transfer/RESULTS.md)

### 隔离可观察可信度的增量信息

宽覆盖直接头在较宽激励原件中段有训练覆盖收益。源时距标量已解释本轮神经可信度效应，正交有符号自由场也未在匹配对照中获益。复用冻结 V、按原件交叉拟合的直接头和现有四面板。先用外层训练内的分组留出，检验同一观测窗内的短误差重复性是否帮助识别未来物理修正效用。保留已知时距、误差能量、错位符号与错开时间的匹配对照。继续保持独立确认封存。 [已完成证据与复现](utility_scope/material_innovation/vorticity_balance/excitation_coverage/RESULTS.md)

### 隔离 Native 查询中实际有用的时间对齐

宽覆盖和 Native 的交互只在较宽激励中段有两类统计支持，追加显式查询在两个中段改善物理动态。下一项保持同一真实发布 V，在宽覆盖同一模型、原件与步数下只替换 Native 查询的物理帧对应，保留其窗均、局部能量与合理时序感受野。与严格历史替代对照一起重新拟合，先判断收益来自有序查询还是稳定的静态条件。以前的时间反射证据来自不同底座和训练窗，需在当前强点上配对。先执行 `python coverage_native_factorial.py --seed 42` 复核缓存接口，然后转入上述受控时序重训。 [四臂交互与复现](utility_scope/material_innovation/vorticity_balance/observed_error_repeatability/RESULTS.md)

### 在扩大原件后的冻结强点上核验有符号状态

已补齐 28 条原本就用于训练的旧原件，以共同 38、956 端点验证扩覆盖。扩大头在较宽工况的有符号效应只有 0.21%–0.27%，仍低于源历史第二方向。用同一源名单、更新顺序、两时距及三种子冻结对照，直接检查符号头是否利用正序 Native 和已观测误差的局部对应。先提取状态在正确回测与错时间下预测的物理增量，保持实际权重按完整逐帧 MSE 及同能量符号配对评分，再依据结果决定是否增加匹配重训。12 条独立确认保持封存。 [本阶段数据、复现及查询不变量](utility_scope/material_innovation/vorticity_balance/native_order_innovation/RESULTS.md)

### 扩大拟合池后复核原件内时段覆盖

原激励中段的混合时段信号需跨种子复核。保留时段等窗量控制，固定强 V、源历史方向、同一原件槽及两个物理时距。先在新目录运行 `source env.sh`，再执行 `python fit_temporal_coverage.py --seed 7` 与 `python score_additional.py temporal_coverage --seed 7`。若仅当前覆盖变好，继续把更新的直接头作为对照。封存确认保持。 [证据与复现](utility_scope/material_innovation/vorticity_balance/expanded_support_factorial/RESULTS.md)

### 用源内跨 Reynolds 预测检验时段互补

保持端点、中段、混合三套已训练专家，先按训练原件内层分组生成独立的直接预测，比较诚实的源拟合凸组合与固定均值。仅当可观察有符号状态能改善这组强参照与完整动态时推进神经条件读出。若长预算头跨种子改善，则以同预算复核其 Native 对照。12 条独立确认保持封存。 [真实结果与复现](utility_scope/material_innovation/vorticity_balance/window_state_observability/RESULTS.md)

### 从实测余量定位下一轮的可迁移信号

保留数值三时段及同来源三种子参照。下一步核验候选实测训练原件的身份、物理时距和锚点发行地位，仅使用已经授权的源速度扩大可比监督。先用固定锚的逐窗点积、能量及动态误差检查训练分布与实测留出是否存在共同可预测方向，再决定新状态模型或增加容量。独立确认继续封存。 [全量证据与可执行复现](utility_scope/material_innovation/vorticity_balance/temporal_expert_calibration/RESULTS.md)

### 在真正零 Native 的实测对照中分开运动和误差

固定扩大实测监督后的直接头，匹配空回测、绝对值、时间错配和等观测能量运动。在两种物理时距和早晚边界分别比较完整 MSE、动态误差和方向对齐，保留旧 Poitiers 硬负例。12 条独立确认维持封存。 [结果、原始数据和复现](utility_scope/material_innovation/vorticity_balance/measured_source_transfer/RESULTS.md)

### 定位外部强参照差的可改部分

锁定两个同设施物理时距、Poitiers 的法定观察范围与岭回归。Poitiers 窗均交换已定位跨设施差值。下一步在两个已用实测面板复算相同交换与动态去均误差，判断差异是否随真实时距和训练窗覆盖变化。已观察独立确认继续封存。 [实验结果与回执](utility_scope/material_innovation/vorticity_balance/measured_direction_identification/RESULTS.md)

### 把短期可估方向与合法初态辨识分开

先固定扩大时间覆盖后的强直接对照，用诚实原件留出判别首帧余差的物理方向是否可从当前帧及单次已发轨迹估计。以同合法输入的当前帧直接幅值作竞争对照。短回测协方差继续作为可达性诊断。12 条独立确认封存。 [证据和复现](utility_scope/material_innovation/vorticity_balance/conditional_temporal_coupling/RESULTS.md)

### 学习短物理提前量时超过源拟合持续性

保持已验证首帧点及完整逐提前量源方向为强参照。在实际 0.02、0.04 秒采样和相同原件留出中，匹配按物理时间共享与按帧索引共享的并行读出，明确短时方向能否超出已发源系数。独立确认保持封存。 [可复现记录](utility_scope/material_innovation/vorticity_balance/measured_initial_state/RESULTS.md)

### 将服务后续的隐状态与首帧输出分开

固定已发神经首帧与强直接序列。以独立多通道空间状态接受第 2–20 帧梯度，同始点比较等容量直接读出、对齐首态与等能量替代。用完全相同的全窗 MSE、源联合比较、两个采样间隔和原件留出判断独立状态是否保留后续收益，同时排除首帧退化这一代价。先以实际共同 0.04–0.12 秒区分方向与能量，再判断是否需要进入全窗跨设施验证。封存 12 条独立确认。 [实现、配对和复现](utility_scope/material_innovation/vorticity_balance/physical_horizon_state/RESULTS.md)

### 长预算之后检验跨介质的状态方向

冻结完整 20→20 与一致合法输入，先用 960 步确认整窗收益和匹配直接优势能否跨种子共存。新路线仅改变物理状态的训练覆盖，使用相同物理时距、同等更新及按原件留出的数值和实测圆柱开发窗，诊断是训练覆盖、初态方向还是跨域动态。不能同时把两个介质当同一时刻真值。把源联合和更强即时头一起报告，维持独立确认封存。 [实现和真实物理分数](utility_scope/material_innovation/vorticity_balance/private_error_state/RESULTS.md)

### 在重叠的观测带宽中检验残差方向

旧 Poitiers 的长预算复放和三种子的介质匹配已区分训练覆盖、纠正能量与方向。下一步只按授权源过去帧定义共同的有效观测带宽和活动范围，按原件留出观测内误差支持，检验能否从合法输入估计可跨介质的局部纠正方向。保持已有强锚、普通岭、即时直接、运动方向、混合训练和等能量比较。十二条独立确认继续封存，先获得强点和机制的阳性信号。 [物理比较与复现](utility_scope/material_innovation/vorticity_balance/state_medium_transfer/RESULTS.md)

### 从单轨迹真实隐藏激活检验后续帧纠正

已有两种实测时距真实接口、采样次序和缓存输出核验。在新目录先运行 `source env.sh` 与 `python audit_hidden_interface.py`。随后从已用源训练窗和原件留出读取同次隐藏张量，匹配最终物理预测、四个干净阶段和相同容量的隐藏错配控制。先检验留出的去窗均有符号效用与完整 20 帧物理 MSE，保留正交余带直接头、强同域递推和历史参照。真正随机性的证据单列。独立确认继续封存。 [隐藏激活协议](utility_scope/material_innovation/vorticity_balance/native_hidden_crosslead/PROTOCOL.md) · [当前强参照](utility_scope/material_innovation/vorticity_balance/common_observation_band/RESULTS.md)

### 解释末次隐藏状态在不同观测环境中的方向效用

固定同域的末次隐藏读出与等容量合法物理查询，分开相同原件上的输入重采样与新设施支持的标签差。先用同组原件留出和已用外部环境核对源物理时钟、观测视场和现有汇总尺度能否预测作用方向。只有超过相同直接点及匹配重训控制时才继续学习条件适应。独立确认仍封存。 [内部激活证据](utility_scope/material_innovation/vorticity_balance/native_hidden_crosslead/RESULTS.md)

### 从当前过去窗口检验残差方向的可迁移性

在已用源数据按原件与观测条件留出，固定纯实测终态模型、混合源强直接和 Native 余带点。以观测内严格前缀生成辅助短预测，用同一真实物理时距的已观察后缀测试方向效用。最先比较匹配能量、错配有符号支持、同容量合法物理观测与只预测幅度的控制。未来只能作训练标签与留出评分。完整 20 帧强点和去窗均动态都通过后再打开封存的独立确认。 [实验、原始表与复现](utility_scope/material_innovation/vorticity_balance/terminal_window_state/RESULTS.md)

### 从完整终态分量检验跨介质方向的可辨识性

固定当前最强直接点和同一合法 20→20 发报。只从真实过去的局地速度增量和单次 Native 激活预测可改变的残差方向，先用相同即时支路的直接读出、只调幅、空间错配状态和符号匹配机制组成最小判别。以两档共享物理时刻和真实整窗动态共同核验。保留两个介质的强独立模型和旧设施结果，独立确认维持封存。 [实验及原始记录](utility_scope/material_innovation/vorticity_balance/prefix_direction_transfer/RESULTS.md)

### 先对齐强点剩余误差，再检验可转移的方向信息

固定一次原生轨迹和部署强点。使用同一权重发行训练和留出锚，保留组外锚作为分布偏移对照。先探实测和数值之间共享方向是否在预登记的动力变化条件里成立。用预独立的源原件做相同容量和调幅检查，确认集维持封存。 [实验及复现](utility_scope/material_innovation/vorticity_balance/output_null_transport/RESULTS.md)


### 验证局部可解析性与残差方向

阶段差存在离线可达余量，合法系数、四帧块传播和细尺度回测未建立相对匹配对照的独立收益。下一项固定强直接预测，按留出原件检验只从过去速度得到的局部可解析性对有符号动作效用的预测，同时保留活动量、历史方向和非递推对照。仍用完整 20 帧物理 MSE 与动态误差晋级，确认集维持封存。 [完整证据与复现](utility_scope/material_innovation/vorticity_balance/issued_stage_directions/RESULTS.md)


### 按合法观测相似度寻找跨原件可迁移的修正方向

两张额外已观测快照使共同截点的短回测明显改善，真实 20 帧的收益仍不足 0.05%。下一项以已用源原件做组外配对，固定强点，检验合法历史和同次 Native 是否能找到残差方向一致的近邻。同时匹配距离、时距和活动量，比较严格历史与 Native 感知的近邻。先确定真值方向在留出近邻中的实际可转移余量，再决定是否值得为合法检索训练自由修正，独立确认继续封存。 [全部证据与复现](utility_scope/material_innovation/vorticity_balance/observed_response_reliability/RESULTS.md)


### 分离 Native 的历史一致方向与新方向

跨原件的历史近邻在冻结强点后具有动态信号，已发 Native 原始距离的等能量对照未表现独立优势。下一项使用已有共同物理时刻和重新核实过的强直接点，在源训练原件拟合历史一致方向，用真正未参与适配的原件检验 Native 创新能否贡献可预先辨识的动态方向。同一套点比较保留旧强组合、零 Native 及当前 960 步点读出。独立确认继续封存。 [实证和复现](utility_scope/material_innovation/vorticity_balance/cross_original_analogue/RESULTS.md)


### 从固定空间分解转到主干故障下的适应

空间外 Native 的局部方向不能在同源系数、观测内符号或匹配重训下获得持续独立优势。诊断中已学 Native 的小幅增益主要落在历史一致空间。下一步在已有源原件中预登记每个同几何条件、以当前原生发行的合法匹配扰动做训练应激，比较是否能从真实过去的短回测信号中学到对失效主干的稳健反应，同时保留有用主干的独立效用。推理仍使用一次真实 Native，不用地理硬门控，独立确认继续封存。 [完整配对与复现](utility_scope/material_innovation/vorticity_balance/matched_native_subspace/RESULTS.md)


### 分别估计两种预测的风险和误差相关

把一次 Native 真正参与的神经强点与纯历史神经点先共同冻结。当前相对单点的收益来自误差抵消，短回测方向和自由向量没有进一步超越简单组合。下一项只用源原件组外已发的两种点预测和真实监督，比较低维条件风险及误差内积能否从当前真实观测与合法预测分歧推断，并检验条件关系随物理时长的稳定性。固定同一组真实点、相同源训练量、同一观测范围及相同容量的直接模型，保留等权、源逐提前量融合、经验逆误差加权和旧强学习组合。用损失差对照窗口均值、去均动态以及历史活动量，确定一般的风险识别与双预测互补各自贡献。独立确认继续封存。 [依据和复现](utility_scope/material_innovation/vorticity_balance/issued_forecast_stress/RESULTS.md)


### 在统一物理坐标中直接估计有符号剩余

执行 `python audit_shared_direction.py` 可复查锚上的双时距诊断。当前两时距共同目标的真实速度剩余明显比各自分歧下的标量投影一致。下一轮以源组外发报为训练，让同一头用单窗合法过去和当次 Native 直接预测物理向量剩余，从过去共同采样时间的可观察动力方向学习坐标。只给真实速度监督，联合训练两个档的真实物理相同时点，同时保留全 20 帧 MSE 和两个强冻结组合。比照以各自分歧为坐标、等容量自由向量、等幅值错配物理坐标及去回测对照。离线跨速共同坐标和真值只保留为诊断。 [共同时点原始证据](utility_scope/material_innovation/vorticity_balance/conditional_expert_risk/shared_direction/window_summary.csv)


### 用真实已发预测器差异检验误差状态的可迁移性

同形体速度在过去可搬运，但两种残差搬运和空间坐标选择都没有建立独立增益。下一轮改用多个由合法输入真实发出的神经点作为条件变化，先取实际的 Native 神经专家、纯历史神经专家和强经验融合。每个训练案例只以对应真实未来减该预测点为监督，交叉拟合源原件并保留冻结输出。检验同一个神经误差状态在换预测器时能否生成实际有益的定向修正。留出上比较同预算的单预测器重训、去掉 Native 的合法历史路径、等效校准和强固定融合。观察误差状态若只有缩幅收益，继续保留动作能量与方向可解释量。 [旧假设反证与可用已发场](utility_scope/material_innovation/vorticity_balance/observed_residual_coordinates/RESULTS.md)

### 让观测内回测与未来强点采用匹配的残差分解

保持强逆 MSE 发报以及相同未来投影读出，用严格前缀的已观察真值构造神经代理的剩余误差。先在观测内去掉该代理与持续性及趋势预测的局部两方向分歧，再用同预算的原始残差、观测运动和错置等能量对照检验剩余部分的预测效用。以真实未来的 20 帧物理 MSE 及动态差为准，独立确认继续封存。 [当前投影基线和复现命令](utility_scope/material_innovation/vorticity_balance/actual_predictor_transfer/RESULTS.md)

### 检验能否从当前窗辨识需保留的细尺度纠正

复用 `projected_decoder_ceiling/fit_fine_coverage.py` 的分折、原件槽位与冻结 V。用只看当前真实过去的连续观测量条件化共享细尺度修正，同时匹配无条件重训、回测能量错配及同容量格点对照。首轮先用相同外层预算判断可否同时保留实测约 1.3% 与数值混合训练的收益。保留旧两域专家独立发报，以及筛掉几何混杂的按原件分层结果。封存确认继续按现有冻结规则。 [来源权衡与可重跑命令](utility_scope/material_innovation/vorticity_balance/projected_decoder_ceiling/RESULTS.md)

### 区分物理时钟和残差方向的跨设施衰减

旧普瓦捷的已学组合已主要选择实测分支，连真值辅助窗口加权也无法超过固定 V。复用 `observation_conditioned_grid/diagnose_poitiers_routing.py` 的发报和对齐明细，先在源的共同时刻对比实际时钟、尺度与动力状态下的有符号修正方向。用同物理时距、观测速率扰动和历时对照验证为何现有源段的方向无法跨设施。部署仍使用冻结 DiPred 的原生输入和一次采样，旧设施保持开发用途，独立确认继续封存。 [方向上限与回放原始表](utility_scope/material_innovation/vorticity_balance/observation_conditioned_grid/facility/routing/paired.csv)

### 在同一观测状态附近验证方向迁移

固定原已发双专家的 V 和共同物理时刻。复用 `physical_clock_actions/audit_actions.py`，训练时分开测量合法观察状态可预测的向量对齐、同一动力条件内的幅值以及不同来源中的符号。先用源训练原件和原始组留出决定局部方向条件什么样才可转移。保留等能量运动、空间错配和旧强读出，不由外域原件编号设定硬分流，也不增加主干调用。 [当前动作互换与场地留一](utility_scope/material_innovation/vorticity_balance/physical_clock_actions/RESULTS.md)

### 定位混合监督使部分工况退化的环节

复用同样 1440 步的纯数值与混合单状态检查点，在 0.02 和 0.04 秒的合格原件上量化更新方向。先匹配受控圆柱家族、Reynolds 组和物理时钟，再观察共享转移与解码层。证据若指向明显冲突，固定样本槽、预算和风险权重，加做等容量的可观察条件特化对照。没有冲突则优先复查有效数值训练覆盖和损失尺度。继续保留已发布强实测头、无规则推理和原生单轨迹预算。 [覆盖与跨设施实证](utility_scope/mixed_piv_state/RESULTS.md)

已完成上述梯度预检，混合检查点八个分折采样格中五个数值与实测整体梯度方向相抵，等混合方向在两个域仍有正的一阶下降量。按相同槽位与相同标签优先做风险权重和共享参数的匹配复训，逐原件判断哪种改变保留同设施收益并缓和数值工况损失。 [梯度预检结果](utility_scope/mixed_piv_state/supervision_gradients/mean_gradient.csv)

同样本风险尺度对照已经完成，统一分母使普通数值圆柱低 4.52%，两个实测面板分别多错 4.64% 和 6.07%。下一轮固定损失尺度并匹配可训练参数，从合法过去学习局部条件的特化状态。继续保留完全共享头与静态混合训练，同时评估方向、动态和完整物理风险。 [尺度敏感性](utility_scope/mixed_risk_scale/RESULTS.md)

### 在合法过去内辨识 Native 查询何时有用

同训练种子和逐提前量范数匹配重训下，追加 Native 方向明显帮助普通数值圆柱，实测两面板未改善。原实测面板的短回测误差分层有信号，扩展面板未复验。下一项固定当前加法状态和两种真实查询，比较只依赖历史及同次预测的神经查询可信度与简单活动量、回测误差及保留全部 Native 的模型。训练使用受控范围的真实未来损失，禁止使用实验类别作部署门控。在同几何、同物理时距和原件留出下检查是否能保留有价值的查询方向，同时接近旧实测专用头。 [匹配方向和同几何分层](utility_scope/context_conditioned_writes/RESULTS.md)

### 超过两支真实预报的固定等权组合

两支共享原生发报的真实神经预测已经形成强实测参照。后验双端点线性余量有限，训练下一步优先检验两支场值分歧之外的附加向量。使用已登记且两套最终头均未拟合的 15 条开发原件，先核查内容、上下游训练原件和标签隔离，再按同一冻结协议发行两支预测。拟合只能使用真实未来速度，验证保留同容量普通残差、固定等权、实测专用头、完整 Native 和旧 Poitiers 岭回归。比较整体动态、实际原生调用和纯历史对照，独立确认继续封存。 [新增训练元数据](utility_scope/native_query_reliability/refinement_support_metadata/receipt.json)

## 判别跨设施修正方向能否由合法过去辨识

冻结两支预报等权、同输入岭和源组两段校准。固定完整 20 帧物理指标，先检验同一修正场在等能量、同物理提前量和观察支撑匹配后，源组留出与旧 Poitiers 的对齐差异。优先测试只从当前 20 帧估计的局部运动与可测区域几何。把保留原方向的校准、方向置换和固定零增量作为对照。源组不能预测对齐时停止训练该类门控。 [已完成的方向与幅值判别](utility_scope/fixed_blend_residual/RESULTS.md)

## 测试现有方向外余差以外的可迁移表示

观测局部主轴在等能量重训下未超过固定轴和旋转轴，旧 Poitiers 的现有方向外场逐帧允许符号反转也只有 0.77% 的离线余量。保留等权、两段岭及方向外单系数三个参照。下一项先在固定已发场上比较空间相位切向量与同秩同能量的空间错配，用同设施组留出和旧 Poitiers 双向反证。真实未来只用于源拟合、离线诊断和已锁定评分。 [运动轴与符号上界](utility_scope/observed_action_axis/RESULTS.md)

## 直接检验观测内位移状态

对齐相位在三个面板均超过同能量错位离线对照，但现有压缩回测未超过简单提前量读出。固定相同输出方向和所有真实预报，分别用实际回测位移、空间错位、幅值和无位移的输入训练同一神经状态。保留早、中、晚三个检查点、强实际参照和旧设施，继续封存独立预留。 [对齐容量判别](utility_scope/fixed_phase_tangents/RESULTS.md)

## 切分初始位移可预测性和跨步遗忘

固定同一相位空间，将合法观测位移逐提前量提供给同容量读出。对比初态一次注入、永久无位移、永久错位和持续输入的简单线性读出。训练沿用原件和雷诺数分折。先验证删去位移在末帧的影响仍然可见，再用真实整窗物理风险与提前量相位读出比较。旧 Poitiers 继续开发用途。 [既有状态敏感度](utility_scope/fixed_phase_tangents/state/support_effect/lead_effects.csv)

## 分解辅助误差在实际预测链上的转移损失

持续访问已解决末段几乎无影响的问题，正式预测仍没有超过提前量相位。相同未来首四帧和校正能量下，两个同设施面板的辅助侧比发布强场多获得 2.29 和 1.44 个百分点的相对收益。下一项固定同一批真实目标和作用能量，利用旧缓存比较同一观测误差方向在 Native、SimpleRes、强直接、纯历史和强组合上的残差对齐。检查强组合解释掉的方向、首帧尺度及用真值只做离线的各自方向余量，再决定新的机制。 [同提前量的配对证据](utility_scope/fixed_phase_tangents/persistent_phase/RESULTS.md)

## 核验预测场之间剩余方向是否互补

匹配真实目标与增量能量后，从 Native 换到等权场可改善方向本身，但旧 Poitiers 的中心残差变化抵消了收益。固定强中心，比较由真实 Native、纯历史和强中心梯度生成的三条有符号方向，全部去掉已发校正所占子空间。用同容量错位和无符号重训、简单线性及实际提前量读出对照。 [发报链对齐分解](utility_scope/fixed_phase_tangents/forecast_ladder/RESULTS.md)

## 检验相位位移空间以外的预测创新

已在同能量下分解发报链，再拟合并复验三方向正交增量。有符号读出能胜旧 Poitiers 的错位重训，但对实际提前量相位的独立增益近零。转向不依赖空间位移的 Native 预测变化，先在同物理时点去掉已发校正和已核验相位方向，再和等秩纯历史及空间错配比较离线对齐余量。先用已有稳定数值条件及实测开发反例做决策，不为验证这类局部读出提前打开预留。 [三方向边界](utility_scope/fixed_phase_tangents/forecast_ladder/transport_span/RESULTS.md)

## 核验 Native 余量能否补足真实历史校正

相位外的 Native 增量有过空间错位的同秩离线优势，但强历史的上限更高。数值追加激励的实测源零样本点结果从 Native 支持恶化 0.13%。下一步先固定真实源拟合历史方向加回点，用原来源组的完全组外历史误差生成训练标签，只保留 Native 在历史平面以外且能量预算尚未使用的分量。 [同物理时钟证据](utility_scope/fixed_phase_tangents/beyond_phase_innovations/RESULTS.md)


## 检验剩余误差的局部空间表示

保持实际历史校正点与同组同目标配对。比较按局部区域展开的相位外创新、同等秩及预算的空间错位方向与原全场压缩方向，统一剔除已发修正。先查局部空间是否有超出错位和纯历史的离线余量，再决定是否训练保留空间布局的读出。已开封旧数据只作开发，保留零新增主干采样。 [原始结果和核验](utility_scope/fixed_phase_tangents/beyond_phase_innovations/HEADROOM_RESULTS.md)


## 诊断量可见后验证可学性

更高秩扩大离线 Native 余量，局部四象限未超过同秩全场平滑方向。下一轮固定强场和六维方向，先保持有符号原始空间权重坐标的稳定性，再用合法过去训练低预算读出。保留同输入时序感受野的非递推、回测错位、提前量读出及纯历史重训，只有真实整窗风险改善才扩大投入。 [等秩同能量诊断](utility_scope/fixed_phase_tangents/local_innovation_geometry/RESULTS.md)


## 在同一强点测试学习到的全场粗尺度修正

复用输运缺陷实验中同点监督的空间读出及频带诊断，先对齐旧各半参照和真正已发的历史修正强点。由真实余差直接训练空间更新。相同参数、样本、提前量和预算对照无回测、错位回测及不读 Native 的新增路径，检查收益是否由粗空间结构解释。继续使用相同完整 20 帧评价和强竞争参照。 [训练、可部署回放和物理配对](utility_scope/fixed_phase_tangents/rank_six_state/RESULTS.md)


## 使用更强的数值空间竞争参照

原空间系数在当前强点与真实同目标上获益 2.72%，且相同十个物理时刻仍有 3.49% 和 2.85%。正式加入强空间参照，与训练的粗细尺度神经余差模型做匹配比较。动力改善须与冻结空间参照、同容量普通头和纯历史条件共同复核。 [固定系数真实回放](utility_scope/fixed_phase_tangents/coarse_spatial_readout/RESULTS.md)


## 在同原件、同读出下改变训练参照

快档 0.02 秒首帧相对强空间参照多错 66.98%。固定 13 原件的雷诺数组留出、网络容量、源数据和真实物理目标，仅改变训练时加回强空间场或弱各半空间场。两个固定模型都在同一个已发强空间场上测试。分别保留快慢首帧、末段和整窗，独立确认继续封存。 [全场结果、消融与逐帧曲线](utility_scope/fixed_phase_tangents/coarse_spatial_readout/full_field/RESULTS.md)


## 在严格组外隔离下检查训练覆盖和空间容量

训练参照匹配减轻了失配，但在 13 个当前开发文件上仍未超过冻结强点，固定训集却取得约 20% 降幅。下轮把旧数值源覆盖和真实强点的训练槽结合起来，并保持两个池都按雷诺数组及内容隔离。与较轻空间头、原全场模型以及原空间参照对照。 [匹配参照、训练复放和物理时钟](utility_scope/fixed_phase_tangents/coarse_spatial_readout/matched_anchor_fit/RESULTS.md)


## 匹配两种采样步幅的回测物理时长

保留固定强空间点以及混合直接、平均倾向两种已验证竞争读出。在相同可用 20 帧内，优先对齐辅助回测的截点与验证时间段。比较相同信息和容量下真实有符号、空间错位和无回测编码。部署继续单轨迹、四次原生去噪，对完整 20 帧及快档首帧单独保留结论。独立预留继续封存。 [覆盖与有符号对照](utility_scope/fixed_phase_tangents/coarse_spatial_readout/coverage_capacity/RESULTS.md) · [实际逐帧倾向读出](utility_scope/fixed_phase_tangents/coarse_spatial_readout/residual_tendency/RESULTS.md)

## 分开检验读入参考场与输出加回点

时钟对齐和学习短回测均未改善匹配空回测。不同旧原件上，两个混合读出的三种子整窗仍落后于旧空回测递推。下一次在相同真实当前窗口上固定权重，交叉替换模型读入的强空间场和中点空间场及其输出加回点。先分辨同一读出是否对读入的参考敏感。根据结果在同组隔离下选择多参考场真残差监督或同参考场的来源覆盖控制。 [旧原件复放](utility_scope/fixed_phase_tangents/coarse_spatial_readout/mixed_clock_transfer/RESULTS.md) · [参考场干预协议](utility_scope/fixed_phase_tangents/coarse_spatial_readout/mixed_anchor_intervention/PROTOCOL.md)

## 执行配对参考场监督

同加回点更换读入参考的两组风险代价分别为 2.64% 和 2.32%。本轮保留相同训练窗口、雷诺数组隔离、宽度、预算和真实标签，仅在现有混合批次的两个当前槽中交替替换一个参考场。保留固定强点上的完整 20 帧风险为主指标，同时用同目标的另一参考场、快档首帧和末段检查训练是否只在不同风险之间重新分配。 [配对参考训练与运行入口](utility_scope/fixed_phase_tangents/coarse_spatial_readout/paired_reference_training/PROTOCOL.md)

## 对同组训练窗测量梯度相容性

用原单参考和配对训练的已有检查点冻结网络参数，计算相同训练窗口上强场早段、末段和中点整窗的损失梯度内积及范数。先区分少量快首帧的梯度弱、参考之间冲突和留出分布转移。该诊断不参与挑选留出预测，不调整冻结竞争参照，独立确认仍封存。 [配对训练的风险转移](utility_scope/fixed_phase_tangents/coarse_spatial_readout/paired_reference_training/RESULTS.md)

## 只改变首帧的训练信用分配

在原混合直接读出的训练槽、固定强空间场和配置上，试一次由训练梯度确定的首帧梯度尺度变化。用未经调整的物理整窗、首帧、末段和增量误差量化实际取舍。多参考不再同时变化，避免归因混合。相同窗口的单轨迹和四次原生去噪维持原设定。 [起点和梯度证据](utility_scope/fixed_phase_tangents/coarse_spatial_readout/reference_gradient_geometry/RESULTS.md)

## 固定主干参考后，检验可迁移的适用条件

主干通过参考场的价值在两批已开封数值窗同向，显式读取和路径增量都未建立匹配整窗收益。下轮把带 Native 的实际参考和严格纯历史路径作为两个冻结的完整竞争者，先对已有数值与实际实测原件分开估计带主干参考的效用。使用相同物理时点的观测动态与两路已发预测的合法分歧，检验能否在源训练下识别在哪些原件、帧段应利用主干。保持物理完整 20 帧主指标，加入经验和学习组合参照，不以外域真值挑分支。 [真实主干贡献](utility_scope/fixed_phase_tangents/coarse_spatial_readout/native_reference_access/RESULTS.md) · [路径零结果](utility_scope/fixed_phase_tangents/coarse_spatial_readout/forecast_path_state/RESULTS.md)

## 查明旧设施退化是否与观测支持有关

扩展实测空回测直接的有限改善在旧 Poitiers 复放消失。冻结两套设施用的原参考场与现有修正权重，只根据真实过去的测速有效区定义边沿和支持缺口附近。逐原件比较净校正、误差内积和修正能量，并保留实际与等效时距。只有定量表明局部效用与可见性共变，再比较同预算的源观测遮罩训练、同容量普通直接头与真正强参照。未来真值与测速标签继续严格隔离。 [已发设施结果和训练身份](utility_scope/fixed_phase_tangents/coarse_spatial_readout/local_reference_utility/RESULTS.md)

## 从位置与缺测转向局部有符号效用

在已有组外训练折与真实留出原件上，先比较冻结强点减历史预测的局部方向是否与过去窗口内可核对的有符号回测同向。记录预测基线难度、修正方向内积和实际增量能量，比较等能量空间错位及观测增量对照。源留出可分辨信号后才训练新增方向读出。遮罩增强保留为压力对照。 [Poitiers 归因和复现](utility_scope/fixed_phase_tangents/coarse_spatial_readout/observation_support_transfer/RESULTS.md)

## 用同预测器和跨预测器回测区分错误状态错配

先在已批准源折复核一个变长合法辅助模型。同候选和跨候选共用组隔离、实际窗口与等容量正确器，严格保持 20→20。只有同候选回测先取得相对观测运动的物理收益，再将该证据用于新主干机制。 [回测及独立发报](utility_scope/fixed_phase_tangents/coarse_spatial_readout/directional_support_probe/RESULTS.md)

## 复用旧强隐藏点做实际冻结参考

完全登录的原实测隐藏发报已经复放到原物理分数，保留已采集单轨迹字段。下一条命令须在旧强模型各外层折的许可源组内生成严格内层组外发报。随后在同参考上复训新鲜回测、观测运动和对齐控制，保留完整 20 帧与各帧段指标。 [真实结果、逐帧与复放](utility_scope/fixed_phase_tangents/coarse_spatial_readout/matched_generator_support/RESULTS.md)

## 从匹配半源效用到同强点残差转移

在同许可外层源组内按单个工况组留一发出更接近全源强度的训练参照。用二路内层和留一的实际发报作相同源窗控制，再训练匹配原始、运动及局部新鲜状态。原 64 个真实留出继续固定最强已发布隐藏点。 [组外强点、独立复放与实际配对](utility_scope/fixed_phase_tangents/coarse_spatial_readout/hidden_fresh_support/RESULTS.md)

## 用真正强参照定位剩余首段问题

最强参考、近全源组外发报和固定正确器均已存档。先在已许可源组按提前量分解首四帧可复核的参考中心误差、向量对齐和修正能量，再决定可改变结论的新状态表示。任何候选仍须以完整 20 帧相对最强参考物理风险为主要判断。 [成对试验、物理曲线与复现](utility_scope/fixed_phase_tangents/coarse_spatial_readout/hidden_near_full/RESULTS.md)

## 检查观测可见的局部细尺度分布与迁移校准

已冻结的细尺度头在原实测强点上的正结果完成三种子和完整逐帧核对。后续先用当前20帧的细尺度速度与增量，定位数值与实测推理时的无量纲输入暴露；在可复核物理特征上比较局部尺度版本、同容量全局版本和错位尺度，而非在外域直接选修正强度。 [逐帧、消融与跨介质](utility_scope/fixed_phase_tangents/coarse_spatial_readout/hidden_boundary_task/RESULTS.md)

## 在混合训练参照上分离方向与尺度

四个已有时距数值面板的局部归一化和物理复放均存档。下一项可以先固定真实强场和输出能量，在观察可得的局部速度梯度坐标中比对有符号、幅值以及错位的短回测，并同时保留混合细尺度头作强基准。 [真实逐帧、各尺度消融及复放](utility_scope/fixed_phase_tangents/coarse_spatial_readout/hidden_local_scale/RESULTS.md)

## 用同一纯历史强锚点识别 Native 的真正增量

冻结细尺度头的输出分带与训练协议。在实测及四个数值开发面板各自使用严格组外的纯历史强锚点。重训同容量的纯历史细尺度头与显式 Native 查询细尺度头，保持相同输入身份和训练预算，分别与固定强点上的完整细尺度头及笛卡尔读出配对比较。逐帧检查首段与末段，优先保留真实的后程收益。只有数值强线性/纯历史竞争、首帧退化与不可替代的 Native 增益有稳定证据，再冻结候选并开启独立确认。 [三种子与输入归因](utility_scope/fixed_phase_tangents/coarse_spatial_readout/observed_gradient_frame/RESULTS.md)

## 在冻结强细尺度点上分离首帧 Native 信息与帧间残差传递

同历史锚点实验已复验。以相同强点和同一发报的历史、Native 路径为输入，先检查首帧局部时序对应和经过去窗均的真实剩余递推是否能区分。训练有空间布局的状态候选及同容量时序卷积，保留合法即时读出与零增量初始化，分别比较完整 20 帧、首帧、lag1、lag4 和末五帧。只在有差异时添加滚动状态或断梯度重训。原开的开发面板继续使用，独立文件继续封存。 [当前已完成的同锚点证据](utility_scope/fixed_phase_tangents/coarse_spatial_readout/observed_gradient_frame/HISTORY_RESULTS.md)

## 检查可预测粗尺度运动与窗均场是否互相抵消

在同一细尺度强点上恢复可学习的 8×8 粗尺度动态分量，精确去除该分量的窗均。用同容量全粗尺度加细尺度输出作反例，比较直接卷积与单状态。逐原件分解粗尺度窗均、粗尺度动态以及细尺度对完整物理误差的贡献，保持全窗真实速度监督和现有单轨迹预算。 [先前实际递推与真实前残差离线效用](utility_scope/fixed_phase_tangents/coarse_spatial_readout/frozen_fine_temporal/RESULTS.md)

## 将有符号速度估计作为空间状态的一部分

以冻结强细尺度点为基准，把每步合法估计的带符号细尺度残差和保持空间布局的潜状态共同携带。保留即时输出支路，以相同容量比较即时提案式递推、从合法已发特征独立生成前向量的并行控制、以及真正沿用上一次拟合残差的更新。使用当前合规信息和整窗物理 MSE，不回填真实前序残差。 [现阶段归因](utility_scope/fixed_phase_tangents/coarse_spatial_readout/frozen_fine_temporal/COARSE_RESULTS.md)

## 从共同目标区分观测内误差有效时距

四状态的同预算延长、显式速度状态和阶段关系均完成。用已核验的 194 对窗口作为预先锁定的物理目标身份。先量化过去 20 帧中的短回测误差随真实观察跨度改变时的状态可辨性，以训练源组拟合、其它源组留出。学习允许不同前缀长度且感知真实时距的误差编码，强预测后的整窗校正与同容量直接无回测组共享全部合法路径、源窗口和训练预算。先比较共同物理目标上的实际点误差，若通过再验证完整20帧和独立数据。复查样本身份可执行 `source env.sh && python common_clock.py`。 [共同时间与延长预算结果](utility_scope/fixed_phase_tangents/coarse_spatial_readout/frozen_fine_temporal/BUDGET_AND_CLOCK_RESULTS.md)
