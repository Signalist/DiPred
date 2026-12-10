# Claims and counterexamples

Native 局部差分的真实符号与幅值有约 12% 的原实测可达收益。仅用合法几何读出低于 0.4%。给正确符号可产生 1.35%–1.62% 的改善，给错误符号真实幅值反而增加 6.56%–7.99% 的误差。两侧检索的原实测三种子相对锚低 2.28%，相对同种子直接矩差 0.17%，且略输绝对值和保范数错配。显式符号监督提高局地加权命中率却增加整窗误差，冻结自由场和幅值后仅重训符号也未恢复收益。旧 Poitiers 的强组合继续领先。 [实际点预测与方向定位](utility_scope/material_innovation/vorticity_balance/local_native_correspondence/RESULTS.md)

共有十个物理时刻的误差交叉二阶矩在互斥源组间稳定。基于其秩 4 空间的未来真值可重构原实测动态误差 80.57%，合法直接读出改善 4.34%，投影后只有 2.86%。共享状态在原实测较固定强点低 1.43%，仍略输同种子直接矩和错配。旧 Poitiers 混合源共享头相对旧学习组合高 3.79%。完整 Native 系统较严格零主干同容量重训低 20.37%，同一 Native 锚上的显式输入和共享状态贡献小得多。 [方向稳定性、物理预测与完整去主干](utility_scope/material_innovation/vorticity_balance/paired_physical_residual/RESULTS.md)

冻结相同实测终态点后，观测内局部回归三个种子的整窗增益为 2.19%。同容量直接矩读出与其差 0.07%，保范数错配略领先，数值面板相对自身冻结点退化 4.27%–5.11%。回测后缀可以通过改代理、提前量或辅助目标明显改善，分开测量的完整真实 20 帧收益未随之改善。新增头上使用显式 Native 的局部证据只有 0.39%，完整系统仍共用依赖 Native 的冻结参照。 [配对、部署和失败记录](utility_scope/material_innovation/vorticity_balance/episode_kernel_response/RESULTS.md)

On a stronger frozen X-only center the signed state lowers complete source risk by 2.05% versus that center and 1.49% versus the prior strong full-input forecast. The numerical slice shows 3.82% against the latter. Independent adaptive retention contributes only 0.43% one-lag improvement over a refitted fixed half-retention control. The measured source still favors ordinary learned combinations. Both already opened facilities regress, and an oracle that only rescales each complete correction nonnegatively has less than 0.22% recovery. That supports a transferred direction failure rather than simple global overcorrection for this candidate. [Source and development evidence](utility_scope/residual_state/RESULTS.md)

At common physical targets, the native direction orthogonal to the old history library offers only 0.43% more truth-assisted room than the displaced native control on numerical validation. Its measured-source room is larger. A free neural decoder reduces the full source MSE by 1.29% against a matched history-only decoder and by 2.20% against shuffled training correspondence. It increases lag-one error, trails the previous strong full-input and history models, and deteriorates on the existing NTNU development traces. A verified coordinate-reflection constraint does not remedy these problems. [Matched physical scores](utility_scope/signed_transfer/RESULTS.md)

Matching the physical observation endpoint changes when an old DiPred-conditioned correction is useful. The prior neural correction beat fixed history on 98/240 numerical source windows and switched its ordering in 32/120 paired endpoints. An honest shuffled-pair training control matches or beats the true pairing objective. Shared-time consistency reduced disagreement by 31.53% while increasing the error of the forecasts’ midpoint by 4.82%. Native alone did not exceed fixed history on these numerical windows. Previously opened MeshGraphNets shows substantial degradation of the ordinary neural refit. [Real 20-frame paired forecasts](utility_scope/cadence_train/RESULTS.md)

以同一冻结历史预测为中心，显式阶段比等容量最终点预测组完整20帧误差高1.29%（900更新）和2.28%（1,800更新）。末阶段和错位对照几乎持平。局部粗网格上真值辅助仍有额外空间，但实际网络未兑现。4帧改到12帧的同前缀合法验证，在三个非饱和初始化的种子中未胜原始运动。旧两处设施仍有更强简单或纯历史方法，无新增外部速度读入。[阶段证据](utility_scope/stage_field/RESULTS.md) · [时长证据](utility_scope/stage_field/HORIZON_RESULTS.md)

局部差分场使源整窗物理误差相对同一冻结普通岭下降4.28%，数值圆柱优于等容量直接向量头，但双倍预算缩小了总体领先。删除观测内误差值的严格重训几乎持平。已开封 MeshGraphNets 和 NTNU 的候选 MSE 则约为匹配纯历史的3.24和2.73倍。固定同一个纯历史预测作为中心可减轻失败，同权重仅换历史查询进一步消去大部分损失。阶段只支持局部方向和泛化反例。[主研究留痕](utility_scope/differential_residual/RESULTS.md) · [匹配去误差和同中心](utility_scope/differential_residual/FOLLOWUP_RESULTS.md)

扣除五条纯历史方向后，Native 的真值择优给原实测纯历史重训带来 23.45% 整窗修正空间；源训练固定系数实际取得 22.59%。同窗普通岭收益 27.26%，进一步扣除它使用的既有候选后，原实测真值上限只有 1.72%，而 11 个源域–时距单元的可部署新主干方向只在冻结岭上实现约 0.019%。有符号接口对齐在匹配活动量和能量后没有稳定改善。 [真实预测逐帧](utility_scope/fixed_operating/RESULTS.md) · [最强组合后的窗均与动态](utility_scope/fixed_operating/RIDGE_RESULTS.md)

合法的旧窗误差在观测内最后四帧能支持效用选择，相对活动量对照降低 2.93% MSE；使用同次 DiPred 预测的未来整窗收益缩到 0.26%。等容量局部系数所实现的整窗改善只有 0.027%，并在三个源域退化。真值系数上限、源验证中的微小改善和外部泛化分别保留各自证据范围。[回测因果重跑与真值方向上限](utility_scope/support_match/RESULTS.md) · [合法系数对照](utility_scope/support_basis/RESULTS.md)

原实测源的单轨迹中间相关特征可使残差相关系数估计 MSE 降低 6.44%，但其有符号点修正相对物理相关方向恶化 0.06%。在同一数据选择上，迭代尺度特征和全局相位的阴性结论都保留。 [时间尺度](utility_scope/turnover_transfer/RESULTS.md) · [频域对照](utility_scope/spectral_native/RESULTS.md) · [去噪阶段](utility_scope/score_covariance/RESULTS.md)

在保持窗均值固定的三种子实测源筛查中，空间符号图相对无图像的源增益只有 0.10%–0.36%；原实测域的三种子整窗改善仅 0.02%。普通数值圆柱的末五帧信号仍有 1.13%，但分母为绝对值图，而非实际最强模型。 [去均控制与复现](utility_scope/dynamic_isolation/RESULTS.md)

两处设施的空间图像头在主种子均优于无图像头（3.40% 与 2.07%），但均输同架构纯历史重训（34.79% 与 18.20%）。回推方向与候选库消融近似相同。 [双设施结果](utility_scope/reverse_observer/FACILITIES.md)

新数值圆柱上，相对无图像头的 3.40% 改善以窗均分量为主；相对同结构纯历史，预测误差增加 34.79%。这两个分母回答不同的问题。[独立设施结果](utility_scope/reverse_observer/FACILITIES.md)

逆向重建的源增益为 23.48% 至 63.97%，方向受限的修正预测则与仅允许候选组合的解码器相差不到 0.2%。按来源正交拆开残差图后，热对流与圆柱末段的优劣相反。独立的有符号传播仍待证实。 [源数据、模型及匹配对照](utility_scope/reverse_observer/RESULTS.md) · [成对误差来源诊断](utility_scope/reverse_attribution/RESULTS.md)

**固定基础预测的后续检验。** 在新登记的 10 条热对流轨迹上，三个种子相对固定仿射中心的改善为 −0.16% 至 +0.83%，全部落后于纯历史重训。主种子的整窗微升来自窗均场，末五帧和去均动态误差上升。[训练、独立验证与复现入口](utility_scope/fixed_center/RESULTS.md)

**更新。** 周期剪切流两批与首尔实测的冻结结果均已完成。在这三组上，使用 DiPred 的完整候选未超过容量匹配的纯历史重训。[新数据、全部对照与逐帧曲线](utility_scope/RESULTS.md)

**数据使用史更正。** 两批输出都在本轮候选权重冻结后计分。跨仓旧评分记录表明，第一批 59 个文件中有 12 个已用于 Corrector 评分，另有 1 个用于拟合；第二批 50 个中有 8 个已用于 Corrector 评分。剩余文件也有其他评估或官方训练池使用史，严格按整个项目首次接触计，目前可认证的文件数为零。下列原始分数保留为冻结重放结果。实际训练池成员身份不能证明该文件曾产生过梯度。[逐文件使用史](utility_scope/cohorts/v5_history_files.csv) · [重新筛选后的结果](utility_scope/cohorts/v5_history_sensitivity.csv)

| Claim | Direct evidence | Counterexample or remaining test |
|---|---|---|
| Training a spatial neural field can improve over simply changing the weights on twelve frozen fields. | Matched original and additional simulation source, equal-budget neural 12-member mixing, A's own blend retrain and prospective per-file results. On first-confirmation numerical cylinder, A 1113.97 and exact12 1854.15 in physical MSE ×10⁶. | Original validation and measured foil favor other models. In many domains an oracle with pixelwise access to the true future still has room within the larger library. The projection test does not establish a universal lower bound on every learned combination. |
| Frozen DiPred can contribute even when the average final q forecast is poor. | The same-source A without backbone is retrained. Complete vs X-only is 559.55 vs 626.54 on first-confirmation numerical FSI. Performance also deteriorates when the frozen model's q is replaced. Both cadence conditions improve. | On measured FSI the complete model 345.21 loses to X-only 315.53. On measured foil 24.54 loses to 19.56. The two controlled-cylinder strata contain one file each. |
| Signed, matched proxy errors give a small additional improvement over raw context in some conditions. | Compare A vs same-source raw, squared, mismatched and generic neural heads. Initial prospective numerical cylinder and FSI improve 2.3% and 2.0% against the raw head. | Source generic and signed have effectively tied joint source risk. This is currently insufficient for attributing the bulk of the field gain to the support encoder. The frozen history experts used by both paths already consume observed errors. |
| A geometry label does not determine whether the backbone is useful. | The same 11 numerical cylinder files in first confirmation show +12.3% against X-only at archive cadence and −3.8% at doubled spacing. Last observed physical frame is the same per paired origin. | Doubling cadence changes the physical duration of both observation and target. An oracle ordering is unavailable at deployment. An independent, reliable selector of cadence-dependent utility has not been established. |
| The geometry of q outside the history library may matter. | Some of q−S lies outside eight local history directions. The source-trained projected neural field beats a refit with only the history-parallel component on original validation. | Independent fixed low-frequency, rank-controlled decomposition matches the historical-subspace head. Local oracle gains vary substantially by domain. |
| The decoder contrast carries standalone information relative to X. | Matched source head with middle-step decoder contrast and mispaired refit in adapt/DECODER_RESULTS.md. | Supplying the final b recovers almost all benefit. No stable extra prediction value beyond q was demonstrated. |
| Instance adaptation can fix an identifiable short-horizon error without curing the full forecast. | Strict observed-prefix fits, delayed held observations and actual next-frame/four-frame diagnostics using one original forecast. | One-step/short-law improvements do not establish 20-frame improvements over the strongest empirical competitors; see adapt/ADAPT_RESULTS.md. |

Primary measurements, file counts, immutable locks, raw twenty leads, dynamic errors and prospective intervals appear in PROSPECTIVE_RESULTS.md. The separate conditioning and coverage scores are auxiliary and use fixed iid noise structure. Numerical and measured domains are distinct. The finite file-wise bootstrap intervals are exploratory across the several reported comparisons. The upstream training membership of the released backbone cannot be audited from these flow arrays.


**局部方向校准。** 冻结 H+ 后，源验证矩阵修正降低 2.91% MSE，同容量错位回测重训降低 3.34%。整族留出和等样本量对照将圆柱结果归因范围缩小至下游训练覆盖。几何内高雷诺数留出也出现双采样间隔反转，各区间仅两条验证轨迹。相同自由度的错位局部方向在两处开发回放达到更低的真值辅助误差。当前证据支持训练覆盖敏感性，仍需检验合法输入能否在留出工况中识别方向互补。 [原始数据、反例和覆盖控制](utility_scope/direction_adaptation/RESULTS.md)


**观测运动与跨帧状态。** 在同一 H+ 上，真实局部运动描述符相对空间错位重训的整窗优势约 0.04%。强原实测普通凸组合比真值可选的单原生方向上限仍好。把运动改用于 16×32 隐状态的输运后，静态与反向重训在两个预算下同样接近。整窗优势无法归因于观测运动所给的传播方向。高雷诺数组留出是明确反例，单种子与各尾部两条轨迹限制可推广范围。 [运动、隐状态与预算对照](utility_scope/observed_kinematics/RESULTS.md)


**强参照外的帧间方向。** 源内普通数值圆柱上，固定强全输入中心，三种子整窗 MSE 降低 3.62%，相对等容量空间错位重训降低 1.84%，去窗均动态及一帧增量也改善。原实测源轻微退化。同一圆柱几何的高雷诺数条件留出后，三个种子都输冻结中心。离线保留预测符号、仅替换幅值可以恢复 3.26% 增益，各尾部仍仅两条验证轨迹。 [三种子、真实动态与符号幅值诊断](utility_scope/competitive_directions/RESULTS.md)


**工况覆盖与可信度。** 只改变数值圆柱训练工况在内部各折的排列，同时保持每域、采样倍率和折的样本数，交叉拟合的物理 MSE 相对固定强中心从恶化 2.92% 转为改善 2.60%。交错拟合后的真实回测校准与活动量及错位回测几乎同分。较长回测的三种子平均在高雷诺数两条留出轨迹上仍高于固定中心 1.57%。分组风险训练也没有超过能量惩罚对照。 [等样本量反例、逐帧数据与部署审计](utility_scope/episodic_calibration/RESULTS.md)

**公共物理时刻和空间切向。** 30 个原始数值文件的 120 个配对终点核对了公共帧与坐标。高尾部在能量相同的情况下换用另一倍率修正使 MSE 增加 4.03%，用真值重估两轴系数可以降低 5.51%。中心切向在源内数值圆柱的完整预测降低 7.11% 整窗和 6.42% 一帧增量误差。高尾部两条文件里，正确观测回测配对相对边际保持的错位拟合改善 3.30%，完整修正仍比冻结中心多 4.53% MSE。原实测源也未改善。历史输入读出共享原生参与的冻结中心，当前比较仅测追加原生特征所贡献的作用。 [成对分解、三种子和逐帧证据](utility_scope/physical_clock/RESULTS.md)

**局部涡量相位与系数上限。** 正确配对回测相对错位和去符号在源验证只改善约 0.04%，只有增加非零输入时出现 0.60% 的独立增量。高雷诺数留出快倍率整窗改善 0.80%，慢倍率退化 10.35%，公共目标仍退化 3.37%。同一方向和幅值上限内的局部节点真值拟合在慢倍率改善 8.73%，仅真值缩放整窗改善 0.72%。两条高尾部轨迹及单种子限定证据。 [完整对照与可行系数诊断](utility_scope/vorticity_phase/RESULTS.md)

**逐提前量读出与覆盖。** 四状态相对同容量非递推头在源内数值圆柱改善 1.05%，在高雷诺数整带留出慢倍率仍比冻结中心高 6.07%。同权重重置在慢倍率末五帧降低误差。固定 2087 训练窗和 356 个选模窗，保留相近雷诺数训练文件使同一非递推头三种子平均相对冻结中心改善 9.50%，删除整带后则高 4.29%。相对同样有覆盖的旧切向节点头改善 2.79%，窗均场误差仍退化。原始两个验证文件未进入下游训练或选模，在既有项目中已使用，证据限于相近条件内插值。 [等量设计、近邻内容哈希及逐帧数据](utility_scope/lead_conditioned/RESULTS.md)

**工况覆盖的多区间重复。** 四个普通圆柱区间、八条原始开发文件，等训练量且同选模的原有神经读出对相近工况覆盖的三种子收益是 7.57%。为同容量读出加入观测相似性，替代哈希参考折为连续参考折后，验证距离超出训练 95 百分位的窗口从 29.7% 降为零，预测 MSE 仍比无附加特征高 0.80%。留一对文件风险读出中，该相似性也未超过常数或单独活动量。主干独立贡献需要同数据下不运行主干的完整基线。 [多区间原始文件、范围和风险对照](utility_scope/coverage_conditioning/RESULTS.md)

**端到端历史对照与同查询空间方向。** 禁止构造和前向运行 DiPred 后，独立纯历史管线在八个窗仍与缓存逐值一致。固定同一历史中心并配对重训，单轨迹查询在 15 条实测开发文件仅改善 0.57% 至 0.59%，数值圆柱横跨覆盖方式与种子无稳定收益。保持同查询、同参数及二条共享方向，第三条 DiPred 方向使实测 MSE 三种子下降 10.06%，且改善去均动态和 lag1。八条数值圆柱退化 1.68%，实测比普通组合高 19.65%。移除第三系数后，实测领先从 10.37% 缩小到 0.30%，固定前两条系数的真值诊断仍显示圆柱的几何上限，指向可行系数估计的问题。样本内回测是输入背景，本次归因是可施加的方向。旧实测参与过校验和选模，保留文件尚未开封。 [原始物理窗、三种子与部署核验](utility_scope/true_history_control/RESULTS.md)

**更换强中心后的可达空间与可用空间。** 冻结普通组合时，离线 DiPred 第三方向相对同秩历史方向在实测和数值圆柱分别改善 3.36% 和 5.61%。监督学习的同查询读出在实测并未达到固定组合，数值虽超过组合但仍落后强历史预测器。强中心的绝对误差和等秩机制对照均不可由更弱中心的收益替代。 [原始窗、训练和配对对照](utility_scope/true_history_control/strong_base_learning/paired.csv)

**可估计性与训练目标必须分开。** 在冻结 H+ 和普通组合上，方向最优系数分别可改善实测 18.75% / 9.18%，但由合法观测内有符号误差估出的系数未胜绝对和空间错配对照。数值约 48%–50% 的符号命中率在固定幅值后仍无法给中心带来净益。放开方向限制的稠密头初期有极端归一化权重。统一物理损失尺度后，同批次尖峰消失，数值组合改善 5.66%，但比强历史差 88.54%，且未胜配对运动对照。实测比冻结组合差 4.10%，亦未胜错配。这些结果限制已试表示与训练配方。 [所有匹配输入、训练曲线和实际单轨迹审计](utility_scope/signed_residual_estimability/RESULTS.md)

**单个生成路径内的跨帧阶段关系。** 在 63 个原始开发文件、两条冻结中心和同容量同抽样读出下，物理帧 lag1、lag4 的联合关系相对同帧阶段仅改善 0.13% 左右。时间错配重训仍接近联合组，普通组合中心的实测 MSE 比自身冻结基准高 1.09%。再把合法的两条强预报都供给相对效用读出时，联合阶段与最终场几乎等分。真实未来拟合的局部结合比例仍有数值 9.55%、实测 7.03% 的可达空间。本轮证据限制所试联合表示与读出。1,344 个数值窗口的阶段回放与原点预测逐值一致，部署仍为同一轨迹四次去噪。 [完整指标与合法性审计](utility_scope/native_joint_reliability/RESULTS.md)

**局部跨步互补、抽样和观测误差已拆开。** 同容量局部跨步在首轮实测比全场逐帧低 8.77% MSE，但比普通组合高 25.86%。将实测抽样从 453/5400 提到 2700/5400，保持固定物理 MSE 和相同上游，冻结组合差距缩到 2.20%。局部跨步相对静态和错位均无优势。实际配对交换显示改善主要由上移普通组合的比例，及压低低对齐自由修正造成。真实回测图在两种读出上未稳定胜观测运动和空间错配的匹配重训。同一数据上的最强分域参照仍领先。 [完整原始文件风险、逐帧反事实和实际单轨迹核验](utility_scope/local_complementarity/RESULTS.md)

**可观测期创新与可用的未来修正。** 观测内因果预测使用有符号创新，在普通数值圆柱上比同容量观测增量重训低 22.49% 一步 MSE。实测一步误差反而高 6.28%。逐提前量读取观测末状态让强历史输出的末五帧状态重置差能量在实测和数值圆柱增加约 113 倍和 352 倍。此时实测相对最强普通组合仍高 11.05%，强历史中心的数值圆柱也高于自身 9.93%。四个同容量训练臂、固定抽样及实际单轨迹回放均核验。结论限于种子 42 的已登记开发文件，状态对末段可达，但未证实有独立的真实长窗修正价值。 [整窗物理及动态风险、匹配重训和两版审计](utility_scope/observed_innovation/RESULTS.md)

**观测内偏差的方向空间与未来系数可估计性。** 使用偏差恢复监督的相同容量读出，数值圆柱强历史路径相对空间平移偏差重训降 2.07% MSE，动态降 1.97%，整窗仍高于固定强历史 5.93%。实测普通组合退化 5.99%，且对齐组未胜空间平移重训。三个局部物理方向的真值系数在主两域可降低 23.47% 至 27.38% MSE，但用合法输入回归时，对齐系数相对平移对照的真实 20 帧 MSE 变化仅为 −0.31% 至 0.32%。本轮将可达的几何空间与系数的实际可预测程度分开。 [原始逐帧风险、两类对照、回放与复现](utility_scope/observed_error_types/RESULTS.md)

**同目标更新和单窗推断。** 102 个原始文件的 306 个合法 20→20 回放，复现新组合组成项相对沿用旧项在实测和数值圆柱的同目标收益。原协议三种子数值圆柱，相对冻结 H 降低 2.07% MSE，但落后矩阵响应 2.50%，相对同容量训练的错配效用没有独立优势。新起点上对错配效用高 0.48%，实测两套分数均落后冻结组合。真实目标分解将辅助标签的部分正效用定位为抵消旧预测误差；重设锚点后独立净益仍小于 1%。开发文件关系及四去噪约束已核验。 [三种子、锚点改写和真实物理时刻数据](utility_scope/revision_risk/RESULTS.md)

**同文件效用排序的实用差距。** 同样的窗口、顺序及参数下，热对流和实测的同文件 Native 效用排序分别为 55.0% 和 55.6%，低于简单分歧探针的 68.3% 和 65.6%。精确全窗标签的重训仍未修复。真值每起点选择相对同文件一个选择的额外 MSE 余量，热对流 0.96%、实测 0.20%。观测输运相容性改善热对流的排序，但同容量物理预测相对错配不改善；其梯度的动态方向真值余量为普通组合热对流 0.13%。这些证据区分了比较器排序、可用决策余量及有符号修正。 [原始数据、匹配训练、真值配对与部署](utility_scope/within_file_utility/RESULTS.md)、[相容性及动态方向](utility_scope/observed_transport/RESULTS.md)

**同轨迹活动转态与系数可预测性。** 66 组起点在读验证帧前冻结，热对流开发转态的真实波动能量为配对平稳状态的 4.87 倍。在同一原生空间模式内，逐帧真值系数的动态误差上限为 34.93%，固定时间形状只调幅是 11.58%。四个同容量神经读出中，原生时序相对固定普通组合的热对流动态改善仅 0.219%，与等秩历史、空间错配和只调幅均无可分辨优势，整窗比最强强点头高 2.71%。在实测转态比 SimpleRes 重训高 3.97%。同权重翻转任意模态符号改变实际修正，严格符号等变的诊断读出仍无净益。 [起点、真实 20 帧物理风险、匹配训练与模态诊断](utility_scope/activity_transitions/RESULTS.md)

**时间对应、查询状态与强纯历史。** 正交基无关的真实短回测投影在热对流转态未胜错时重训。原协议热对流前四帧只在真值辅助匹配时对错时有 2.45% 动态余量。合法学习匹配在原协议圆柱对同容量错时重训降低 0.97% 总误差，但比纯历史重训高 3.17%。显式回测方向在固定同权重圆柱中有贡献，把该方向交给更强的纯历史预测后仍退化。实测转态的少量正交收益仍远低于 SimpleRes 重训领先幅度。 [两条中心、观测回放、匹配重训与真实部署](utility_scope/projected_hindcast_phase/RESULTS.md)

**有符号状态转移、真实误差更新时距与可用切向。** 热对流转态在具有上一帧真误差的离线读出中仍比沿用该误差高 11.23%，只拟合增量后差距缩小，自由整窗按序状态相对只看当前场仅改善 0.013%。只给首帧真误差时整窗改善约 0.24%，每步提供真误差则约 88.76%。实测转态的合法切向在等秩五帧投影的真值上限优于历史 1.27% 动态 MSE，真实监督神经读出只比同容量确定性输入低 0.04% 整窗 MSE，并比 SimpleRes 重训高 3.81%。切向经过单次四去噪真实出场核验。 [完整证据、误差分解与原始验证](utility_scope/error_transition/RESULTS.md)

**冻结直接神经底座后的方向可达性。** 同窗冻结 SimpleRes 后，实测转态的观测误差切向完整 MSE 上限为 1.70%，已学系数符号按真值潜力加权只命中约 52%，实际模型使 MSE 高约 0.10%。允许网络学完整潜变量方向且保持原生四步后，等幅真实伴随方向可在实测转态改善 24.62%，合法方向却未改善冻结底座。读入同次去噪中间预测再选方向，相对直接同输入低 0.33%，仍比 SimpleRes 高 0.07%，且未胜只读历史状态的切向对照。真实单次发行预算和纯历史零次预算均已核验。 [两冻结点、原始符号、伴随和现场计时](utility_scope/frozen_tangent_residual/RESULTS.md)

**有符号误差的整辅助预报器族留出。** 观测期内不重叠的支持和查询块上，实测转态有符号模型比纯分歧低 4.61% MSE，比同容量观测运动高 2.63%。冻结强历史底座后相对运动低 0.13%且区间跨零，比错时高 0.33%。数值流固耦合的查询信息有约 5.10% 独立收益，但相同输入的运动分支更好。首轮的大部分分歧对照差距来自共同真实误差之外的对齐项。12 条独立确认文件继续封存。 [权重、原始物理分数和逐组复现](utility_scope/forecaster_family_transfer/RESULTS.md)

**冻结主干对空间移位的独立作用。** 414 个既有 20→20 窗口，所有诊断使用同一早点真实残差。实测转态上等幅移位在相隔四帧时相对残差持续低 29.72%，相对强历史位移仅低 0.25%。没有任何开发组同时超过历史与错时等匹配控制的预登记门槛。 [物理提前量、等能量控制和 5:2 曲线](utility_scope/native_carrier/RESULTS.md)

**观测位移下的空间残差状态。** 720 步三种子受控圆柱相对匹配并行低 5.45%、相对固定网格低 5.34%。相对已有强点 3.35% 的区间跨零。实测转态相对冻结 SimpleRes MSE 高 1.53%。独立回放四去噪，历史入口零去噪，同物理时间结果及模型哈希已保留。 [实验原件](utility_scope/material_innovation/RESULTS.md)

**受控圆柱的冻结新文件证据。** 在九条同设施数值文件上，移动递推相对同容量并行低 5.59%，相对既有强神经点低 3.00%，相对强历史低 4.54%，但相对强神经点首帧高 89.69%。速度内容未匹配原拟合或开发档案，九个雷诺数均有本项目同组记录。这些文件属于邻组优化池。固定强点复训在原开发窗缩小首帧差距，独立 Native 增量未胜历史。 [九文件、共同物理时刻及方向诊断](utility_scope/material_innovation/controlled_transfer/RESULTS.md) · [固定强底座检查](utility_scope/material_innovation/strong_recenter/RESULTS.md)

**实测移位递推的可辨识性和训练干预。** 同一候选的逐段目标可见组合在实测转态仅低 1.04%，合法条件组合仍比 SimpleRes 高 1.80%。允许局部符号和秩后，Native/历史等秩上限为 6.27%/6.35%；移动误差差目标、梯度投影都未胜同协议基线。 [条件校准和上限](utility_scope/material_innovation/conditional_reliability/RESULTS.md) · [移动目标](utility_scope/material_innovation/material_objective/RESULTS.md) · [梯度续训](utility_scope/material_innovation/gradient_transfer/RESULTS.md)

**学习局部二秩方向和系数辨识。** 实测转态同实际能量下，原生、历史和错配的离线可达改善为 7.52%、7.45%、7.71%，使用合法估计的原生分支比冻结 SimpleRes 高 2.24%。受控圆柱相对同容量全场低 1.57%，相对冻结强点高 11.84%。固定已发方向时，允许真值只调整幅度或再翻符号的实测收益为 2.13% 和 3.45%，允许在整个基中选角度才达 6.96%；真实训练文件拟合的缩放仍未胜 SimpleRes。 [匹配试验、方向诊断与真实发报](utility_scope/material_innovation/learned_directions/RESULTS.md)

**同一个局部基的冻结强点试验。** 受控圆柱强点上的实际完整 MSE 高 0.46%，历史增量更好，原生等能量上限与历史差 −0.02%。实测转态相对所用底座低 4.82%，相对历史增量低 3.99%，相对错配低 3.89%，仍比固定 SimpleRes 高 12.76%。主干输入对该弱实测底座有作用，尚未超过实测中实际更强的 SimpleRes。 [原始逐帧、物理强点和真值方向上限](utility_scope/material_innovation/learned_directions/RECENTER_RESULTS.md)

**跨原始文件的局部误差可复用性。** 同尺度匹配下，实测转态的 Native 查询平均方向余弦比纯观测高 0.0114，完整 MSE 相对冻结 SimpleRes 低 0.042%，区间跨零。在同修正能量下不胜纯观测或无符号查询。局部帧间相关相对训练无条件估计在 lag1/lag4 高 7.52%/8.13% MSE。受控圆柱固定强点后，快慢倍率的近邻诊断仍低 15.70%/4.86%，快倍率相对匹配历史和错配低 1.40%/2.80%。容许推进纯神经真实监督试验。 [完整对照、逐帧、逐文件和出处](utility_scope/residual_analogues/RESULTS.md)

**真实速度监督的局部神经递推。** 受控圆柱六原始文件，固定三种子平衡训练在快慢倍率相对冻结强直接点低 18.59%/7.04%，相对旧三种子移动模型低 12.35%/7.58%。慢采样相对同容量并行低 3.11%，快采样区间跨零，原生相对历史或空间错配的独立 MSE 优势未建立。训练逐帧尺度的匹配干预部分缓解首帧退化，三种子首帧较冻结强点仍高 30.39%/12.60%。单种子实测外推相对 SimpleRes 高 31.82%。真实发报遵守预定四次去噪。 [实施、外推、优化、同物理时刻及三种子核验](utility_scope/residual_analogues/neural/RESULTS.md)

**相邻池九文件冻结复放。** 三种子模型相对冻结强点改善 16.72%/10.06%，慢倍率 180 个物理目标配对中的匹配并行比较改善 5.99%，对齐 Native 仍未胜匹配历史或空间错配。首帧高 35.42%/7.51%；正式、同权重重置的首帧逐值相同，首帧增量能量只有 19.93%/73.69% 被正确对齐抵消。主要 excess 来自块内部。 [九文件原件和首帧分解](utility_scope/residual_analogues/neural/frozen_transfer/RESULTS.md)

**仅实测训练的支持读取。** 固定 SimpleRes 上，原生查询读取对齐的观测内有符号回测，在普通实测起点的同能量比较比观测运动低 1.45%，实测转态的相同方差比较未复现。实测转态整窗比冻结 SimpleRes 高 3.85%。拟合 MSE 低 4.10%，两倍残差点积占修正能量从拟合 158.48% 降至留出转态 13.41%。拟合全局幅度在转态仍高 2.32%，每块最佳非负幅度的离线余量为 2.18%。六次现场发行保持原生四去噪。 [方向、状态、训练与独立发行](utility_scope/residual_analogues/neural/measured_support/RESULTS.md)

**实测梯度和正交余量的等容量复核。** 离散梯度/正交余量约占实测转态剩余能量 47.53%/52.47%，二者在相同完整速度 MSE 和同一支持状态网络下分别重训，留出相对 SimpleRes 的 MSE 高 3.57%/2.65%。方向在已见训练文件有效，未在原始文件留出时兑现，缩窄输出物理子空间仍不能去除退化。 [全部物理临界指标、同容量历史和在线核对](utility_scope/residual_analogues/neural/measured_components/RESULTS.md)

**底座 × 查询完全交叉与零主干模型。** 三种子只读历史递推在九文件复放相对冻结历史点低 17.58%/11.50%；相对 Native 相关递推快倍率高 2.45%（区间跨零），慢倍率低 1.86%。同真实物理时距的慢倍率，零调用递推在六文件开发/九文件复放比零调用并行低 5.20%/3.44%。Native 条件的局部方向未稳定优于错配。两个不同底座的各半组合在九文件相对两个纯历史成员各半组合低 5.12%/3.98%，使用匹配历史代替新增原生查询后差异只剩 0.70%/0.12%。各半已接近全窗有界混合上限。 [物理配对、同能量、组合和零/四次调用](utility_scope/residual_analogues/neural/anchor_factor/RESULTS.md)

**各半基准之外和匹配整文件交叉拟合。** 每帧每块都排除固定两点之差的修正，相对各半在九文件快倍率低 4.85%，区间跨零且首帧高 39.64%。相同能量下未胜错配或并行。等 21 文件端点交叉拟合在原六文件和九文件分别使快/慢倍率高 10.11%/5.53%、8.34%/6.15%，已重新核验评价底座逐值相同。当前证据未建立超出简单混合的原生独立状态机制。 [正交约束、全部逐帧和真实入口](utility_scope/residual_analogues/neural/blend_residual/RESULTS.md)

**实测同目标与同训练文件换起点。** 公共物理时刻的真实残差余弦为 0.871 和 0.782，各次合法发行独立生成的修正余弦为 0.233 和 0.013。同能量且去底座修订共线量的增量仍使 SimpleRes 的 MSE 高 6.89% 和 5.40%。按完整真值与输入内容核验，既有有符号头在精确训练窗低 3.13%，同一批训练文件的新起点高 3.89%。等文件序列、预算和容量的真实错开起点重训，在 360 步转态比重复起点低 3.27%，720 步差缩至 0.24%，相对固定 SimpleRes 高 7.40%，首帧和去窗均动态误差同时退化。 [完整统计、相等物理目标、逐窗哈希和单轨迹入口](utility_scope/residual_analogues/neural/shared_target/RESULTS.md)

**实测时间奇偶与三种子读出。** 固定 SimpleRes，逐块逐帧合法插值的真值系数上限是 6.97%，排除局部空间位移后纯奇项仍有 3.49%。较早真值系数用于同物理目标的另一发行，起点差 4 帧减少 2.14%，差 8 帧未改善。神经整窗转态只低 0.41%，区间跨零，不胜错时或历史替代；首帧低 11.12%，等容量偶项对照保留该收益。公布已发符号与幅度的独立诊断、三个种子、强发布对照和一次四去噪在线记录。 [实测时间方向和全部包](utility_scope/residual_analogues/neural/phase_identification/RESULTS.md)

**观测内两个前缀预测同一真实目标。** 两起点的短时钟符号余弦超过 0.61，晚发行使用自己同目标系数可低 7.20%–8.15%，直接迁移早期系数却使风险升高。等维读出用两类有符号时钟预测真实 20 帧余量，开发误差比冻结 SimpleRes 高 0.14%，并落后空间错位。首帧下降 3.68%，前五帧和两个增量指标退化。 [同目标诊断及真实整窗](utility_scope/residual_analogues/neural/observed_clock_bridge/RESULTS.md)

**观测流向和形变坐标。** 1,288 个共同物理目标上，早晚残差的平均全场余弦在形变坐标中相对固定分量降低，平均流坐标几乎不变。等容量形变读出在实测转态比等范数观测运动对照低 2.21%，相对固定 SimpleRes 高 2.73%。控制实际输出能量后仍未超过 SimpleRes 或匹配历史查询，错开起点整窗高 1.10%。真值只全窗调幅的余量为 0.42%，局部符号和尺度有更多空间。 [原始训练、同能量比较和在线核验](utility_scope/residual_analogues/neural/flow_frame/RESULTS.md)

**变长神经辅助及原文件交叉拟合。** 仅用真实速度监督的辅助从 8/12/16 帧发出的随后四帧，相对 FFORMA 低 16.53%/8.24%/4.05%。用出文件辅助误差训练的读出仍比固定 SimpleRes 高 3.90%–6.19%；转态比同容量观测运动高 5.05%。训练文件排除相对包含的区间全跨零，短程精度改善未带来可靠的未来校准差异。 [四折及真实 20 帧结果](utility_scope/residual_analogues/neural/support_crossfit/RESULTS.md)

**冻结 SimpleRes 的分频、同目标和匹配直接读出。** 小规模错开起点比冻结 SimpleRes 低 2.37%，同维历史和直接读出同样有效。961 个窗口训练在常规开发上对齐读出低 4.39%，无需短回测的直接头低 4.56%。新收益主要沿普通组合场差。固定各半组合在错开起点比 SimpleRes 和普通组合低 3.47%/1.97%，正交训练的增量使各半点高 1.03%。 [全频带、强点和真实推理](utility_scope/residual_analogues/neural/band_transfer/RESULTS.md)

**原实测格点的同位置重建差。** 2,760 个目标帧与原始均匀抽取逐值相同。抵消二阶曲率的同位置差，与固定各半点最细频带真实剩余的平均余弦为 0.363，差的能量相当于该频带剩余的 41.18%。逐频带给真值非负系数时内部区域全窗最多低 3.85%。这组原始样本支持估计细尺度方向潜力，传感噪声与未解析流场无法单独确定。 [原始文件和物理尺度对照](utility_scope/residual_analogues/neural/sampling_diagnostics/RESULTS.md)

**合法粗格最细频带与方向归因。** 同次已发 Native 查询可使真实重建差的 MSE 降低 21.83%，但按预测方向加到固定各半后，官方整窗 MSE 上升 1.35%。约 99% 的重建差与真实剩余的内积来自本读出没有对齐到的分量。五种端到端最细神经读出未胜固定各半。转态递推高 0.67%，常规落后等参并行。离线开放同一过去 20 帧原始细格后，整窗只低 0.019%，首帧收益和粗格代理相当。 [可见性、隔离诊断、递推与真实单轨迹](utility_scope/residual_analogues/neural/fine_detail/RESULTS.md)

**实测去噪阶段与空间状态。** 固定各半点上的有序阶段小读出使整窗 MSE 高 0.19%，真值局部投影上限为 7.90%，末态物理差和错位阶段具有相近上限。完整缓存上的自由神经状态比 SimpleRes 低 4.83%，比各半点仅低 0.11% 且区间跨零，首帧与一帧增量退化。同能量和真值调幅的对照均未发现有序阶段独立优势。当前四次原生去噪的相邻噪声坐标差等于相邻 clean 输出差的已知缩放，9 个实测转移最大核验误差 1.45 × 10⁻⁶。数据来自已使用的开发面板，隐藏特征仍需单独证实。 [实现、训练与全部对照](utility_scope/residual_analogues/neural/stage_innovation/RESULTS.md)

**首次去噪的隐藏空间对比。** 新实测缓存覆盖 899 个拟合窗和 60 个开发窗，六个读出等参等预算。有序首步隐藏比 SimpleRes 低 4.30%，比固定各半点高 0.45%，与首步速度、空间错位和末步隐藏基本一样。首帧高 4.54%，增量与真实剩余的平均内积为负；统一逐帧逐块输出范数后首帧仍高 1.88%。真值按块选系数时，正确空间隐藏方向和错位方向的余量为 3.02% 与 3.99%。该结果约束 24/24 末层读出对比。 [全部逐帧原件和真实在线复核](utility_scope/residual_analogues/neural/early_hidden/RESULTS.md)

**受控数值圆柱的观测物理时钟。** 已用九条同设施轨迹的网格坐标逐值一致，36 个过去窗口可用真实网格与时间戳构造涡量输运。144 个同物理时刻的空间项完全相同，窄时间差分加入输运使平方差低 35.55%，宽差分相对自身时间导数却高 21.34%，两者的实际输运平衡平方差仅差 5.64%。此前段拟合的有效扩散几乎不改变后段。结果范围为观测窗的离散关系。 [位置、真时间与原始数据](utility_scope/material_innovation/vorticity_balance/RESULTS.md)

**受控圆柱的未来输运缺陷与空间基线。** 28 条拟合原文件、六条留出和九条已用复放均配对。对固定强各半点，合法 Native 输运读出的完整 20 帧 MSE 降幅为 0.002%–0.016%，统一到 0.04 且逐值相同物理目标的差分后最多 0.045%。离线用真实未来输运差和真实误差线性化驱动同一伴随时，局部上限为 1.80%–1.97% 和 2.75%–3.07%。各半点的空间读出在原留出和复放的整窗均低 3.38%–3.73%，纯历史预测也低 3.73%–4.54%；快倍率首帧仍退化。严格正交空间读出的净收益约 81%–99% 来自第一层 Haar 低空间频带。空间改正成为强竞争基线，当前输运结果不支持独立动态增益。 [完整绝对 MSE、同物理时刻、逐频带和在线调用](utility_scope/material_innovation/vorticity_balance/forecast/RESULTS.md)

**受控圆柱冻结空间校正后仍有神经状态收益。** 三种子中，运动加局部回测范数的递推比冻结各半空间点低 8.64%–18.76%，比同输入并行低 1.97%–7.50%。保持各半点和运动条件，只替换 Native 查询为历史查询，Native 的完整 MSE 低 3.02%–7.34%。相对零 Native 运动分支低 4.86%–11.08%。切断训练梯度的对照在两快倍率及一慢倍率退化，支持实际跨步训练贡献。正确配对的有符号回测没有稳定超过错位；回测范数相对只读运动的明确优势为快倍率复放的 2.92%。首帧仍高 4.20%–7.31%，与剩余对齐为正但更新能量太大。现有证据范围为已用数值受控圆柱开发队列。 [完整三种子和在线回执](utility_scope/material_innovation/vorticity_balance/residual_state/RESULTS.md)

**受控圆柱首帧校准的强提前量参照。** 冻结运动状态后，通过拟合完整 20 帧速度的倍率与提前量系数，首帧相对空间点低 5.85%–12.06%，整窗低 8.88%–18.97%。相对冻结运动整窗只额外低 0.16%–0.29%，快组区间跨零。按雷诺数组留出生成的局部回测头整窗高 0.51%–1.67%，同能量再分配及旋转也没有超过统一提前量系数。训练内头的快组小幅收益可由匹配观察运动重现，且首帧和 lag1 落后。三个运动种子和已拟合提前量参照现已冻结，独立确认仍待评价。 [三种子和同能量证据](utility_scope/material_innovation/vorticity_balance/correction_confidence/RESULTS.md)

**同设施不同激励的冻结对照。** 在既有七个雷诺数组的 13 条追加数值文件上，冻结校准运动状态整窗物理 MSE 相对空间底座低 12.26%，相对同容量非递推低 3.45%，相对同底座匹配历史查询低 4.36%。0.02 与 0.04 相对非递推分别低 7.70% 与 0.56%，后者区间跨零，匹配共同物理时点后仍有明显时距差异。对历史投影档案的精确内容比较返回零匹配。现有设施、邻组训练和未核实预训练身份限制适用范围。 [真实 20 帧、配对及内容核验](utility_scope/material_innovation/vorticity_balance/calibrated_transfer/RESULTS.md)

**受控圆柱显式观测的嵌套检验。** 三种子的同跨度观测疏密对照在绝对 0.07% 内；五帧共同真实输入逐元素匹配时，两倍率共同目标上的递推相对并行差值区间跨零。固定条件重训中，回放全观测与只显式给最后帧的整窗差不到 0.4%，源留出两时距方向不同。固定底座中的历史与 Native 信息仍然可用。Native 查询在部分配置中强于历史查询，所有新读出均落后已有校准运动。物理时距子步的首帧代价给出第二项反例。 [嵌套观测实证](utility_scope/material_innovation/vorticity_balance/sampling_context/RESULTS.md) · [物理步长对照](utility_scope/material_innovation/vorticity_balance/physical_clock_cell/RESULTS.md)

**冻结校准运动上的第二阶段残差。** 同批次、同尺度的配对重训中，全拟合冻结底座相对组外底座训练改善 3.38%–8.73%。冻结历史消息头在 13 条同设施追加激励文件上比强校准点低 6.12%，首帧低 4.47%，去窗均动态低 5.74%。其整窗与当前帧和对齐 Native 头相差不超过 0.11%，组区间跨零。新修正的净收益主要来自与旧运动增量正交的分量。保留旧候选使用史及文件区间。 [残差读出实证](utility_scope/material_innovation/vorticity_balance/aligned_innovations/RESULTS.md) · [外部数据资格](utility_scope/material_innovation/vorticity_balance/external_cylinder/RESULTS.md)

**冻结底座变化的四格与严格 Native 消融。** 训练阶段全拟合目标的完整 MSE 主效应在已用开发面板为 4.74–10.02 个百分点，在 13 条追加文件为 3.91–7.25 个百分点，后者与条件匹配的交互为 7.03–8.77 个百分点。完整方案相对完全零 Native 的同容量重训低 5.04%。固定同一底座的显式 Native 输入独立改善 1.01%，0.02 时距为 1.81%，0.04 为 0.52% 且区间跨零。 [配对结果与完整曲线](utility_scope/material_innovation/vorticity_balance/reference_exposure_factorial/RESULTS.md) · [外部观测时钟](utility_scope/material_innovation/vorticity_balance/external_cylinder/RESULTS.md)

**强 Native 和严格历史混合后的短回测。** 源和回放上有符号回测相对冻结 Native 强点低 2.19%–6.08%，相对冻结混合只低 0.18%–1.30%，配对区间均跨零。与原始观测、绝对值及保范数错配的差距未支持回测符号的独立增益。固定混合后学习正交残差，在 13 条同设施追加文件上的原始观测配置比冻结混合低 1.46%，比 Native-aware 和严格历史分别低 5.47% 与 10.24%。正交符号、原始观测和普通直接头近乎同分。 [实验、原始数据与完整曲线](utility_scope/material_innovation/vorticity_balance/relative_hindcast/RESULTS.md)

**观测内优化有局部效用，迁移取决于实际加回点。** 已见文件中用两段优化、留最后一段观测评分，一步梯度改善 9.80%–13.81%。同一合法方向直接施加四帧代理时有正效用，直接加到冻结强点时为负。三种子下匹配无适应仍改善 1.84%–2.03%；梯度相对无更新只有 +0.14% 和 −0.03%，与错配相近。该结论局限冻结受控圆柱及当前短程预测器。[证据与复现](utility_scope/material_innovation/vorticity_balance/prefix_adaptation/RESULTS.md)

**部署目标没有建立局部梯度的独立优势。** 正确梯度重训相对原始观测在两处分别 −0.25% 和 +0.10%，与保范数错配接近。合并训练的同参数和总更新宽读出在三处开发比较上胜过串联，首帧都退化。相对严格 X-only 宽读出有优势，固定共用底座仅替换显式 Native 查询的差很小。已开封激励回放扩展了工况覆盖，独立评估及首帧改善仍待核实。 [逐帧与配对结果](utility_scope/material_innovation/vorticity_balance/target_aligned_support/RESULTS.md)

**受控圆柱首帧过冲和正交时间解码。** 宽点比串联首帧高约 2.7%–2.9%，修正与剩余方向正对齐但能量超出两倍内积 10.4%–11.3%。冻结宽点后，同历史查询的增量组相对匹配自由场，三处首帧低 1.94%–2.68%，整窗略高。已用追加激励在相同逐帧能量下仍见首帧改善。两类查询共享原 Native-aware 底座，主干路径未改变。 [运行、控制和逐帧证据](utility_scope/material_innovation/vorticity_balance/lead_transition/RESULTS.md)

**受控圆柱的首帧训练信用。** 同容量、同查询、同预算的自由场仅改变训练目标后，首帧 MSE 在三处已用面板低 19.06%–21.47%，整窗差在 −0.03% 至 +0.31%。匹配同一逐帧增量能量后，追加激励首帧仍低 18.39%。局部联合精度未稳定超过时距或错位对照，源拟合两个冻结头的凸组合仍是更强整窗比较。[训练、发出和同能量证据](utility_scope/material_innovation/vorticity_balance/joint_lead_readout/RESULTS.md)

**受控圆柱完整频带与帧间余量。** 直接 lag 监督仅小幅改变完整 20 帧。完整频带比同容量低带在三个已开面板低 1.31%、1.30%、0.91%，严格历史完整频带重训在同样位置落后。Native 高频输入的空间错位没有稳定损害，增加细节的经验高带组合接近神经全频带。已经冻结候选与经验控制；新采集和新工况仍待核验。[同源训练、分带数据与真实在线入口](utility_scope/material_innovation/vorticity_balance/residual_motion_objective/RESULTS.md)

**冻结全频带在同设施复放中胜强混合。** 三种子在 16 条数值受控圆柱上整窗物理 MSE 相对强混合低 3.60%，严格历史低 10.25%，去窗均动态相对混合低 2.92%。在 Re 1781 的三条轨迹合计比强混合高 0.74%。同容量低带落后 1.49%，更强源拟合高带控制只落后 0.85%。显式 Native 高频替换或错移的差小于 0.3%。上游锚点对两条路径净差的投影为 +3.55 × 10⁻⁴，后续修正为 −1.61 × 10⁻⁴。数据有相邻项目训练史，主干预训练身份不明。 [逐帧、分组、统计与发报](utility_scope/material_innovation/vorticity_balance/prospective_full_band/RESULTS.md)

**保留时间二阶结构后，上游仍依赖 Native 动态方向。** 与反射重训相比，正序递推在源留出、登记回放、追加激励的完整 MSE 低 3.23%、4.32%、2.95%；同容量正序并行相对反射并行低 1.99%、2.56%、1.30%。追加激励上 0.02 秒正序递推相对并行低 7.31%，方向与递推的交互为 3.44 点，组区间 [0.85, 4.49] 点。0.04 秒两项区间均跨零。完整时间 Gram 逐窗匹配，所有面板均为已用的受控圆柱数值档案。 [配对和四格](utility_scope/material_innovation/vorticity_balance/native_query_timing/RESULTS.md)

**数值训练增益在名义同条件实测中的转移边界。** 16 条旧用实测原轨迹与上一数值面板同工况。全频带比实测 SimpleRes 低 11.61%，却高于两头混合 1.10% 和普通岭组合 19.83%。相对两头混合首帧高 24.84%，去窗均误差高 3.26%，动态方向的真值逐窗调幅余量仅 0.019%。保完整时间 Gram 的方向收益仍在并行出现，正确查询下递推高 1.67%。二者时钟相同，投影空间间距有约 7%–8% 的差异。 [同设置两模态、方向分解与逐帧结果](utility_scope/material_innovation/vorticity_balance/independent_cylinder/RESULTS.md)

**实测监督恢复方向，主干的独立收益较小。** 在已用的 16 条实测轨迹上，冻结普通岭后的实测监督读出 MSE 低 14.13%，数值监督的同容量对照高 4.94%。同一个纯历史中心中，对齐 Native 相对真零主干低 1.11%，相对保完整时间 Gram 的反射低 1.78%。共同十个物理提前量的两个配对区间均跨零。实测训练读出在数值面板显著退化，当前收益限于实测开发面板。 [三种子实测、数值和方向控制](utility_scope/material_innovation/vorticity_balance/ridge_residual_modality/RESULTS.md)

**外部压力测试中简单基线优势与机制差异分离。** 普瓦捷五份实测原件、35 个单轨迹窗口中，实测残差读出比重训 SimpleRes 低 41.43%，比普通岭高 0.40%，后者区间跨零。同一纯历史中心有无 Native 相差 0.37%，区间跨零。原正序递推比正序并行高 2.02%，五个文件一致。外部实际采样 0.10 秒，等黏度换算 0.036 秒，沿用 0.04 档。 [外部评分及逐原件分解](utility_scope/material_innovation/vorticity_balance/ridge_residual_modality/RESULTS.md) · [外部递推四格](utility_scope/material_innovation/vorticity_balance/independent_cylinder/scores/paired.csv)

**有限视域和粗时钟扰动保留了开发集上的 Native 增益。** 同一 16 条 RealPDE 实测轨迹和共同末帧，0.035/0.040 秒、完整/中心裁剪的四组相对原真零主干低 1.75%–2.68%，四组旧递推优势区间跨零。改变评分频带后结论一致。相对更强的已校正历史作附加分支时，局部归一和原幅的两个 Native 头均输同容量真零主干，分别高 3.61% 和 2.04%。后者为单种子，支持预算和加回点应继续作为 Native 归因的关键控制。 [时钟与视场](utility_scope/material_innovation/vorticity_balance/clock_view_transfer/RESULTS.md) · [局部尺度的负结果](utility_scope/material_innovation/vorticity_balance/conditional_native_scale/RESULTS.md)

**强历史之后仍有 Native 方向余量，合法回测尚不足以选择该方向。** 开发实测上，以真值选四帧空间块系数时，Native 的额外方向相对同秩历史方向低 1.87%；有符号自由头 320 步相对真零主干低 0.09%，区间跨零；受限系数头低于相同数据拟合单一系数的表现。源拟合系数相对历史低 0.71%，普瓦捷仅低 0.05%。同一个原始窗口改用训练时看过该文件的历史锚点，剩余误差比外层留出锚点低 24.54%，下一步用嵌套跨拟合区分剩余误差训练分布和历史条件本身的差异。 [离线、真实头及转移对照](utility_scope/material_innovation/vorticity_balance/native_remaining_signal/RESULTS.md)

**按原始文件跨拟合未恢复 Native 的独立动态增益。** 强历史锚点在内层离组或离文件得到的剩余误差均大于等训练量的已见对照。两个外层 Native 修正对冻结强历史分别高 5.30% 和 5.03%。交叉替换定位了训练剩余误差与锚点之间的关系。混合两种已见历史后，三种子相对零主干整窗只低 0.38%，动态高 0.04%，区间跨零。 [嵌套对照及冻结加回点](utility_scope/material_innovation/vorticity_balance/history_residual_crossfit/RESULTS.md)

### 观测条件导数的时序方向

沿同一条 Native 轨迹，对原位置有符号回测误差求条件导数。真值辅助动态诊断对时序错置、观测运动和最终点预测差分分别有 +1.64%、+1.30%、+1.31% 的误差降幅。同容量自由读出和受限读出均未稳健超过冻结强历史。受限读出的符号命中率约 55%，真值替换符号的 0.95% 降幅仅作诊断。 [证据与复现](utility_scope/material_innovation/vorticity_balance/condition_error_tangent/RESULTS.md)

### 局部符号同目标与逐帧时钟

同一个当前窗口中，两次合法前缀回测的同目标交互在 300 步后相对匹配边际特征的整窗降幅仅 0.00025%。逐帧局部动作在同纠正空间下扩大 1.56% 的真值辅助余量，但相对四帧同容量重训的真实误差高 0.027%。纯历史方向逐帧余量更大。 [结果及可复核记录](utility_scope/material_innovation/vorticity_balance/matched_error_sign/RESULTS.md)

### 匹配纯历史响应后的主干贡献

相同扰动的条件导数有额外可达余量，实际读出不及最终点场。三个种子的只修窗均版比同容量、同为窗均重训的真零主干低 0.883% [0.664%, 1.124%]，比同方向源拟合标量低 0.329%。去窗均动作未改善冻结强历史。 [完整证据和复现](utility_scope/material_innovation/vorticity_balance/matched_history_response/RESULTS.md)

### 窗均转移与双向动态状态

被冻结的实测窗均头在实测原文件低 0.97%，数值转移仅低 0.10%，区间跨零。数值弱底座上的双向整窗降幅 43.53% 仍落后旧强点。改用强数值动态底座并重训后，数值整窗恶化 7.15%、动态恶化 17.12%，实测仍恶化 4.54%。 [实验包和复现](utility_scope/material_innovation/vorticity_balance/residual_smoothing/RESULTS.md)

### 完全共同物理支持及密度

两域共 64 对快慢窗口的已观测误差特征与共同标签逐值相同。数值共同目标中相对名义帧数低 0.483%，相对匹配错置高 0.022%；相对强点的整窗高 8.03%。固定物理时距增加输入密度使观测辅助 MSE 最多低 6.95%，数值共同未来只低 0.050%，区间跨零。 [结果、数据和复现](utility_scope/material_innovation/vorticity_balance/physical_support/RESULTS.md)

### 保能量相位与真实留出

数值域闭式相位余量 12.80%，闭式幅值 8.21%，Native 指定相位方向不及空间频率错置。匹配学习后，Native 相位比强点在实测高 0.19%、数值高 4.15%，自由角度数值高 10.59%。保持实际旋角幅值并离线替换符号可恢复数值 3.64%，表明该分量有明确留出符号误判。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/spectral_phase_residual/RESULTS.md)

### 速度残差的有限网格结构

保留实际空间位置的 Native 方向有离线收益，但在精确梯度与正交补空间中，合计仍未超过匹配历史方向。梯度约束相对自由神经增量有改善，两个域的冻结强点仍低于学习增量。结论限于投影读出和已用原件。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/hodge_residual/RESULTS.md)

### 深层隐藏态的额外预测价值

在强点后，完整 U-Net 中间层与跳连加读出均没有稳定的动态收益。隔离阶段差有小幅真实对齐，但增量能量大于两倍对齐项。粗网格真值上限为实测 43.14%、数值 58.08%，否定粗空间容量本身就是全部瓶颈的解释。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/bottleneck_residual_probe/RESULTS.md)

### 原生跨帧概率方向的边界

两次低成本抽样的秩二真值投影稳定超出逐帧边缘，但落后于同秩纯历史和其他原件同倍率共享结构。允许真实前缀的后段映射在源折调幅后无可分增益。离线结构差异未提升合法点预测。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/native_covariance_geometry/RESULTS.md)

### 原快窗优势与更强分母

13 原件正结果重算一致，匹配数值快窗相对旧并行仍有 8.67% 整窗收益。实测未复现，两个域各自更强的冻结点仍明显领先。数值慢窗同刻受赠快状态在同能量下获益，实测用本地重置更有效，单独调整预更新四状态间距没有一致作用。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/cross_cadence_state/RESULTS.md)

### 从头学习旋转状态及实测折边界

实测训练参考按当前外折重新发行，固定留出速度完全一致。四状态点估计由退化 5.31% 变为改善 0.89%，相对并行仍无收益；同权重重置也等价。数值相对固定全频带退化 8.15%。仅原有乱折版本可用于配对说明基线操作的影响。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/rotating_residual_state/RESULTS.md)

### 源训练覆盖与同容量递推

44 条增到 169 条没有使相同预算四状态更准。宽源四状态比并行低 0.65%，比旋转输入高 0.44%，比归档强逻辑组合高 58.11%。相对 SimpleRes 的跨几何 MSE 降低 44.57%，实测仍升高 15.00%。保留实测有符号对齐的下降和首帧代价。 [结果和可复现记录](utility_scope/material_innovation/vorticity_balance/source_coverage_state/RESULTS.md)

### 强起点后的多种子与边界

逻辑组合后的并行增量降低三种子整窗 MSE 3.22%，四状态均不及其匹配并行。优势集中在数值圆柱，实测与翼型退化。对更强 prior_final，隔离读出比普通头首帧低 21.02%，仍比冻结预测整窗高 1.15%。 [证据和复现](utility_scope/material_innovation/vorticity_balance/source_coverage_state/STRONG_RESULTS.md)

### 训练域梯度干预后的冻结强点

实测占一半更新窗，圆柱仍主导梯度。在 prior_final 后，固定源尺度训练权重使同结构分支完整窗低 2.65%，比冻结强点低 1.84%，比 fixed_H 低 5.07%。翼型相对强点退化 0.25%，整窗结果仅种子 42。 [证据和复现](utility_scope/material_innovation/vorticity_balance/source_coverage_state/STRONG_RESULTS.md)

### 训练配平的复现范围及源外反例

源留出三种子相对冻结 prior_final 降低 2.07%，相对严格纯历史低 2.81%，同冻结点显式 Native 查询只低 0.38%。源外 MeshGraphNets 和 NTNU 分别比冻结点高 5.33% 和 6.85%。两者的退化分别由净负对齐和过高增量能量解释。 [证据和复现](utility_scope/material_innovation/vorticity_balance/source_coverage_state/REPLICATION_RESULTS.md)

### 相同时距的几何监督外推

普通圆柱冷折相对冻结强点整窗高 16.27%，共同物理十点高 15.02%。保持共同九时点，真实前一余差的动态上限为 31% 至 37%，上一合法动作不超过 1.2%。匹配解码无法形成独立隐状态优势。四条源原件相对零条改善 15.05%，相对冻结点的区间跨零。 [证据和复现](utility_scope/material_innovation/vorticity_balance/source_coverage_state/COLD_GEOMETRY_RESULTS.md)

### 冷几何的真实观测回测与相对效用

有符号回测递推在普通圆柱冷折比强点高 35.44%，共同时刻高 28.34%，且不及错配、原观测与并行版本。同刻配对可信度差的回归比错配无明确增益，真值选择两条固定轨迹的整窗上限只有 +0.095%。 [证据和复现](utility_scope/material_innovation/vorticity_balance/observed_error_transition/RESULTS.md)

### 固定运动点的自由动态余差及实测反例

13 条不同激励的数值轨迹上，三种子自由头比冻结运动修正的 MSE 低 8.48%，比同容量调幅低 8.16%，去窗均动态 MSE 低 11.07%。同一个锚点增设 Native 查询只得到 0.45%，区间跨零。冻结转到 16 条实测，MSE 比冻结运动点高 10.23%，比普通岭组合高 29.09%。同物理十时刻也退化。 [证据和复现](utility_scope/material_innovation/vorticity_balance/deformation_residual/RESULTS.md)

### 实测转移失败的方向分解与更强同窗参照

原数值自由头在实测全段的对齐为 −4.29%，最优非负整窗调幅仅留 0.016% 的收益。新头加入按采集组隔离的实测监督后，三种子 Native 比同容量纯历史高 0.67%，比更强已发布冻结窗均点高 8.30%。本轮纯历史也比已发布零 Native 点高 6.54%。两个已发固定点在各介质内的离线整窗择优余量不足 0.5%。 [证据和复现](utility_scope/material_innovation/vorticity_balance/boundary_transfer/RESULTS.md)

### 实测观测曲率与额外原生方向

同一实测强窗均点之后，原生动态差在两个采样间距的平均对齐均高于错置位置。控制已观测运动量，观测相对高带曲率与原生对齐的偏秩相关为 0.59 和 0.56。数值关系不一致。当前证据来自已用开发资料的离线相关。 [证据和复现](utility_scope/material_innovation/vorticity_balance/observed_roughness/RESULTS.md)

### 在最强同窗锚点上隔离局部高频、幅值和训练覆盖

实测局部高频头整窗比冻结强点高 11.10%，相对匹配错位区间跨零。训练、校准和评估分组后，实测尺度校准降低冻结强点 1.55%，错位对照下降 1.68%，两者不支持局部对应。联合两介质训练使数值归一化对齐从 −2.30% 变为 +11.48%，两个介质的完整风险仍超过冻结点。 [证据和复现](utility_scope/material_innovation/vorticity_balance/roughness_readout/RESULTS.md)

### 扩展同设施实测组的主干效应

8 条旧开发原件和四个新纳入组中，已发全频带比对应严格历史低 6.14%，比更强已发历史高 11.56%，比岭高 11.32%。相对岭，预先选择的低激励端改善 0.61%，高激励端退化 25.43%。三组同 Reynolds 的低激励差值更好。 [证据和复现](utility_scope/material_innovation/vorticity_balance/expanded_piv/RESULTS.md)

### 显式有符号回测、强均值和训练锚点

扩展实测上有符号局部探针比岭低 0.08%，匹配历史方向更强。原发布窗均强点比岭低 10.34%，严格零 Native 版低 10.04%。自由状态还不能稳定超过强点。保持该外折推理点时，只匹配训练加回点即把旧实测的并行落后从 14.36% 收到 2.49%，两者都匹配为 2.03%。扩展两者都匹配为 +0.19%。 [证据和复现](utility_scope/material_innovation/vorticity_balance/piv_signed_utility/RESULTS.md)

### 逐原件交叉发行下的共同物理加回点

完全相同的交叉发行、原始观测和真实速度监督下，共同加回点在 480 步使旧与扩展实测整窗 MSE 分别降低 1.21% 和 1.16%，采集组配对区间均跨零。相对冻结窗均强点仍退化 0.63% 和 6.07%。无回测重训在两个面板名义更优，严格零 Native 在扩展侧相近。扩展侧包含首帧及去窗均动态误差的退化。一次种子与两个已使用开发面板限定此次结论。 [证据和复现](utility_scope/material_innovation/vorticity_balance/anchor_coordinate/RESULTS.md)

同权重将辅助锚换为严格历史，固定坐标使预测位移从锚位移的 65.69% / 64.37% 降至 18.84% / 17.52%，两域仍使原预测的物理 MSE 增加。共同坐标实际冻结读出在 A=C 下也落后于冻结窗均强点。有符号新增信息的归因仍缺正向匹配重训结果。 [同权重响应及分解](utility_scope/material_innovation/vorticity_balance/anchor_coordinate/RESULTS.md#同权重替换辅助锚)

### 加训原件中间窗口改善真预测，新增状态归因有限

原件及更新量不变，补入训练原件上 128 个互不重叠的窗口后，三种子并行读出比冻结强点低 5.13% 和 6.28%。同覆盖无回测的收益近似，四状态相对匹配非递推在两个面板分别退化 0.51% 和改善 0.18%，区间跨零。固定同一 C 的 Native 查询重训在两面板的平均增益为 0.19% 和 −0.01%，两区间也跨零。旧实测的直接 Native 独立贡献主要来自冻结窗均点。这批资料均有开发使用史，识别到的是训练窗口及监督分布对实际泛化的影响。 [评估、强对照和实际推理](utility_scope/material_innovation/vorticity_balance/source_window_density/RESULTS.md)

### 六窗益处可大部分由隔离时间段的幅值校准重现

六窗与两窗混合具有近似相同的来源占比和平均冻结目标误差，未校准两窗仍落后。用实际两窗权重在各训练原件的四个未更新起点估计一个通用幅值，消除原绝对差距的 79.1% 和 78.7%。校准后仍高 1.53% 和 0.66%，实测强方法比较应包含此等数据量竞争法。 [覆盖、训练分布与校准原表](utility_scope/material_innovation/vorticity_balance/training_window_factor/RESULTS.md)

### 纯历史六窗锚点后的有序 Native 方向

外折内对每个训练原件发出整文件外纯历史加回点。去窗均有序 Native 邻消息使旧、扩展物理 MSE 高 2.43% 和 1.86%，首段及去窗均均退化。相对容量匹配当前帧的差仅为 0.12% 和 0.03%，扩展倒置重训更强。固定权重读取倒置信号会变差，结合重训结果只支持依赖，尚不支持独立正确时序收益。 [原件留出和同权重干预](utility_scope/material_innovation/vorticity_balance/ordered_native_residual/RESULTS.md)

### 强数值圆柱点上的四状态与幅值

在原件留出和整窗物理 MSE 下，新增四状态在种子 42 落后匹配六窗并行 4.50%，也落后同一 Native 单轨迹上的已发布三读出 26.35%。真实调幅复核三个种子后仍落后冻结单读出 2.79%。离线逐窗分段真值比例也未补足四状态方向到三读出的差距。证据只覆盖已使用数值原件与本轮的状态实现。 [证据和复现](utility_scope/material_innovation/vorticity_balance/numerical_window_density/RESULTS.md)

### 数值慢时距的主干帧间效应

三种子在匹配历史查询后的慢时距去均和 lag4 降幅 3.51% 和 5.94%。按 Reynolds 组重采样仍跨零，去掉短回测保留了大部分效应，全部新头落后于冻结三读出全频带。 [证据和复现](utility_scope/material_innovation/vorticity_balance/native_window_components/RESULTS.md)

### 在真实发布强点上，回测状态的方向跨原件失配

固定真实 V，观察短回测求解的自由头在留出高 12.12%，抵消直接查询分支后高 13.98%。状态增量在训练原件对齐为正，在两个留出时距都转负，留出真值的非负整窗最优比例也仅能恢复约 0.30% 和 1.38%。单种子未证明对其它表征普遍成立。 [证据和复现](utility_scope/material_innovation/vorticity_balance/released_point_context/RESULTS.md)

### 同原件的时间迁移诊断

在随机顺序、时距、窗口和参数匹配下，同原件中段训练比严格跨原件的整窗 MSE 低 13.11%，组区间 [1.49%, 16.45%]。诊断臂仍未超过发布 V，其评价端点与训练时间隔离但原件有交集。 [结果与隔离登记](utility_scope/material_innovation/vorticity_balance/released_point_context/RESULTS.md)

### 短预测准确不等于残差符号可迁移

固定真正发布 V，放开每个时空块真值符号后，Native 正交方向有 13.88% 的离线上限，单一合法输入全窗放大不能兑现。学得的短辅助器将原件留出短四步误差降低 50.91%，其有符号残差与直接匹配均未改善完整物理预测。 [结果、证据与复现](utility_scope/material_innovation/vorticity_balance/observed_regime_transfer/RESULTS.md)

### 训练激励覆盖带来可复现但有范围限制的收益

在相同窗口数和物理时距下，宽覆盖使不同激励原件中段的有符号头和无回测头分别下降 8.60% 与 8.70%。后者相对 V 的按原件区间跨零。原激励端点即使加入匹配时间覆盖，空回测头仍高出 V 8.74%。固定直接 A 后的递推相对同信息非递推在原端点高 5.21%。神经幅值头接近源时距标量，正交场增量在四个面板继续增加误差。证据来自原件和 Reynolds 组留出的开发数据，独立确认保持封存。 [结果、反例与原始数据](utility_scope/material_innovation/vorticity_balance/excitation_coverage/RESULTS.md)

### 当前直接头有可归因的中段 Native 增益，短误差状态仍未通过对照

保留同一发布 V，三种子在较宽和原激励中段的显式 Native 查询相对纯历史查询重训降低 MSE 1.57% 和 3.80%，两种时距与动态指标全部保留。原端点查询收益的原件区间跨零，完整宽直接仍高于发布 V。宽窄训练差的动态方向在真值辅助评分中优于同能量种子差，正确短回测重复性、共享坐标算子和自由速度头均未在合法预测中获得独立收益。 [原始结果和复现](utility_scope/material_innovation/vorticity_balance/observed_error_repeatability/RESULTS.md)

### Native 动态对应成立，扩源后的有符号状态效应仍小

真实发布 V 固定时，两个中段的正序查询对倒序重训的整窗优势分别为 2.52% 和 1.55%，反射排除局部时间 Gram 及幅值解释。同一十个真实物理目标上的去均优势仍保留。扩入 28 条既用训练原件光靠空回测就降低原端点 MSE 10.18%。在更宽的同协议训练端，有符号状态只在较宽工况低于匹配空回测约 0.21%–0.27%，整体落后冻结的源拟合历史方向。 [验证和资料](utility_scope/material_innovation/vorticity_balance/native_order_innovation/RESULTS.md)

### 扩大拟合池后，显式 Native 的交互未获支持

较宽激励中段正序与历史查询的有符号增量分别为 0.2141% 和 0.2136%，配对交互为 +0.0001 个百分点，区间跨零。正序有符号的 MSE 仍比旧源拟合历史第二方向高 2.15%。种子 42 的逐窗辨识递推和两轴外自由修正未通过匹配强对照。 [原始结果与复现](utility_scope/material_innovation/vorticity_balance/expanded_support_factorial/RESULTS.md)

### 观测内状态辨识改善未跨到未来修正

真误差初始化的短回测中，全空间共享辨识相对持续低约 5%–9%。真实未来 20 帧的同容量并行在较宽激励中段仍低于共享递推。成功缩小矩阵的采样方差与新的谱稳定界均未恢复整窗改善。混合头相对严格零 Native 重训的独立物理优势为 3.04%–9.72%，新增显式查询顺序效果的原件区间跨零。 [真实结果与复现](utility_scope/material_innovation/vorticity_balance/window_state_observability/RESULTS.md)

### 已验证的数值收益和实测迁移反例

三专家相对强源的数值 MSE 降幅为 1.10%–1.94%，四面板两种区间均支持。相对同训练目标和容量的空回测平均头，较宽两面板降幅为 0.77% 和 0.65%。原激励端点区间跨零。实测开发回放相对发布 V 高 2.55%–4.38%，两组实际余差与迁移修正点积均为负；只换强锚后能量仍超出对齐收益。 [全量证据与可执行复现](utility_scope/material_innovation/vorticity_balance/temporal_expert_calibration/RESULTS.md)

### 实测监督覆盖有效，当前状态机制缺少独立证据

两个既有实测开发面板的强点优势按原件和 Reynolds 组均支持。等容量运动和错配削弱了有符号归因。两面板的严格零 Native 重训支持完整系统使用主干，显式 Native 的正序优势只有原面板获支持。旧 Poitiers 回放仍比岭回归高 7.20%。 [结果、原始数据和复现](utility_scope/material_innovation/vorticity_balance/measured_source_transfer/RESULTS.md)

### 严格历史、等能量活动与外部区域的实测反证

原实测晚起点正确回测比错配低 1.49%，原件和 Reynolds 组区间支持，运动优势区间跨零。活动单位有符号相对运动为 +0.23%、−0.05%，优势缺乏三种子支持。Poitiers 可见内部贡献几乎全部岭差距，不能由缺测邻域解释。候选仍需可迁移强点和实际动态修正。 [实验结果与回执](utility_scope/material_innovation/vorticity_balance/measured_direction_identification/RESULTS.md)

### 短段已知误差方向可复现，未来初始化和覆盖不足

同谱反射和运动均输给正确短段关系。相同方向只给真实第一帧时未来整窗仅恢复约 1%–1.5%，合法读出几乎没有可重复增益。固定直接头上条件耦合、跨分量特征及递推仍缺整窗优势。窗均交换确认同设施与 Poitiers 的相反方向。 [证据和复现](utility_scope/material_innovation/vorticity_balance/conditional_temporal_coupling/RESULTS.md)

### 合法首帧方向的正结果及整窗边界

首帧相对强直接点改善 35.83%、21.54%，旧 Poitiers 亦低 16.30%。同能量比较、局部正交补说明速度方向超出时距固定系数。真实传递多由起始几个物理提前量保留。简单源拟合持续性胜过运动，当前学习传播仍增加整窗误差。 [可复现记录](utility_scope/material_innovation/vorticity_balance/measured_initial_state/RESULTS.md)

### 首状态的短时空间贡献与首帧训练冲突

同首帧同容量下，原及扩展实测快档第 2–5 帧比等能量运动低 4.28%、3.06%，慢档低 1.09%、0.95%。物理时距相对帧索引整窗两区间跨零。相同输入的联合源拟合比这组神经模型整窗约低 0.49%、0.48%，去均动态优势也在联合参照。误差差分积分相对匹配错时不足 0.1%。等能量真实首余差在 0.12 秒内保留 10.09%–20.19% 的离线效用。把后续帧梯度接到同一个直接输出首帧的表示使两面板首帧 MSE 增 36.17%、56.32%，且整窗跨面板不一致。证据限于已用实测和旧 Poitiers，独立确认继续封存。 [完整配对和复现](utility_scope/material_innovation/vorticity_balance/physical_horizon_state/RESULTS.md)

### 首帧固定后的私有状态、强直接对照与主干来源

三种子 480 步，递推相对匹配并行整窗为 +0.40%、−0.26%，同等参数即时直接为 +0.60%、+0.37%，扩展区间跨零。切断跨步反向在两面板作用符号相反。完整 Native 路径相对完全纯历史重训低 1.22%、1.92%，后续显式 Native 差轴的匹配效应 −0.095%、+0.058%，多数主干价值来自上游。细节方向的离线潜力未被同容量对齐模型兑现。旧 Poitiers 续传比并行高 1.11%，保留该跨设施不利证据。训练到 960 步各匹配头明显改善，机制归因仍须按种子和面板拆开。 [独立状态整包](utility_scope/material_innovation/vorticity_balance/private_error_state/RESULTS.md)

### 固定状态在旧设施与数值—实测之间的方向失配

三个种子 960 步经同基准旧 Poitiers 复放，递推相对 480 步高 2.85%，相对源联合高 3.23%，两个原件区间跨零。配对训练介质后，原实测单源比实测源联合低 4.18%，数值源用于同一原实测强锚高约 6.32%。四个数值面板中，纯实测源相对强点高约 36.84%–48.88%，混合源缓解但没有可分的强点优势。数值弱锚重放仍保留纯实测模型的大部分损失，真实等能量配比仍有方向失配。尺度归一化混合略改善，纯实测转数值反向。见按原件成对、另按 Reynolds 分组的完整物理分数。 [实际配对与证据](utility_scope/material_innovation/vorticity_balance/state_medium_transfer/RESULTS.md)

### 共同低频带方向失配，余带保留部分主干增益

在同一源原件配对上，三个外折均选择 16×32 观测频带。纯实测模型移植数值的等能量共同带误差有七个面板×时距组合变差。限制新的神经速度输出到正交余带，在三个种子下相对强直接改善四数值面板 1.27%–1.53%，原实测改善 0.58%。同容量真有符号误差对没有改善纯观测运动控制。只给新增头保留 Native 的余带，相对在此路仅给历史读出，四数值面板进一步改善 0.54%–0.67%，且动态误差下降。上游仍使用同一次 Native。原实测的最强同域递推依然领先，独立确认继续封存。 [真实配对与复现](utility_scope/material_innovation/vorticity_balance/common_observation_band/RESULTS.md)

### 原实测递推保留同域优势，阶段时序及移植不足

内部激活递推在原实测三种子对旧实测递推的完整 MSE 降幅为 3.53%，原件配对区间 [0.53%, 6.61%]。去均动态相对旧参照的原件区间跨零，一帧速度增量误差上升。相对匹配隐藏并行的整窗和动态区间均支持改善。相同窗口只重复末次隐藏激活可达相近结果，当前证据不足以把收益归因于四个去噪阶段的顺序。纯实测权重在四个数值面板的完整 MSE 高出强直接约 73.50%–84.97%。限制到固定余带之后的低频动态校正仍无法恢复数值收益。 [原始物理证据](utility_scope/material_innovation/vorticity_balance/native_hidden_crosslead/RESULTS.md)

### 终态隐藏携带窗口特异性，物理时刻配对的小幅收益有限

固定局部隐藏能量后，同一原件、同一时距换窗口使原实测完整四阶段预测 MSE 升高 47.77%。同输入、同容量的错窗重训仍落后 12.39%，去窗均误差落后 9.49%。跨时距真实共同时刻的对齐训练比普通 MSE 低 2.67%，比错原件时刻低 1.23%，后者的整窗原件区间跨零。旧 Poitiers 对齐窗口比同原件错窗低 8.60%，最强旧递推的整窗仍比本轮配对头低。独立确认封存。 [实验、原始表与复现](utility_scope/material_innovation/vorticity_balance/terminal_window_state/RESULTS.md)

### 合法前缀的短时拟合与终态方向迁移分开

短观测预测相对持续性在原实测低 60.0%–69.4%，有符号响应的异介质重训仍未超强点。双源完全嵌套三种子融合在原实测相对去隐藏低 8.02%，相对已发实测终态高 3.58%，绝对收益未迁移至数值。旧 Poitiers 稳定匹配中单种子相对同容量无隐藏低 1.87%，相对既有强直接的区间跨零。 [实验及原始记录](utility_scope/material_innovation/vorticity_balance/prefix_direction_transfer/RESULTS.md)

### 真实末层零空间与输出速度的匹配证据

保范数错置后，原实测混合源直接零空间出现差异，但相对相同锚点和输出行空间未有稳定独立增益。输出行空间正向输运三种子比静止低 1.54%，比反向低 1.87%，仍落后于固定纯实测终态。完整最强点的训练加回点与部署对齐后，单种子相对组外底座低 6.24%，相对本身冻结强点约持平。 [实验及复现](utility_scope/material_innovation/vorticity_balance/output_null_transport/RESULTS.md)


### 单轨迹阶段机会与部署可预测性

阶段差存在投影余量，当前合法信息读出的整窗收益不足。原实测阶段神经头领先 Native 和 SimpleRes，相对冻结强点的改善区间跨零，且落后于同预算直接、等秩历史和既有签名匹配。同容量并行、同权重状态重置以及绝对值回测对照限制了帧间传输与局部符号归因。旧 Poitiers 开发复放落后于强学习组合，独立确认还未打开。 [完整证据与复现](utility_scope/material_innovation/vorticity_balance/issued_stage_directions/RESULTS.md)


### 真实短回测改善与剩余残差改善分离

等容量、同截止点监督的实测短代理，首次用更早或中间实测速度后在两档均改善约 7.3%。同样的代理改善经输入误差传入固定强点的神经并行模型，真正未来整窗改善约 0.047% 和 0.012%。当前证据限制从该短任务到完整剩余残差的读出。原实测可信度与并行的差异低于 0.002%，确认集仍封存。 [全部证据与复现](utility_scope/material_innovation/vorticity_balance/observed_response_reliability/RESULTS.md)


### 原实测存在显式 Native 的小幅贡献，配对监督未复现

三种子 960 步相对同容量同锚点的历史查询低 0.60%，原始组区间在零以上。配对监督相对同预算点 MSE 低 0.18%，区间跨零；相对已有短预算强点低 1.65% 可部分由训练预算解释。旧 Poitiers 的实测和混合角色继续低于强学习组合，零 Native 重训的差距同时含有冻结点和新增条件效应。 [实证和复现](utility_scope/material_innovation/vorticity_balance/cross_original_analogue/RESULTS.md)


### Native 显式输入收益与独立空间方向

原实测三种子显式查询实际收益为 0.599%，真实低阶历史空间内贡献 0.414 个百分点。空间外 Native 在等能量真值选择中不如错置，合法尺度效用仅约 0.015%。组外尺度和原型条件回测均未补足差距，旧 Poitiers 的体效应也不能超过强学习组合。 [完整配对与复现](utility_scope/material_innovation/vorticity_balance/matched_native_subspace/RESULTS.md)

### 真实双专家输出存在误差抵消，当前局部神经修正未超过固定组合

同一真实 20→20 发行中，Native 条件的神经强点与另一个只读取过去的神经点可以互补。原实测的逐提前量源拟合融合将相对 Native 神经单点的 MSE 降低 4.565%，旧 Poitiers 的等权在相同两点上降低 8.856%。旧学习组合仍是 Poitiers 的更高参照。局部可学习融合输给实测匹配的固定系数，改为从固定组合作零增量起点仍失败，观测有符号回测相对等范数运动的收益很小。抗扰训练在已干预场上可降低 MSE，等能量错配复现大部分收益。新开发假设应在双专家已取得的抵消上证明独立效用。 [原始依据、复现与控制](utility_scope/material_innovation/vorticity_balance/issued_forecast_stress/RESULTS.md)

### 误差大小能迁移，决定点修正的方向在来源到留出时衰减

两个真实专家的联合头在实测快慢档将共同误差大小的估计平方误差降低 44.51% 和 37.03%。真正决定混合方向的有符号内积技能为 −4.35% 和 +0.30%，三种子完整点 MSE 比源组外逆 MSE 融合高 1.88%。在共同真实目标时点，逆 MSE 组合的实际剩余向量跨时距余弦约 0.885，各自用本时距分歧方向投影后约 0.505，统一离线方向后约 0.825，错配共同方向也有 0.773。证据支持将物理剩余方向与各样本分歧坐标分离后做下一步检验。 [完整回执与原始量](utility_scope/material_innovation/vorticity_balance/conditional_expert_risk/RESULTS.md)

### 可预测的观测速度位移没有转成可迁移的未来残差状态

三个种子的物理观测坐标头相对冻结逆 MSE 增加 2.06% MSE。实际过去持出时刻的正向位移能降低约 46%–49% 的速度误差，未来隐残差搬运相对零位移效应为 −0.092%，将过去代理误差对齐至当前观测相对保留原址只有 +0.016%。真实向量方向仍有来源依赖。固定来源内层组外估计的标量后，观测与空间错配坐标在实测均约有 0.43%–0.44% 的小幅收益，匹配坐标独立效用没有证据。 [原始证据和复现](utility_scope/material_innovation/vorticity_balance/observed_residual_coordinates/RESULTS.md)

### 跨实际预测器的弱点修正与强融合剩余

多个真实发报共享同一个增量头，可以修正学习时留出的原生 DiPred。等范数观测运动复现了这项收益，单种子共享头使两专家的输出大幅靠近。去掉本地两维预测差异后，实测强融合仅改善 0.49%，与运动头相差约 0.02%，四个数值面板均退化。当前结果支持弱发报的重整，尚缺短回测误差在强融合上的独立效用和新的盲测。 [比较及原始结果](utility_scope/material_innovation/vorticity_balance/actual_predictor_transfer/RESULTS.md)

### 细网格查询贡献与来源覆盖

去掉观测回测中的两条预测分歧后，实测强点低 0.57%，相对等能量运动仅低 0.01%。细格真实查询相对实测固定强融合低 1.26%，相对等参数等网格插值低 0.48%，显式 Native 细节效应为 0.15%。实际收益可与真值可表达余量分开，粗格可达降幅已有 34.93%，细格为 48.95%。纯实测训练在数值退化，等量混合监督将四个数值面板转成约 8.6%–8.9% 改善，同时使实测退化 1.57%。旧 Poitiers 未保持整窗收益，仍缺同时覆盖两类域的强候选。 [投影控制](utility_scope/material_innovation/vorticity_balance/projected_support/RESULTS.md) · [细格及来源验证](utility_scope/material_innovation/vorticity_balance/projected_decoder_ceiling/RESULTS.md)

### 由合法观测组合两条已学残差

三种子双分支在已用同设施面板相对 V 得到实测 1.69%、数值 9.97%–10.47% 的整窗收益。运动对照复现了这项双域效应，冻结两分支再训练组合在实测与联合重训相近。固定 V 后重训 Native 查询消融，种子 42 实测显示显式 Native 有 1.19% 的条件增益。旧普瓦捷约 96% 权重已投向实测分支；学习组合和逐窗真值辅助最优凸组合仍分别退化 0.70% 和 0.20%。证据支持开发域介质适配与 Native 互补，独立的回测方向效应和跨设施稳定性尚待验证。 [分支、消融与部署证据](utility_scope/material_innovation/vorticity_balance/observation_conditioned_grid/RESULTS.md)

### 动作方向错配比采样强度变化更关键

同一实测原件的共同物理时刻，快档自身的 MSE 降低 2.37%。换用慢档动作能量仍降低 2.40%，换成慢档方向则增加 0.66%。旧普瓦捷正幅值离线上限为 +0.91%，合法增益模型为 −0.12%，原动作 −0.70%。混合旧设施原件留一相对 V 为 −0.52%。同一真实空间评价掩码下，细网格离线可达降幅为 48.37%。时钟重索引和幅值标定的有限效用，与残差方向学习的差距可以明确分开。 [物理时钟与跨设施证据](utility_scope/material_innovation/vorticity_balance/physical_clock_actions/RESULTS.md)

### 前一帧真余差的方向可以用于后续修正

冻结当前双专家已发速度并保持逐块修正能量，在离线诊断给出真实前一帧的剩余误差时，原实测整窗降低 8.54%，四个数值面板降低 5.67%–5.95%。给真实首帧的原实测降幅为 0.12%，同时距错窗为 −0.26%。有符号回测字典、运动、错置三者的旧设施真值选向上限均近 13%，当前合法学习头未兑现。以同一强点训练的四状态相对等容量并行仅有 0.004% 的单种子信号。仍缺合法可恢复状态及独立确认。 [诊断、三臂重训及独立发行](utility_scope/material_innovation/vorticity_balance/observed_direction_dictionary/RESULTS.md)

### 显式监督可传递梯度，留出原件的真实剩余仍难恢复

同一个 20→20 强已发点上，原实测的前一帧状态监督与匹配当前帧读出差距仅 0.00024%。末次隐藏状态在四数值面板的方向探针胜过局地等能量物理查询，直接自由加回的完整 MSE 相对 p 低 0.79%–0.98%。其去均动态只低 0.13%–0.39%，原实测和旧普瓦捷均退化 0.14%。同原件错窗可拟合训练批，但在来源外数值中普遍更弱。这是单种子、已用开发资料中的有限信号。 [逐帧状态、直接与迁移对照](utility_scope/material_innovation/vorticity_balance/supervised_residual_state/RESULTS.md)

### 强学习组合可解释显著的数值自由场收益

观测内同目标共同误差对照中，三种子自由头的数值整窗降幅为 16.22%–20.28%。加入有符号误差的独立差距各面板组区间跨零。限制在实际预测分歧空间重训的模型在数值超过同等自由头与源拟合线性组合，原实测仍退化。独立正交余量在该新强数值参照上有 0.64%–1.28% 的动态收益，并使原实测动态误差升高 0.31%。旧普瓦捷源尺度配平也未超过实际强点。尚无同一合法训练机制在强实测及数值参照后稳定独立改善动态的证据。 [逐原件、三种子及正交组合](utility_scope/material_innovation/vorticity_balance/observed_error_diagonal/RESULTS.md)

### 精确零均值未产生独立的递推收益

以已训练的更强预测组合为固定参照，全窗零均值正交递推在数值整窗改善 0.72%–1.19%，实测退化 0.24%，与匹配全前缀并行最多相差 0.002 个百分点。相邻帧传递缓解首帧误差，却使数值整窗收益降至 0.16%–0.22%。真值辅助在现有插值解码的输出空间内仍可降低原实测整窗误差 28.37%。后续证据需要来自合法状态对方向的预测，且应在实测的更强双专家 p 上复核。 [三折配对、真值容量、训练与实发核验](utility_scope/material_innovation/vorticity_balance/orthogonal_dynamics_after_span/RESULTS.md)

### 逐物理帧读取去噪内部变化后，匹配的物理变化仍能解释数值收益

在固定 p★ 后，内部变化使数值整窗 MSE 下降 1.74%–2.27%。同容量物理变化对照保留绝大部分收益，数值严格配对区间全部跨零。实测比实际强 p 高 5.105%，并比能量对照高 0.189%。核验使用同轨迹四步，没有额外在线发报。证据适用于登记的内部投影和既有开发工况。 [原件级及逐帧证据](utility_scope/material_innovation/vorticity_balance/lead_conditioned_denoising/RESULTS.md)

### 正反向观测误差没有兑现持续的物理预测收益

同目标的两侧辅助预测严格留出目标速度，二者误差差值抵消了共享测量项。双向误差自由头相对强实测 p 退化 3.95%，相对正向重训为 +0.072%，组区间跨零。真值调幅的整窗上限为 0.43%。冻结 p 的局部时间切向先移除预测分歧后，真值辅助的半帧内可达降幅 4.53%，该方向的合法估计仍待验证。 [正反向与离线诊断](utility_scope/material_innovation/vorticity_balance/bidirectional_observed_error/RESULTS.md)

### 半帧物理时间切向具有离线容量，合法系数仍缺方向对齐

从已发字段可构造预测分歧之外的局部时间方向。原实测的合法模型误差比强 p 高 0.246%，相对同容量自由正交头的 0.175% 优势区间跨零。时间作用很少触及半帧约束，且与真值辅助系数的余弦只有 0.016–0.025。真实与旋转时间方向组区间跨零。当前证据支持进一步检验来源覆盖对辨识的作用，无法证明半帧相位修正具有独立部署收益。 [拟合、分解和系数诊断](utility_scope/material_innovation/vorticity_balance/learned_forecast_phase_error/RESULTS.md)

### 有限的原件内加密未带来可确认的独立误差状态收益

相同源原件、两档时距、数值抽样以及整体预算时，替换约 23%–26% 实测呈现只使加密双向头相对冻结强 p 改善 0.074%，相对同容量加密直接头改善 0.035%，组区间均跨零。保持原预测方向的离线逐窗调幅上限为 0.344%。另已准备 240 个跨更多既有源原件的训练窗，先锁定单条原生轨迹，随后对隔离监督做整帧排重。独立确认继续封存。 [覆盖交互、方向诊断与来源](utility_scope/material_innovation/vorticity_balance/strong_mixture_measured_coverage/RESULTS.md)

### 宽覆盖的整窗收益很小，局部相位的离线持续性仍可检验

每折 19–22 条已用实测原件、高剂量替换 68.5%–73.9% 的呈现时，对冻结 p 的整窗改善为 0.051%，对同容量直接头为 0.034%，组区间均跨零。控制替换次数后，扩大原件覆盖也缺少稳定增益。共享于 5 帧、16×16 格点的半帧相位系数保留 2.32% 真值辅助上限，同能量正交旋转为 0.47%。只从前一真值帧得到的区域相位系数也有约 2.32% 的整窗改善。可部署推断仍需单独验证，独立确认继续封存。 [宽覆盖与相位诊断](utility_scope/material_innovation/vorticity_balance/broad_mixture_measured_coverage/RESULTS.md)

### 时空共享恢复少量首帧性能，当前辅助相位向强未来预测迁移失败

对 p 的实测首帧改善 0.293%，整窗改善 −0.013%，去有符号值对照的整窗差仅 0.001%。lag1 损失同时出现在时块边界及块内。相同前缀预测器在观测内两处的 1 帧回测系数余弦 0.609 与 0.826。最近一组相位与 p 的前五帧真值辅助系数余弦降到 −0.032 与 0.084，直接移用的前五帧物理 MSE 升高 1.048%。诊断限制的是当前辅助相位迁移形式。 [神经头、逐步 MSE 与合法迁移](utility_scope/material_innovation/vorticity_balance/coherent_phase_state/RESULTS.md)

### 冻结主干的跨帧导数可计算，仍缺稳定的剩余误差收益

64 个已用实测窗上的局部反向响应、跨块分量及有符号观测误差前向传播在固定等能量下均未改善 p。按区域真值辅助，原探针加运动切向的误差上限为 4.41%，有符号误差切向为 4.00%。相同网络学习的传播头在源上低 0.64%，组外高 0.15%，相对未传播运动头只低 0.099% 且组区间跨零。对齐余弦由 0.080 降至 0.026，首帧和 lag1 均退化。两个实际在线样本核对了原四步轨迹，独立确认仍未开封。 [匹配导数和真实修正](utility_scope/material_innovation/vorticity_balance/native_directional_response/motion_response_readout/RESULTS.md)

### 保持观测终点的振荡修正有小幅开发增益

从实际 20 帧历史估计外迫，准确度优势主要见于慢档。连续边界的神经头在最初三种子面板上全窗比冻结强 p 低 0.360%，相对同向固定幅值的差距只有 0.034%。外迫端点另 8 条同组实测原件的速度误差比 p 低 0.209%，区间跨零，比同向固定修正高 0.049%。用档案频率的离线诊断只多降低 0.127%，有符号回测换成等范数观测运动只差 0.004%。现有证据支持有限的固定波形贡献，未建立神经增量或独立确认。 [真实结果、两批文件和复现](utility_scope/material_innovation/vorticity_balance/actuation_state/RESULTS.md)

### 已测上游到达未提供有效的新增误差方向

外迫端点实测观测内留出的末四帧，上游延迟相对反向低 32.40%，相对持续性高 61.40%。在强 p 后的共同波带，能量配平的有符号修正使全窗 MSE 高 0.0017%。当前方向允许无约束真值辅助系数时，整窗也只低 0.0103%，去投影及纯波形对照上限同样低于 0.020%。波带和前五帧占余差能量 2.89%，已验证的瓶颈是受支持范围和当前方向对齐。 [逐窗证据和复现](utility_scope/material_innovation/vorticity_balance/observed_wake_arrival/RESULTS.md)

### 对齐的 Native 在同容量训练中有用，仍未超过冻结强组合

固定强 p 和 4–8、8–16 单元正交空间带，三种子 480 步相对同容量观察运动和错窗 Native 低 0.301% 与 0.438%。相对冻结强 p 高 0.276%，前五帧高 8.51%，末五帧低 1.60%。相同 Native 查询下替换有符号短回测的对照基本持平。留出真值投影可表达 35.98% 的整窗误差，实际源侧方向余弦 0.220–0.229 到组外降为 0.109–0.126，能量随预算增长。保留组外早段退化、来源优化与部署边界。 [逐种子、逐帧、在线及真值容量](utility_scope/material_innovation/vorticity_balance/spatial_scale_residual/RESULTS.md)

### 等工况训练介质替换的作用可区分，有符号回测收益仍缺证据

在相同配置、端点、时距和预发原生阶段完整的源槽，更换训练介质会改变实测与数值余差的可学习性。三种子数值专训比该试验固定参照低 10.63%，比强数值正交方法高 22.50%。混合签名与等能量观察运动的差距在两侧都不足 0.05 个百分点。已有方向的物理能量配平和同观测目标低通对照没有证明实测噪声是单一原因。 [配对、强参照和完整曲线](utility_scope/material_innovation/vorticity_balance/physical_medium_alignment/RESULTS.md)

### 严格纯历史仍是强竞争方法，DiPred 条件预测可提供互补

固定实测专家组合与数值正交发报后，保留四个短回测并逐提前量检索的神经状态没有超越强点，实测和数值组外与等能量运动相差均约 0.04 个百分点。数值训练 MSE 降 5.74% 而留出无收益，实测训练同预算未下降。旧纯历史集成在数值侧独立领先冻结正交点，但源组固定的凸组合还能比纯历史低 2.69% 配对 MSE，去窗均动态和 lag1/lag4 同时改善。按波段和窗口使用真值选择权重仅有额外 1.20% 实测和 2.35% 数值的离线空间。以上是已用原件的参照互补证据，新增状态的独立增益和新队列泛化仍缺证据。 [完整证据、复现入口与发报名册](utility_scope/material_innovation/vorticity_balance/frozen_anchor_residual/RESULTS.md)

### 新强组合限制了阶段读出的增益，真实残差动态依赖持续状态更新

同次去噪阶段在相同当前输入和等能量物理对照之上的数值整窗差 0.029%，实测为 −0.011%，区间均跨零。补足真实边界速度差后，数值首帧仍相对原分支退化约 0.69%。固定源组合的剩余误差有明确的一步空间关系。连续提供真实前帧时，按原件等权的后 19 帧 MSE 低 55.56% 和 69.09%。仅第一帧真误差或合法增量初始化时，后续自由递推均退化。每 4 帧离线给一次真残差，后 19 帧仍低 39.25% 和 48.09%。目前的合法预测未发现可以替代这些持续更新的信号。 [阶段方向、训练和独立发报](utility_scope/material_innovation/vorticity_balance/blended_residual_edges/RESULTS.md) · [预测状态与离线更新对照](utility_scope/material_innovation/vorticity_balance/blend_state_transition/RESULTS.md)

### 短时创新预测可改善一步误差，整窗效用受累积误差限制

严格自由递推相对匹配并行的完整 MSE 在实测和数值差约 −0.008%、−0.009%，均无组外优势。快档有符号线性创新相对零估计低约 6.45% 实测和 4.72% 数值，移入相同固定转移后合法整窗却高 5.47% 和 2.41%。参数量及输入不变而改为真实完整闭环 MSE 拟合后，相对逐步拟合有改善，相对强冻结组合仍高 1.13% 实测、低 0.30% 数值，后者组区间跨零。可学习的每帧状态水平使数值去窗均相对匹配并行低约 0.125%，首次种子整窗仍缺证据，同权重替换状态能使数值整窗略好。独立样本未打开。 [完整实验、误差分解及推理入口](utility_scope/material_innovation/vorticity_balance/driven_residual_state/RESULTS.md)

### 匹配物理时距后，近期短回测没有稳定优势

两档共同观测与未来目标逐值相同。用相同五帧辅助输入、双支持记录和 0.04 秒预见期，近期有符号支持相对较早支持的整窗变化为实测 −0.044%、数值 +0.091%，相对同能量运动为 −0.032% 和 +0.098%。分组区间均跨零。近期数值观察内回测明显变好，共同未来创新方向的改善没有随之出现。 [年龄、创新、整窗和逐帧证据](utility_scope/material_innovation/vorticity_balance/physical_support_age/RESULTS.md)

### 共同物理目标的残差创新分歧可核对，绝对速度自由递推失败

在同一实际时刻，两档真实残差创新之差等于两档已发强预测的空间创新之差，真实速度项抵消。用残差算子传播绝对速度时，保持相同初态、输入及全窗目标，实测与数值 MSE 分别比冻结强组合高 112.43% 和 486.82%。误差随更新快速增长。尚未分离坐标偏置、算子适配性及训练到留出的差距。 [离线恒等式、比较表和逐帧证据](utility_scope/material_innovation/vorticity_balance/common_innovation_target/RESULTS.md)

### 物理坐标递推的主要损失在源折已出现

只改末观测速度原点部分缓解退化。已核对实际递推与优化目标、首帧和历史权重重放。相同特征的无惩罚居中最小二乘在源折仍比冻结强组合高 87.35% 实测和 516.46% 数值。可见训练到留出的差距和岭惩罚只解释部分损失。 [拟合与留出误差](utility_scope/material_innovation/vorticity_balance/observation_centered_state/RESULTS.md)

### 匹配空间交换没有稳定改善强组合

相反数邻边交换在 240 步相对冻结强组合为 −0.462% 实测、+0.119% 数值，相对同号和并行控制的两个介质区间都跨零。保留强组合、Native、SimpleRes 和严格历史参照、逐帧误差及训练日志。研究在完成开发筛选后暂停，独立确认和实时端到端复核均未执行。 [实现、训练回执和原始曲线](utility_scope/material_innovation/vorticity_balance/learned_state_exchange/RESULTS.md)

### 恢复后核对空间交换线上入口，并归档小尺度动量输入

两个已有留出窗各执行一次冻结 DiPred，去噪时刻为 99、66、33、0，线上与缓存速度 RMS 差均小于 4×10⁻⁶ m/s。随后的三折张量输入重训未通过强组合，主臂相对其整窗配对降幅为实测 −0.713% 和数值 −0.126%。同权重更换通量方向后的改变量能量小于原修正的 0.6%。在同解析动量算子的真值上限中，强组合的 5.64% 实测、8.85% 数值均高于 Native 的 3.18%、5.23%。严格历史在数值已达 8.80%。这组结果给出后续优先检验的组合方向，独立神经收益和新轨迹仍缺证据。 [在线和通量实验](utility_scope/material_innovation/vorticity_balance/subfilter_flux_context/RESULTS.md)

### 强组合动量可归给端点分量，真实回测系数仍缺转移证据

源折和留出上的精确动量恒等式表明，强组合的非线性交互只占数值线性动量能量约 0.0034%–0.0050%。实际混合与线性组合的同秩真值空间几乎相同。两个端点的同秩联合放宽后，真实误差投影可降 8.01% 实测及 11.07% 数值。用真实未来 MSE 学的合法神经系数读出只改善 0.053% 及 0.138%，方向余弦约 0.04–0.22。改用错配、无符号与同能量运动短回测，增量差不足 0.014 个百分点。两域的短前缀误差符号仍缺独立价值证据，独立确认未开。 [源与留出完整记录](utility_scope/material_innovation/vorticity_balance/blend_momentum_interaction/RESULTS.md)

### 短回测局部运动效用随预测器加回点改变

保持最后一个输入帧不变的对称扰动准确测得短辅助的早期相位响应。观测内短预测使用局部运动校准，在实测相对源凸收缩低 15.07%，Reynolds 组区间在零上；数值改善 7.77%，区间跨零。四个实际神经头的 240 步主臂相对强组合为 −0.695% 实测和 −0.037% 数值。把已知局部运动系数直接传给同一短辅助的未来粗尺度预测，降低误差 0.568% 和 0.844%，但强组合上差 +0.028% 和 −0.045%。数值源三折对两个加回点拟合的缩放均符号相反。已证实的局部回测价值仍局限在特定预测器。没有打开独立确认。 [原件配对及可复现入口](utility_scope/material_innovation/vorticity_balance/observed_phase_response/RESULTS.md)

### 共同回测误差在观测内可转移，实际前缀的首帧优化可独立验证

五帧短辅助器以同一实际目标、相同优化和原件训练。单用另一预测器误差弱于自身，保持同一接收器和匹配源风险后差距仍在。正交共同误差在部分观测目标仍有收益，真实未来的同容量对照相差不足 0.02 个百分点。离线换最近一次发报值为相应真实帧，辅助均值 MSE 相对合法发报前缀低 42.03% 实测、47.52% 数值。训练时改用实际发报前缀，相对先用干净前缀训练再用合法前缀推理的对照低 1.85% 和 4.91%，完整预测仍未通过冻结强组合和匹配直接历史。

对完整目标的分帧梯度检查显示，前期整窗更新可与首帧改善冲突。只改变两臂等容量网络的分帧参数共享，独立首帧头相对独立第 11 帧头的首帧 MSE 低 5.16% 和 16.91%，相对强组合低 1.46% 和 7.76%。完整 MSE 相对强组合为 −0.327%/+0.076%，相对同容量分帧对照仅 −0.001%/−0.010%。可归因于参数共享的首帧结果尚缺多种子和独立范围。即便首帧全消错，冻结强组合整窗也只降 0.721% 和 0.339%。后 19 帧的合法联合预测价值仍未建立。 [配对、原始梯度、首帧贡献和复现](utility_scope/material_innovation/vorticity_balance/predictor_error_transfer/RESULTS.md)

### 同次阶段的条件关系与累积有符号效用有可测差距

固定每帧去噪幅度和终态，实测 lag4 余差关系相对同轨迹错时的预测 MSE 低 2.29%。扣除原件关系的均值偏移后，数值 lag4 增量关系仍低 1.59%。控制相同源侧接收尺度后，合法直接供体相对真实方向的余弦接近零。在真实供体离线臂，条件系数改善单个增量，源时滞表的动作累积后与原余差对齐更强，整窗低 3.34% 和 2.50%。训练整窗的递推相对并行差约 +0.003%/−0.001%，相对冻结强组合 −0.620%/+0.686%。独立有符号供体和整窗对齐要分别成立，当前两者均未通过。 [匹配条件、离线替换和完整物理 MSE](utility_scope/material_innovation/vorticity_balance/conditional_residual_links/RESULTS.md)

相同参数、实际前缀和抽样的直接有符号四帧差分监督，只把实测和数值持出方向提高到 0.0145 和 0.0556。相对直接点预测求差的净 MSE 为 −0.201%/+0.228%。使用同一合法首四帧累积后，实测和数值完整物理 MSE 比匹配直接控制高 1.53% 和 0.75%。只更换局部监督目标没有解决整窗对齐。 [训练、局部方向与完整累积](utility_scope/material_innovation/vorticity_balance/conditional_residual_links/signed_donor/)

### 热对流中同次 Native 有增量价值，主要整窗收益仍来自窗均

跨三个种子，热对流原协议及活动配对的整窗 MSE 比源选冻结岭组合低 3.74%/2.94%，比实际旧强点低 3.41%/2.80%。在相同冻结岭组合上以显式历史查询替换 Native 查询重训后，完整 MSE 回升约 1.12%/1.17% 的相对差。以纯历史固定点加回时，两个面板的显式 Native 效应为 +0.28%/−1.04%。真实相位相对错相位的增量小于整窗收益，冻结窗均后独立重训动态也未恢复实用优势。热对流两面板共享部分原件，实测和两域冻结转移未复现强参照收益。严格观测运动重训修复了实测零运动位置的有符号回退，结论相同。独立确认继续封存。 [源配准、原始数据与动态反例](utility_scope/native_phase_transfer/RESULTS.md)

### 活动配对上出现有符号空间响应，动态和强基线优势仍有限

源原件三折得到的实际修正效用不足以让有符号读出稳定超过单个源系数。热对流该两臂线段的逐窗真值余量为 0.38%–0.51%。独立的直接奇响应三种子在活动配对胜等范数错配 1.07%，在原协议落后偶对称 1.23%，实测匹配效应接近零。冻结同一运动底座仍有活动配对的 0.77% 整窗改善，同预算偶对称的动态 MSE 更低。剪切流继续落后实际强参照。原件重叠和同种子既有强头是余下的主要反证。独立确认未开。 [跨折、重训、固定底座和物理逐帧](utility_scope/conditional_observed_context/RESULTS.md)

### 零窗均状态未建立跨种子动态收益，原生噪声差满足同轨迹等价

冻结同一强预测后，四状态在热对流活动面板相对冻结点高 0.264%，首帧高 15.87%。活动面板相对直接前缀的状态探针从单种子动态降低 0.625% 变为三种子高 0.064%。首帧修正的动作能量超过了实际有符号对齐。时间位移的真值上限较小，合法源系数未迁移。原生四步的隐含噪声变化按实际调度器系数由连续干净估计之差重建。内部解码激活小样本筛选相对真时序干净场无稳定增益。独立确认未开。 [逐帧、训练与诊断](utility_scope/dynamic_state_context/RESULTS.md) · [内部激活匹配](utility_scope/native_trace_features/RESULTS.md)

### 同轨迹条件导数能提供局部方向，合法读出没有稳定转移

保持同一接收器，热对流的有符号条件导数相对等范数运动和错序有离线局部可达量。首阶段已解释大部分方向，完整四步与首阶段的响应方向余弦为 0.939–0.956。同信息局部系数和自由时空向量经完整源训练都未稳定胜过冻结强点。源折外接收器使热对流残差变大，但改进留出校准的幅度很小。独立确认速度未读。 [实际调用、局部上限和物理预测](utility_scope/native_conditional_sensitivity/RESULTS.md)

### 等预算热对流源覆盖不足以稳定改善帧间残差

同 Prandtl、逐步相同七个源窗下，覆盖同 Rayleigh 的有符号读出相对交换原件在原协议只低 0.022%，活动面板高 0.296%。固定源成员的晚段运动匹配与固定起点的成员互换给出相反活动效应。相同呈现数的 80 个不同训练窗相对混合 40 窗在两面板分别低 3.86% 和 2.65%，增加到 120 窗后相对 80 窗无稳定追加收益，仍落后既有完整源点。真实覆盖不足和条件选择缺乏证据都需保留。30 个已知训练原件的新初值已做元数据预登记，未读取速度。 [完整交叉与源剂量](utility_scope/rayleigh_source_coverage/RESULTS.md)

### 扩充初始条件覆盖可改善热对流开发预测

固定旧完整源训练日程，只交换同原件同时刻的热对流初值，有符号和严格运动三种子都受益。相同岭组合下，真实 Native 查询相对匹配历史查询的约 1% 整窗效用能与底座分开。相同相位错位重训的四臂比较显示，两个热对流面板的整窗有符号独立交互区间跨零。实际剪切流在已发布奇响应、严格历史和零 Native 神经参照下构成反例。主张限于已用开发面板，原始训练窗口有物理时钟和严格内容排重记录。 [原件数据及机制对照](utility_scope/rayleigh_member_extension/RESULTS.md)

### 训练覆盖解释多数剪切流退化，强历史优势仍在

加入同起点的剪切流源窗时，有符号和严格运动均明显改善留出剪切流，热对流有小幅代价。去掉显式 Native 查询的等容量重训在剪切流进一步改善，且冻结严格历史更强。严格历史加回点的 Native 查询在剪切流未改善整窗。按原件组外拟合的标量选择器保留了热对流上的主干价值，剪切流相对严格历史降 1.57%，区间跨零。两端点五帧块的离线可达量约束了重加权路线。 [固定预算源替换与四角比较](utility_scope/rayleigh_member_extension/SHEAR_RESULTS.md) · [合法选择和离线余量](utility_scope/source_relative_reliability/RESULTS.md)

### 已有融合张成空间之外存在可学的慢变化

相同物理 MSE 和折外发报下，五帧内正交高通修正至多追回约 0.1%。在整窗去均且每块与两点分歧正交时，慢快并行头在三组开发面板相对真实拟合选择器下降 0.75%、0.59%、0.56%。整窗均值未获修正，真实首帧与 lag1 构成反例，显式 Native 查询没有独立增益。剪切流相对严格历史的区间仍跨零。解码器可达量和八窗延长拟合说明可表达空间与训练充分性均需单列，目前读出的外推能力仍有待检验。 [约束、参照与逐帧](utility_scope/projected_dynamic_state/RESULTS.md)

## 独立首帧预测与后续帧间修正

独立学习首帧再直接建模后续场，使冻结强融合的整窗物理 MSE 下降 1.02%、0.89%、0.82%。三组开发面板的显式 Native 查询在独立首帧头上建立了 1.31%–2.02% 的净收益。容量匹配空间递推未在三个面板都取得优势，积分读出也未修复第 1→2 帧误差。剪切流相对严格历史的原件配对区间跨零。 [物理结果](utility_scope/continuous_projected_state/RESULTS.md) · [精确区间](utility_scope/continuous_projected_state/original_bootstrap/paired.csv)

## 完整 Native 信息与后续显式查询的独立效用

与完整同容量纯历史重训配对，Native 方案两组热对流整窗改善 5.90%、4.08%，剪切流 1.00% 的区间跨零。三种子的热对流整窗方案差值几乎都已存在于融合基底。固定首帧和基底后，后续显式 Native 查询改善两组热对流的 lag1，整窗效应区间均跨零。原始后续读出误差在应用约束后变小。局部监督在热对流修好第 2 帧的一部分，剪切流首个跃迁仍有明显过度修正。 [完整对照](utility_scope/early_residual_transition/RESULTS.md) · [条件重训](utility_scope/early_residual_transition/crossed_query/paired.csv)

## 冻结发报上的物理顺序、lag1 监督与外部旧复放

三种匹配重训支持带符号 Native 查询的正确物理顺序改善 lag1。直接监督实际预测的相邻帧变化在本域三面板和旧复放的四个几何改善 lag1。旧复放数值圆柱的整窗多错 1.20%，五几何均落后独立首帧加标量参照。固定已训练首帧隐状态的额外隐空间输入未超过已有强头。 [风险与强参照](utility_scope/staged_native_phase/RESULTS.md) · [旧复放原件配对](utility_scope/staged_native_phase/opened_geometries/paired.csv)

## 后续场的组外符号效用与范围

源预测器、效用读出和被评分原件三者分开的六次评分未支持有符号标定稳定超过静态和幅值参照。旧复放五几何对原有相邻帧后续场的离线最优非负缩放都仅能追回不到 0.09% 整窗 MSE。数值圆柱和实测流固耦合主要受方向失配限制。Native 按序速度差的离线可达空间在部分旧几何低于历史方向。 [组外结果](utility_scope/staged_action_utility/RESULTS.md) · [旧复放方向和能量](utility_scope/staged_action_utility/transfer_action/summary.csv)

## 等量源覆盖修复数值圆柱的有符号失配，正确时序改善 lag1

固定冻结首帧、强标量、训练预算和其余七槽，模拟新源三种子在旧数值圆柱的整窗风险比等量旧源低 5.03%，比强标量低 1.09% [0.73%, 1.50%]，lag1 低 4.07%。动作能量略增，方向内积的改善解释净收益。数值流固耦合、实测翼型和档 1 复制区间给出反例。等能量相位反射继续保留 Native 共同输入和首帧，新源上的正确顺序能在三个种子改善 lag1，整窗有一个种子反转。有符号回测平均没有超过同能量合法运动。当前证据把范围限定为已开数值圆柱及其实际采样时钟，对充分的纯历史替代和新数据仍缺证据。 [等量数据、强参照和机制](utility_scope/staged_source_coverage/RESULTS.md)

## 同末观测的训练时钟与两点互补

同圆柱原件、同末次观测下的粗档训练在两个实发路径都有收益。Native 路径相对其细档训练在粗档评价物理 MSE 降 3.86%，零 Native 路径降 7.74%。匹配纯观测查询接近实际 Native 查询，双档的强纯历史冻结点仍略胜单独 Native 粗档点。两点真正等权结合在已用圆柱优于两个端点，取得低 16.79% 的纯历史标量归一化风险。等权都保留时，粗档 Native 后续场相对冻结标量组合再改善 3.71%，实测流固耦合和热对流常规仍由单独 Native 点领先该组合。主张限于这批已打开原件的条件互补，有符号回测和跨域选择仍缺匹配证据。 [真实共同时间、纯历史、完整组合](utility_scope/staged_clock_query/RESULTS.md)

## 强组合之后的符号结构和条件化 Native 价值

零增量起步的空间场在已用圆柱相对实际等权强点降 16.08%，同信息标量头无法复制这一收益。动作收益来自逐帧整场与两点差正交的部分。相同模型用严格观测历史重新训练，达到了接近的完整 MSE，限制该圆柱的 Native 归因。旧受控圆柱的无标签复放则相对已学纯历史下降 3.04%，lag1 和去均动态共同改善。回测有符号分量在普通圆柱可超过等能量运动及幅值，保持有符号均值的反射仍恢复平均结果。实测翼型和实测流固耦合是端点和机制的反例。 [真实物理输出和三种子消融](utility_scope/staged_blend_state/RESULTS.md)

## 充分学习的历史起点之后，Native 的独立方向收益

在 130 条原件的四折真留出上使用全六组双折排除发报。普通数值圆柱的自由场相对真实等权低 2.43%，相对等幅双历史低 1.67%。旧开发和旧复放的等幅对照分别低 0.51% 和 1.52%。相对纯观测自由场，净收益集中在 Native 分歧方向。保持同一个 Native 条件标量，使用同范数的纯观测垂直场比 Native 条件垂直场在旧受控圆柱低 0.45%，比标量低 2.12%。实测翼型、实测流固耦合的最强参照仍领先。没有新独立速度数据，也没有递推归因。 [完整风险与对照](utility_scope/learned_history_anchor/RESULTS.md)

## 固定标量后 Native 时间方向与正交梯度

普通圆柱四折发布中，Native 条件正交场相对标量低 3.08%，相对等容量纯观测低 0.58%。旧数值复放相对已发布最强配套组合高 1.33%，末五高 3.93%。同范数原始 Native 查询相对真实双纯历史方向在旧复放低 1.46%，仍未超过先前分离组合。改变标量训练暴露只改变平行误差，两个正交场的输出在浮点误差内相同。实测翼型、实测流固耦合和更强跨域参照保留。 [机制及完整评价](utility_scope/scalar_residual/RESULTS.md)

## 固定强组合和相同长训练的空间状态

三个种子相同 1440 更新，普通圆柱的四折发布整窗相对冻结强组合低 17.15%，相对同容量并行低 3.68%，末五低 6.08%。旧数值复放相对并行低 2.76%，数值流固耦合低 2.59%。普通圆柱的首帧相对并行高 27.34%，实测翼型与流固耦合相对冻结点仍恶化。等幅双历史方向、等幅运动、有符号初始化、真值正对照、同权重状态重置和跨步梯度切断都已记录。较长并行训练与跨域压力反例限制了主张，独立确认数据仍封存。 [实际对照](utility_scope/split_state/RESULTS.md)

## 同物理采样间隔下的实测监督覆盖

保持长训练和固定强组合，实测监督替换两个训练槽后，混合单状态相对纯数值单状态在两组旧实测原件低 11.11% 和 11.51%。匹配的纯数值重采样未复现改善。最强已发行实测专用头仍领先，旧跨设施岭回归也领先 9.77%。扩展面板单折上，同权重重置恶化，重置重训追平自由递推。这一阶段支持同设施的监督覆盖，尚缺可迁移的帧间状态机制。 [实测、动态与跨设施证据](utility_scope/mixed_piv_state/RESULTS.md)

## 固定样本后的风险尺度

保持种子、完整训练槽位和步数，统一实测与数值受控圆柱的损失分母后，普通数值圆柱比混合分域尺度低 4.52%。实测两面板相对原混合头多错 4.64% 和 6.07%。统一尺度在两面板仍比纯数值头低 7.51% 和 5.00%。一个优化种子的原件与 Reynolds 组配对证据表明，原件覆盖和监督权重都影响跨域结果。 [重训、逐帧读出与配对](utility_scope/mixed_risk_scale/RESULTS.md)

## 观测上下文写入与显式 Native 方向

保持真正同样本和同容量，重复加入已观察上下文使三种子普通数值圆柱和原实测面板的整窗风险低 5.05% 和 2.57%。强纯数值或实测专用头仍有竞争力，旧设施岭回归领先。相同预算重训另一个采用真实双历史方向且逐提前量匹配范数的加法头，验证了数值普通圆柱追加显式 Native 方向的 8.30% 改善。旧实测两面板未复现这一方向收益。无符号和等能量观测运动重训没有证实回测符号提供独立改善。 [原件证据与真实逐帧](utility_scope/context_conditioned_writes/RESULTS.md)

## 强实测 motion 点与 Native 加法点的场值互补

同原件速度、目标和原生预报字节核验后，固定两支未来场等权的整窗风险相对实测专用头低 2.19%、6.32%，旧 Poitiers 降低 5.83%。相对旧 Poitiers 岭回归的 1.51% 降幅区间跨零。真实双采样档运行核验每窗四次去噪。等能量内部局部路由和强匹配重训未超过简单标量校准，数值工况也退化。后续需超过已验证的最终场等权参照并证实独立的有符号余差。 [物理风险和推理](utility_scope/native_query_reliability/RESULTS.md)

## 固定等权后的方向修正与幅值边界

15 条曾用于开发、未进入两套最终头训练的原件产生 60 个经内容检查的训练窗口，共 240 次原生去噪。三种子方向外神经头在原面板比同输入直接头多错 1.27%，对照无符号也未证实独立收益。两段缩放岭相对固定等权在原面板降 2.20%，扩展面板降 1.09% 且原件区间跨零，旧 Poitiers 多错 0.29%。原岭回归单独保留方向外分量时，旧 Poitiers 多错 1.29%。现有结果支持首帧过度修正和跨设施方向误差两处瓶颈。回测符号的独立价值和被观测状态解释的跨设施迁移仍需验证。 [原始逐帧、对齐分解与协议](utility_scope/fixed_blend_residual/RESULTS.md)

## 局部观测主轴没有改善跨设施方向对齐

十九个合法速度差分的局部协方差主轴，经过源组跨拟合、旋转与固定轴重训、相同波幅和同一锁定等权点检验后，未产生可复验的跨面板 MSE 优势。旧 Poitiers 的现有方向外修正经真值逐帧正向缩放和允许反向时，可分别回收 0.44% 和 0.77%。这些界限只约束当前向量，支持转向能生成新空间方向的候选。 [物理原件配对与逐帧上界](utility_scope/observed_action_axis/RESULTS.md)

## 校准岭之外的相位表示量

对齐相位方向与同秩同能量的错位方向相比，离线三面板分别多回收约 3.0、3.2 和 4.2 个百分点的相对预测风险。使用可部署的压缩回测读出未超过提前量读出，在旧 Poitiers 相对强两段岭多错 0.22%。结果将结构表达能力与可观测系数恢复分开，当前尚缺有符号信息的独立收益。 [离线能量与实际预测](utility_scope/fixed_phase_tangents/RESULTS.md)

## 观测位移初态的独立预测贡献未成立

四折三种子、等容量和实际物理损失下，真实有符号位移状态相对同容量无位移头的收益仅 +0.0008%、−0.0019%、−0.0023%，其区间均跨零。相对提前量相位读出，三个面板均有小幅损失。固定权重清除合法位移时，输出改变量相对修正 RMS 从首帧 4.21%–5.74% 降至末帧 0.06%–0.13%。该证据限制初始化注入及当前监督，持续可读的观测误差是否有用仍待匹配训练。 [神经配对和逐帧干预](utility_scope/fixed_phase_tangents/STATE_RESULTS.md)

## 持续读取与提前量匹配定位位移转移边界

三种子同容量持续读取使旧 Poitiers 的第 20 帧位移干预 RMS 由仅初始化的 0.16% 升到 3.23% 的完整学习修正 RMS。整窗仍比提前量相位多错 0.44%。同一辅助任务内的短观测预测可降低 4.19%、3.92%、2.66%。在同一真实未来首四帧与等修正能量下，两个同设施面板的辅助与已发预测相对收益之差区间分别为 [1.00, 3.80]、[0.52, 2.08] 个百分点，旧 Poitiers 跨零。余差目标和校正切向会随实际预测器变化。 [完整真实点、同能量和原件统计](utility_scope/fixed_phase_tangents/persistent_phase/RESULTS.md)

## 预测链上的对齐漏损与剩余方向

六条实际预报共享目标、观测位移和能量。从 Native 到等权场，旧 Poitiers 的方向变化使效用增加 1.67 个百分点，中心变化则减去 2.61，合计少 0.93，分母为等权场 MSE。两个实测源面板的方向项也为正。已发纠正以外的单个等能量位移在三个面板的收益区间均跨零。 [原件配对和物理恒等式](utility_scope/fixed_phase_tangents/forecast_ladder/RESULTS.md)

## 对照收益与正交加回收益的区别

旧 Poitiers 的有符号三方向读出相对同容量错位与无符号低 0.86% 和 0.58%。同冻结点、同能量的实际提前量读出仍领先 0.21%。只加去掉该读出后的分量，相对提前量在原实测、扩展、旧设施近零或退化。单次原生发报预算不变。这批结果限制已测相位位移族，尚未证明更一般的 Native 剩余动态可由短辅助误差辨识。 [实际强参照与正交回放](utility_scope/fixed_phase_tangents/forecast_ladder/transport_span/RESULTS.md)

## 固定强点后相位外 Native 非等同于历史余量

等秩等能量地剔除相位和已有校正后，Native 增量的离线上限在四个面板是 1.03%–1.95%，历史方向为 2.28%–3.96%。空间错位对照四个面板均低于 Native，实际有符号观测读出相对只读提前量的差很小。数值开发面板零样本实测源拟合的 Native 有符号读出提高误差 0.13%。 [完整配对和共有时点](utility_scope/fixed_phase_tangents/beyond_phase_innovations/RESULTS.md)


## 历史已发修正后，Native 独立方向的读出受限

正交补和联合能量限制下，Native 方向在四个开发面板均保留超过错位的离线上限。两组同设施点预测低 0.267% 和 0.141%，旧设施和数值开发的区间跨零。同方向的提前量读出基本复现该收益，同容量错位回测与实际回测的整窗区间均跨零。数值雷诺数组留出重拟合未恢复整窗收益。首帧均有代价，证据约束当前全场系数读出，不外推到局部有符号状态。 [原始结果和核验](utility_scope/fixed_phase_tangents/beyond_phase_innovations/HEADROOM_RESULTS.md)


## 扩大方向秩后仍需分开表示容量和可预测性

已发历史修正与总能量固定，六维 Native 全场平滑方向在四组的离线上限为 2.52%、2.64%、2.82%、5.04%，同数值物理目标的两个步幅为 4.05% 和 4.32%。四象限相对等秩全场形状在三个实测开发面板区间跨零，在数值开发面板多错 1.22%。上限供可学性筛选使用，真实未来不得用于部署读出。 [等秩同能量诊断](utility_scope/fixed_phase_tangents/local_innovation_geometry/RESULTS.md)


## 可达秩六空间没有变成可迁移的状态更新

规范坐标、精确零增量、真实梯度与两种递推通过运行验证。有符号单状态对强点在原实测低 0.272%，扩展实测低 0.011%，旧 Poitiers 和数值分别多错 0.558%、2.412%。数值项的对齐为 −0.351%，校正能量为基准风险的 2.060%。数值组留出重训对强点仍多错 0.159%，对照同域非递推也落后。结果来自预登记单种子开发筛选，没有独立确认。 [训练、可部署回放和物理配对](utility_scope/fixed_phase_tangents/rank_six_state/RESULTS.md)


## 已有空间校正在当前同目标仍保留数值收益

在 52 个当前数值开发窗上，固定旧空间系数的整窗物理 MSE 下降 2.72% [2.44, 3.31]，时序控制下降 0.67%，错位方向多错 0.02%。首帧多错 1.96%，去窗均误差少 2.53%。该路径可作为神经残差研究的真实竞争解释，不证明可迁移的有符号空间或时序状态。 [固定系数真实回放](utility_scope/fixed_phase_tangents/coarse_spatial_readout/RESULTS.md)


## 完整空间解码有数值作用，最强参照仍受首帧约束

仅用 28 原件训练的有符号全场读出在九文件复放改善 13.52%，换到 13 原件的当前最强空间点后只改善 1.15%，原组区间跨零。同样窗口把输入和加回点换成弱各半空间场时改善 11.74%，绝对误差仍高于当前强点。去显式 Native、切断跨帧梯度和固定权重重置进一步限制机制归因。 [全场结果、消融与逐帧曲线](utility_scope/fixed_phase_tangents/coarse_spatial_readout/full_field/RESULTS.md)


## 在当前数值窗上匹配训练参照能减轻失配

固定推理强场，强场训练较弱场训练整窗少错 6.77%，两者较冻结强空间场均退化。强场训练快档首帧仍多错 71.98%。固定源窗口上训练风险下降，现有同域组外覆盖不足以恢复部署增益。 [匹配参照、训练复放和物理时钟](utility_scope/fixed_phase_tangents/coarse_spatial_readout/matched_anchor_fit/RESULTS.md)


## 同组排除后的混合训练收益与首帧能量代价

三种子混合直接读出的整窗物理 MSE 比固定强空间场低 3.43% [0.69, 5.36]，0.02 秒首帧多错 50.60%。相同抽样和参数时，加入有符号误差的整窗点风险比空回测多 0.67%，与错位通道接近。三种子平均倾向读出首帧多错 1.02%，整窗低 2.39% [−0.45, 4.38]，相同容量逐间隔积分未胜平均倾向。所有评价来自已用开发数据。 [覆盖与有符号对照](utility_scope/fixed_phase_tangents/coarse_spatial_readout/coverage_capacity/RESULTS.md) · [实际逐帧倾向读出](utility_scope/fixed_phase_tangents/coarse_spatial_readout/residual_tendency/RESULTS.md)

## 辅助回测时钟和训练方式未给出独立的数值点预测增益

快慢两档共享的观察与因果发报已逐值核对。时钟对齐后有符号直接和有符号平均倾向分别比配对空回测多错 1.14% 和 1.03%。同权重空间错配改变实际输出，说明网络读取了误差。换成真实速度监督的组外交叉短预测后，观察内短预测比持续性好 57.06%，相对同输入 FFORMA 不占优，其误差下游仍未超过空回测。两套均为单种子开发筛选。 [时钟及错配对照](utility_scope/fixed_phase_tangents/coarse_spatial_readout/physical_clock_context/RESULTS.md) · [学习短预测器及配对下游](utility_scope/fixed_phase_tangents/coarse_spatial_readout/learned_clock_support/RESULTS.md)

## 数值混合读出未超过分开的旧原件竞争参照

预训练混合直接与平均倾向在六个旧留出原件复放，相对固定空间场点估计少错 9.11% 和 6.95%，相对锁定的同原件旧空回测递推分别多错 4.19% 和 6.67%。三种子都同向。复放改变了原件和参考场条件，该比较本身不能分别估计两者。 [原件、权重和逐帧复放](utility_scope/fixed_phase_tangents/coarse_spatial_readout/mixed_clock_transfer/RESULTS.md)

## 参考场进入网络后改变了实际校正

同一当前原件和强加回点上，读入变为中点场使直接和平均倾向分别多错 2.64% 和 2.32%，组区间在零以上。同一中点校正换到强加回点后分别少错 14.26% 和 15.90%。干预区分了模型对读入参考的依赖与输出基础场的改善，两个效应均基于原权重组外复放。当前文件上的两因素干预不能单独解释旧文件迁移差距。 [交叉干预与逐帧证据](utility_scope/fixed_phase_tangents/coarse_spatial_readout/mixed_anchor_intervention/RESULTS.md)

## 配对参考训练将收益分配到较弱参考

复用相同训练槽、真值、容量和预算，配对参考训练相对原混合模型在中点上少错 2.75%，在实际强点上多错 2.09%，两组方向均有配对区间支持。快档首帧在强点也多错 3.63%。这是单种子组外结果，当前模型和损失下的配对训练未缓解强点的动态代价。 [训练对照、组区间和逐帧图](utility_scope/fixed_phase_tangents/coarse_spatial_readout/paired_reference_training/RESULTS.md)

## 首帧梯度偏弱，整窗两参考之间未见系统性反向

准入训练数据上，两参考整窗全参数梯度在 384 步的平均余弦为 0.65 至 0.70。快档强参考首帧与末五帧范数比为 0.20 和 0.21，方向近正交。该证据来自相同训练原件上的检查点诊断，未建立改变梯度分配就会改善组外整窗。 [梯度对、损失范围和限制](utility_scope/fixed_phase_tangents/coarse_spatial_readout/reference_gradient_geometry/RESULTS.md)

## 首帧信用分配和递推的效用局限在快档首帧

相同采样槽、容量和训练预算下，首帧训练加权三种子使 0.02 秒首帧比原混合递推少错 13.75%，仍比原固定空间场多错 29.89%。与原混合递推相比，整窗少错 0.13%，区间跨零。同容量并行模型快档首帧多错 14.70%，整窗几乎相同。旧原件复放保留这两种快首方向，整窗仍落后于旧强竞争方法。 [三种子配对和旧工况复放](utility_scope/fixed_phase_tangents/coarse_spatial_readout/first_lead_credit/RESULTS.md)

## 当前规模下可确认的主干价值来自发出的较强参考场

纠正字段索引后，真实对照在当前七个留出组给出三种子结论。原模型和仅在参考场中使用 Native 的模型，比匹配纯历史重训分别少错 17.79% 和 18.07%。同一参考场上的显式 Native 去除重训改善点估计 0.35%，组区间跨零。独立纯历史入口核验未来场及 Native 均不进入。在分开的已开封旧原件上，含 Native 相对纯历史仍少错，但未胜旧强竞争方法。 [原场、强组合和相同容量对照](utility_scope/fixed_phase_tangents/coarse_spatial_readout/native_reference_access/RESULTS.md)

## 用合法发报增量驱动的路径状态没有独立整窗价值

当前同一宽度、数据和预算下，Native 路径和真实历史驱动、空间错位驱动的整窗物理 MSE 无可判别优势。递推相对同容量并行路径改善快档首帧 9.48%，仍未超过原混合递推的快首。该实现与已核对的 Neural CDE 路径机制有近邻，研究比较的区别是空间和原生单轨迹协议，以及匹配移位和历史驱动。 [四臂重训、动态分解和近邻](utility_scope/fixed_phase_tangents/coarse_spatial_readout/forecast_path_state/RESULTS.md)

## 局部参考互补的可达空间未转化为回测机制收益

当前两个数值参考场的逐帧逐块真值选权可少错约 10%，同容量局部混合和闭式线性读出均未从同位置回测取得有效收益。旧数值即使用真值选权，两个现有参考场的局部凸组合也落后于旧强递推。把自由场分解为预测分歧与本地正交分量同样未超过匹配直接头。 [离线可达空间与可部署匹配对照](utility_scope/fixed_phase_tangents/coarse_spatial_readout/local_reference_utility/RESULTS.md)

## 扩展实测有小幅同设施直接收益，跨设施仍受限

组外强锚点的三种子空回测直接头在扩展实测相对固定点少错 2.51%，相对旧扩展运动头少错 1.83%，其原件区间跨零。原实测比更强旧隐藏递推多错 12.72%。旧 Poitiers 在同一历史参考发报协议及实际掩码下复放，空回测相对固定点多错 0.65%，相对当地岭回归多错 5.68%。正负两个设施的实际帧间时钟不同。 [实测强点和旧设施](utility_scope/fixed_phase_tangents/coarse_spatial_readout/local_reference_utility/RESULTS.md)

## 真实缺测只解释部分头部敏感性

旧 Poitiers 的未匹配区域显示损失集中在视场边缘和过去缺口附近。匹配相同图像深度、流向位置、过去运动和原生预测分歧后，连续可见处也损失效用，邻近缺口的相对损失反而小 9.10 个百分点。源训练显式可见性仅比同容量干净训练少错 0.13%，完整 20 帧比冻结强直接预测多错 1.49%、比当地岭多错 6.56%。同权重的缺测插补相对等能量置换只剩不足 0.09% 的收益。旧原件复放和正反时钟位移都沿用已发行的 Native 单轨迹。 [真实掩码、匹配及强对照](utility_scope/fixed_phase_tangents/coarse_spatial_readout/observation_support_transfer/RESULTS.md)

## 恢复回测的局部有符号方向未改善实测留出

沿 Native 差场及垂直轴学习的修正，真实拟合窗少错 3.71%–4.72%。原实测和扩展实测的留出比冻结点多错 2.33% 和 0.46%，比同容量幅值对照也多错。对相同输出轴的真值解仍可大幅减小误差，留出内积下降远大于对应修正能量的变化。 [匹配结果和离线诊断](utility_scope/fixed_phase_tangents/coarse_spatial_readout/directional_support_probe/RESULTS.md)

## 同预测器方向只在新鲜支持和前四帧取得可复核收益

同源与跨源回测在整窗都无稳定差别。只改变支持截点后，实际预测前四帧在两个已开封实测队列有 0.33%–0.97% 的相对观测运动收益，整窗比较反转。三种子观测运动在扩展实测比固定强点少错 4.19%，而原实测比旧强隐藏递推多错 14.18%。复放已核实旧强隐藏点的全部 64 个原实测留出窗。 [真实结果、逐帧与复放](utility_scope/fixed_phase_tangents/coarse_spatial_readout/matched_generator_support/RESULTS.md)

## 真正强实测隐藏参照上的受控失效

128 和 384 步的七个等容量修正均落后于已发布强隐藏点。递推新鲜回测相对匹配并行差距 +0.24%，区间跨零。真实同窗交换参照确认原始头匹配半源时降 3.98%，匹配强点时退化 1.44%，错配的结果更差。失效定位在参照依赖的残差对齐，尚不能由整个时序家族不可预测解释。 [组外强点、独立复放与实际配对](utility_scope/fixed_phase_tangents/coarse_spatial_readout/hidden_fresh_support/RESULTS.md)

## 较强组外源参照缩小部分差距

在完全相同的原实测窗口上，按单工况组留一训练的参考使三折源 MSE 下降 4.11%、4.82%、10.19%。使用该参考训练的原始头比原半源训练少错 1.36%，与真正强点相比仍多错 0.06%，区间跨零。新鲜回测递推仍劣于同容量并行，不能将参考匹配收益归为隐状态动力学。 [成对试验、物理曲线与复现](utility_scope/fixed_phase_tangents/coarse_spatial_readout/hidden_near_full/RESULTS.md)

## 细尺度修正在原实测首次稳定越过最强参照

三个种子相对真正冻结强隐藏点平均减少 3.30% 物理 MSE，去窗均动态减少 1.69%。细尺度相对等容量粗分支减少 3.69%，比块内错位少错 2.73%。有符号辅助增量为 0.025%，区间跨零。首帧仍多错 8.44%；四数值面板的固定跨介质迁移失败，训练介质匹配才恢复到数值强直接附近。 [逐帧、消融与跨介质](utility_scope/fixed_phase_tangents/coarse_spatial_readout/hidden_boundary_task/RESULTS.md)

## 局部输入尺度能缓解但不能消除数值迁移损失

仅用 20 帧观测估计的局部尺度使固定实测头在四个既有数值面板相对全局尺度少错 1.67%–2.89%，但相对各自真实强点仍多错 5.98%–8.33%。再按局部尺度缩放输出相对全局版本多错 1.70%–1.99%。原实测使用局部输入的整窗改善为 2.41%。 [真实逐帧、各尺度消融及复放](utility_scope/fixed_phase_tangents/coarse_spatial_readout/hidden_local_scale/RESULTS.md)

观测速度梯度坐标内，幅值、错位和观测运动经过逐帧等能量比较后，有符号回测在实测与四个数值开发面板没有稳定优势。旧混合神经头的粗校正在四个数值面板分别增加 0.34%–0.61% 的强点物理误差。固定相同参照、训练窗及参数量后，三种子细尺度重训在四个面板都优于全尺度头，相对冻结强点有 0.09%–0.90% 改善；三个面板的原件区间高于零。实测相对冻结强点改善 2.97%，首帧仍回退 2.06%。数值上未建立相对线性细尺度读出的优势。真实同源 SimpleRes 与近容量对照已重训并复放。 [统一结果及线性归因](utility_scope/fixed_phase_tangents/coarse_spatial_readout/observed_gradient_frame/RESULTS.md)

严格纯历史锚点相同、参数相同、辅助通路关闭时，显式 Native 查询在实测三种子降低完整物理 MSE 1.04% [0.79%, 1.36%]，首帧降低 5.64%。四个数值面板整窗区间均跨零，三个 lag1 区间高于零。纯历史锚点上的两个模型仍输完整强预测系统。用同源 SimpleRes 的 2,000 步预算替代 384 步，未改变同一实际强点上独立增益的估计。 [同锚点和三种子动态指标](utility_scope/fixed_phase_tangents/coarse_spatial_readout/observed_gradient_frame/HISTORY_RESULTS.md) · [SimpleRes 预算检查](utility_scope/fixed_phase_tangents/coarse_spatial_readout/observed_gradient_frame/matched_simple_extended/budget_comparison/paired.csv)

冻结强细尺度预测后，三种子单状态整窗实际改善实测 0.43%，同容量卷积改善 0.42%，两者差的原件区间跨零。四状态首帧相对卷积在五个面板有小幅改善。首次发报在相同权重和输入下逐值一致，说明首帧差出现在重训参数而非通过先前的未来状态传递。持续提供真实前一残差的离线读出分开修正粗或细分量，可分别在各面板降低约 31%–40% 和 26%–37% 的整窗误差。只提供真实首帧或用读出自由滚动没有兑现该空间。 [真实逐帧、自由递推与离线对照](utility_scope/fixed_phase_tangents/coarse_spatial_readout/frozen_fine_temporal/RESULTS.md)

冻结既有最强点后，粗尺度去窗均模型在四个数值窗组中仍输细尺度卷积。实际粗尺度动态分量本身增加误差，说明原风险并非都来自背景修改。对齐的单轨迹阶段有符号关系相对幅值和乱序的变化小于 0.01 个百分点。递推校正在卷积校正方向之外的净效用在实测区间跨零，四个数值面板点估计均为负。 [误差分量与幅值上界](utility_scope/fixed_phase_tangents/coarse_spatial_readout/frozen_fine_temporal/COARSE_RESULTS.md) · [阶段匹配对照](utility_scope/fixed_phase_tangents/coarse_spatial_readout/frozen_fine_temporal/DENOISE_RESULTS.md)

给递推空间状态加两条显式带符号速度通道后，状态干预会改变实际输出，匹配重训仍没有整窗优势。同目标的 194 对快慢采样窗已按张量逐值核验，实测首个共同物理目标的正确时序收益在快档为 1.55%，慢档反向为 −0.45%。将主对照同预算延长到 768 步，四状态相对卷积未在任一数值面板建立独立整窗增益，实测点估计仍落后。 [速度状态](utility_scope/fixed_phase_tangents/coarse_spatial_readout/frozen_fine_temporal/OUTPUT_STATE_RESULTS.md) · [共同目标与预算](utility_scope/fixed_phase_tangents/coarse_spatial_readout/frozen_fine_temporal/BUDGET_AND_CLOCK_RESULTS.md)
