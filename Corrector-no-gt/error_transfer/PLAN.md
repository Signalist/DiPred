# 当前研究目标与运行顺序

当前任务仅为 20 帧实测速度输入到接下来的 20 帧预测。训练、选模和评分均以一个预测窗为单位。每个样本使用原 DiPred 的一条 20 帧原生轨迹和四次原生去噪，从对应实测未来速度直接学习完整残差。主指标为第 1–20 帧全场 MSE，另报四段五帧区间、窗均误差、窗内波动和四帧差分。以相同观测、训练预算和选模规则比较 No Corrector、原始 Simple、容量匹配 Simple 以及空间、逐点、逐帧三个 Patch 版本。[单窗训练与评分](single_window_residual.py)

20→20 内比较了固定有符号空间递推、逐点递推和同帧空间混合。小批量联合训练的空间递推在同域略弱于同帧对照，两个翼型档案关闭递推后误差反而稍低。全源估计的空间及逐点递推在源留出均选中零核。用同一套源窗口拟合的同帧空间对照相对宽 Simple 的翼型整窗收益为 6.77%–7.48%，同域历史结果仍不明确。保留同帧空间混合作为竞争对照。后续在等容量对照下检验条件化残差状态，重点判断当前合法驱动能否辨认前一物理帧的可传播分量，以及提供当前帧需要的新误差提案。[时序递推对照](results/single_window_transport_transfer_adam_paired.csv) · [留出选择](results/single_window_transport_tangent_selection.csv) · [宽 Simple 配对](results/single_window_transport_tangent_frame_simple_paired.csv)

## 既有多窗研究记录

### 显式场递推与 Patch 系数传播

后窗发布目标统一后，空间版相对等容量 Simple 的第 21–200 帧改善在开发、旧翼型、额外封存翼型分别为 2.354%、1.629%、1.616%。相对逐点重训，两个翼型面板都有约 4.4% 的全场优势，旧面板原生闭环历史的误差差异贡献主要收益。四帧差分仍缺少相对匹配 Simple 的稳定改善。额外封存面板第 201–400 帧相对匹配 Simple 改善 4.190%，第 401–800 帧区间跨零，较低 Re 的 6093、7656 文件退化较大。下一判别追踪这些文件的原生误差、窗口误差与相位随长时滚动的分叉，用中后段共用合法历史的一窗替换区分状态当窗失效与后续反馈失稳，再选能识别相应动态的训练机制。主比较保留旧无限幅空间版及统一目标的空间、逐点、逐帧模型。[开发和源留出](results/late_release_patch_state_42_7_paired.csv) · [旧档案](results/late_release_patch_state_external_42_7_paired.csv) · [额外封存复核](results/prospective_foil_release_paired.csv)

四帧残差趋势重表达在等预算跨窗重估对照之上没有稳定增量。较轻的门控系数模型保留窗内邻域传播，开发和历史主指标相对等容量 Simple 改善 2.281%、2.991%；外部相对原始 Simple 为 +0.034%。在外部模型实际闭环历史上，后五帧投影残差能量的 89.16% 位于现有有界提案的可达范围之外。当前进行显式系数解除限幅的空间与逐帧匹配实验，保持隐通道有界。外部档案现在也用于定位该表示失效，后续同档案复用按开发性质记录。[两种子跨窗干预](results/rebased_patch_state_42_7_same_history_paired.csv) · [外部门控结果](results/frozen_gated_patch_external_42_7_across_re_paired.csv) · [表示范围](results/gated_patch_envelope_42_7_summary.csv)

移动系数版本在开发、冻结历史测试、外部档案的主指标相对匹配 Simple 改善 2.599%、1.758%、1.883%，相对逐帧重训改善 1.358%、2.644%、4.352%。外部把位移施于创新的强对照更好。继续区分窗内真实状态传递与跨窗反馈。下一项使用同一公共基底和完整残差，从上一窗最后几帧估计低维速度异常及变化，相对新窗原生预测重新表达。对照每窗重估、相同权重清空和同预算重新训练。先在隔离源文件判断传播状态是否提供直接动态改进，再冻结进行复核。[历史](results/frozen_moving_patch_42_7_paired.csv) · [外部](results/frozen_moving_patch_external_42_7_across_re_paired.csv)

主比较采用冻结 DiPred、原结构三层 Simple 和学习完整误差的 Proposed。已发布双均值方法保留作额外竞争者。开发阈值 1% 与 5% 都按同信息、同容量、同训练预算的 Simple 计算。源 Re 10142、16534、21647 用于窗口闭环选模，其余七个源 Re 用于本轮拟合，已有开发、历史与外部结果沿用既有使用史。当前依次检验旧残差能否真实传播到邻点、给定固定公共或初始化条件基底能否预测并传递系数、完整闭环是否有独立净收益。只有固定基底成为实测瓶颈才推进逐帧基底演化。部署每窗单轨迹。[直接场递推](results/signed_field_42_paired.csv) · [固定基底的系数空间递推](results/patch_coefficients_42_paired.csv)

### 后窗符号的历史复核与下一项判别

冻结已发布双均值模型及首窗符号对照后，两个种子在历史第 21–200 帧的动态符号收益为 1.68%、2.57%。按文件合并为 2.13%，描述性 95% 区间 [1.51%, 3.88%]，两个种子各有 12/12 个文件改善。约 1.92 个百分点来自整个评价期的平均误差场，0.27 个百分点来自窗均值演化，窗内波动贡献为 −0.05 个百分点。因此正式发布保留 3,042 参数模型，每窗刷新来自当前单轨迹的两个时间均值差。[冻结清单](results/contrast_evolution_historical_freeze.json) · [历史配对结果](results/contrast_evolution_historical_paired.csv)

本轮对初始 20 帧的完整有序编码在原起点比相同空间帧的无序读出改善 0.08%，额外起点为 0.07%。输入条件精度的四段联合求解也未胜过对应的局部估计。全局共享精度版本在开发集相对 Simple 改善 12.11%，其中相对同容量、同预算的直接读出只改善 0.07%。在仅发布直接估计的两模型间，监督相邻段的真实变化，相对以同段真实水平作辅助标签，为 -0.20%。上述实验结束本轮扩展，正式比较仍以原始公平匹配的 Simple 为分母。[初始顺序配对](results/prefix_state_closed_dev_paired.csv) · [固定精度对照](results/error_chain_constant_paired.csv) · [辅助标签对照](results/error_chain_auxiliary_paired.csv)

### 单轨迹去噪表征的验证

同容量的末两步隐层与最终速度读出完成了相同的共同训练和三窗闭环更新。隐层版对 Simple 的开发主指标改善 12.22%，其中对最终速度读出的独立改善为 +0.62%，对只发布新增修正窗均值的干预版本为 +0.16%。源数据中能拟合少量相邻五帧残差变化，开发窗内的变化解释率仍低于零。3,042 参数的末步速度消息相对 Simple 为 +9.46%，相比同容量只用末步更新均值为 -0.39%。现有结果支持结束这两类末步读出的扩展。正式比较保留已验证的双时间均值模型及同预算 Simple。[隐层的实际闭环配对](results/decoder_residual_closed_dev_paired.csv) · [同 Simple 容量的消息对照](results/decoder_stage_message_dev_paired.csv)

### 前段位移的传递与外部翼型复核

后半窗同期真值可拟合有效位移，前十帧训练的位移趋势则使后半窗误差增加 4.82%、4.06%。跨窗边界时，离线用实测父窗误差估得的位移，经空间对应修正后仍落后同自由度加法场。停止用这组局部形变直接构造部署状态。[前段到后段](results/deformation_continuity_summary.csv) · [跨窗边界](results/deformation_boundary_summary.csv)

已冻结的双时间均值模型在 16 个旧档案外部翼型文件上，相对公平匹配 Simple 的第 21–200 帧 MSE 下降 71.23%，第 1–960 帧为 50.29%。逐窗更新符号相对固定首窗符号的重训对照，在主区间改善 9.35%，在完全相同的到达历史上改善 1.65%。保留 3,042 参数的正式发布方案。外部档案沿用已有匹配采样记录，此轮没有使用其速度训练或选权重。历史校准器仅作额外竞争对照。[逐窗重放](results/simple_res_external_long_summary.csv) · [同历史干预](results/simple_res_external_long_same_history_summary.csv)

### 符号更新的空间贡献和较长的反馈梯度

只冻结下游的符号更新使开发全场第 21–200 帧 MSE 增加约 1.8%、1.3%。一次下游干预在六窗后仍能测得，作用主要留在下游，能量集中在窗均值。有符号邻域和仅用幅值的同容量控制比，本次开发额外收益为 +0.03%。同六窗前向预算下，完整反传相对在第三窗截断的开发收益为 +0.44%，在额外起点为 +0.70%。比较原始公平匹配 Simple 继续采用正式协议，追加训练方案单独记录。[区域与持续效应](results/spatial_contrast_pulse_summary.csv) · [邻域独立作用](results/spatial_contrast_dev_paired.csv) · [长梯度对照](results/six_window_feedback_dev_paired.csv)

### 相位表示与后窗误差

同历史真值拟合显示，允许相位变化比只改变幅值多解释约 4.7 个百分点的全场 MSE。相位系数从前段实测外推到后段、或从上一窗实测误差转移到下一窗，均未给出稳定正收益。实际闭环的相位读出相对同容量幅值对照的开发主指标收益为 +0.44%，额外开发起点为 +0.47%；同权重关闭相位项的降幅为 +0.10%。这一分支完成有无显式相位、是否保留状态与两档容量的比较。正式的三组仍使用已经复核的原始容量与匹配预算。[同历史可表达的收益](results/residual_quadrature_oracle_summary.csv) · [实际发布配对](results/residual_quadrature_closed_dev_paired.csv)

粗空间相位版相对同预算 Simple 在开发主指标改善 +10.16%，相对同容量幅值组为 -0.31%，额外起点为 -0.38%。以实测前窗误差建立的空间相位状态能改善下一窗，但从已发布修正估计同一状态时收益消失。冻结正式双时间均值方案，结束对这里的固定方向和门控加深。[闭环对照](results/spatial_fourier_feedback_dev_paired.csv) · [状态输入对照](results/spatial_fourier_state_summary.csv)

已用完整 20 帧训练父窗反推，在宽度 12、24 相对直接残差的同历史收益为 -0.053%、-0.134%。在宽度 24 条件状态组，实际原生误差的窗交界五帧变化 MSE 降幅为 -0.921%、-1.240%。实测父窗末两段的残差变化在下一窗的波动中仍有可测的独立信息。结束当前完整场反推的扩展，保留正式的单轨迹发布权重。[等容量对照](results/parent_error_state_paired.csv) · [同历史真值分段对照](results/parent_error_state_signal_summary.csv)

连续物理帧编码相对反转前窗的收益，在 8,762 和 30,482 参数档分别为 +0.015%、+0.083%。四帧间隔的可学习空间邻域相对同帧对照为 +0.061%，将已学习的邻域方向反转或用均匀权重时误差略低。结束这些具体读出的扩展。[帧序配对](results/boundary_time_corrector_paired.csv) · [邻域配对](results/neighbor_frame_corrector_paired.csv)

完全相同历史上的实测误差求解显示，允许两分量旋转完整修正，比只调幅多解释约 3.6 个基准 MSE 百分点。实际闭环中，在匹配 Simple 的六窗续训预算下，逐五帧旋转相对 Simple 改善 10.11%，但相对等容量幅值对照为 −0.59%，相对整窗角度为 −0.002%。直接用实测速度监督正交投影后，仍未观察到相对幅值的独立收益。[离线可表达收益](results/vector_contrast_probe_summary.csv) · [闭环配对](results/vector_rotation_corrector_dev_paired.csv) · [正交投影诊断](results/vector_direction_estimator_summary.csv)

单次四阶段读出在较宽组相对终态的同历史 MSE 改善 +0.151%，相对打乱阶段约 +0.143%。相对终态的四帧有符号变化 MSE 增加 0.113%。结束这一粗网格阶段特征分支。[四阶段配对](results/joint_stage_readout_paired.csv)

去掉显式帧间交互的完整结构在两个种子上完成同信息、同容量的自主复核，相对 Simple 的主指标合并改善 2.37%，种子 42、7 分别为 2.27%、2.47%。同结构的直接绝对速度预测在种子 42 上比残差读出 MSE 高约 1.01%，文件区间含零。四帧物理增量的有序历史读出没有超过只用当窗的对照。保留均已核验的正式双时间均值部署与完整结构开发参照。[两种子复核](results/matched_full_comparison_independent_replication_paired.csv) · [输出参数化对照](results/matched_full_comparison_absolute_control_paired.csv)

窗界有符号监督已完成匹配验证。相对同结构的端点损失，主指标降低 0.020%，窗界残差变化误差降低 0.0063%。暂停扩展该损失。后续帧间研究以独立匹配的完整结构为参照，优先检验旧状态经当前原生场重新对齐后能否提供可预测的残差方向。[训练入口](boundary_supervision.py) · [配对结果](results/boundary_supervision_paired.csv)

上一窗两段实测速度差的误差，在双种子完整模型的共同历史上可降低剩余全场 MSE 2.11%、2.35%。同轨迹实测状态相对同文件错起点状态的优势为 5.34 个参照 MSE 百分点。合成扰动恢复学会了恢复源扰动，部署可用状态的方向余弦只有 0.031、0.047，换错起点几乎不影响真实预测表现。暂停当前扰动表征。后续优先检验当前单轨迹能否辨认对下一窗有实际贡献的低维方向，不再以恢复整张过去误差场作为成功条件。[两种子状态检验](results/parent_innovation_denoising_paired.csv)

源集按下一窗实测残差选择的六个上一窗误差方向，在开发集弱于等秩实测能量方向。两窗解码图的同容量恢复器没有跑赢仅用当窗图，按初始观测尺度归一化也未恢复最高 Re 的正确符号。结束这条低维状态反推分支。实际闭环继续保留已复核的完整残差结构作为研究参照，重点检验对部署历史的有符号干预能否带来跨工况的增益。[方向选择和特征对照](results/parent_direction_readout_paired.csv) · [初始观测归一化](results/parent_direction_normalized_paired.csv)

完整修正相对 Simple 的均值变化与窗内时间变化在闭环中有 2.46 个 Simple MSE 百分点的配对交互。单窗干预保留相同均值时，正确的时间变化对下一窗有 1.29% 的独立作用。保持结构不变的真实时序梯度续训与普通全梯度差仅 0.003%，暂停该梯度投影。优先在同容量网络内显式学习窗均值与帧内变化的条件关系，用时间反序与取消条件信息的独立闭环对照辨认作用。[闭环因子干预](results/matched_temporal_credit_factorial.csv) · [一次干预](results/matched_temporal_credit_pulse_paired.csv)

匹配潜在交换读出已完成。双向交换对等容量无交换的开发主指标差为 +0.00075%，相同到达历史上移除消息只改变当窗物理 MSE +0.000166%。结束这一额外潜在读出。后续重点改到完整残差输出的直接协调，并保留等预算 Simple 与时间顺序干预作为参照。[闭环配对](results/conditional_window_corrector_paired.csv) · [同历史诊断](results/conditional_window_corrector_exchange_summary.csv)

直接作用于发布速度残差的分支已用相同预算验证。直接耦合相对原结构续训差为 +0.073%，相对等容量无交换差为 -0.0153%。暂停新增耦合读出。下一项检验让训练接触来自自身修正的时序受控历史时，能否通过真实未来速度监督增强后窗的独立修正。推理仍以实际单轨迹输入进行完整发布。[发布残差配对](results/output_residual_coordination_paired.csv) · [物理输出干预](results/output_residual_coordination_interventions.csv)

保持架构的时序历史增强已完成低幅度与源集能量校准对照。校准剂量的顺序训练相对同预算普通续训差为 -0.0055%，条件扰动本身的误差响应也很小。暂停对自身完整修正波形继续调幅。下一项优先检验具备已验证后窗影响的实际新增纠正方向，而非将所有自身波形等同为有效干预。[源集剂量](results/history_perturbation_training_source_calibration.json) · [自主配对](results/history_perturbation_calibrated_paired.csv) · [同历史条件响应](results/history_perturbation_calibrated_probe_interaction.csv)

用完整模型与 Simple 同历史的时序修正差直接扰动源训练，已在等能量反序及自身波形对照下通过。自然滚动相对普通续训仅下降 0.0224% MSE。共享到达历史上，差波形训练对原序扰动引起的额外误差，相对反序训练减少 0.00226 个参照 MSE 百分点，12 个开发文件均改善。下一项直接给同一时刻的成对扰动历史提供共同真实速度监督，检验成对训练能否放大这个已测到的响应差并转移到自然闭环。[自主配对](results/contrast_history_training_paired.csv) · [扰动的额外误差配对](results/contrast_history_training_probe_interaction.csv)

同一实际未来的正负历史配对续训已完成。提高原序响应权重相对普通配对改变受控半差能量 +0.11395 个参照 MSE 百分点，自然闭环相对同预算完整模型差为 +0.0300%。暂停继续加权或扩大这一历史扰动训练。下一项将源文件相邻起点的两条自然滚动合成训练对，监督它们不同的真实未来速度之差，并用同文件远起点配对控制效果，检验真实相位差能否提供更有效的学习信号。[同历史成对分解](results/paired_history_training_pair_delta.csv) · [自然滚动](results/paired_history_training_paired.csv)

真实相邻起点差与同文件远距差已在相同四条源轨迹上完成。开发自然滚动相对同预算完整续训为 +0.0223%，相对远距组为 +0.0688%。开发四帧真实相位差相对普通续训改善 +0.0504%。源训练重放和开发真差得分的变化量都很小。暂停继续调整相邻起点辅助项的权重，后续改变误差表征，沿用同容量、单轨迹及公平匹配 Simple 的自主闭环比较。[闭环配对](results/origin_pair_training_paired.csv) · [真实相位配对](results/origin_pair_training_phase_paired.csv)

通过完整正交时间坐标把帧间变化直接放进残差网络。连续分组对匹配 Simple 的主指标改善 +2.157%，对逐帧多读出为 +0.013%，对交错分组为 -0.006%。物理顺序的闭环配对区间跨零。暂停继续切分固定时间坐标，保留原完整残差的两种子复现。[闭环配对](results/multiscale_residual_paired.csv) · [固定历史分尺度结果](results/multiscale_residual_scales_paired.csv)

逐格点分数帧对齐相对匹配 Simple 的主指标为 +2.156%，相对同容量局部时间差分为 -0.00015%，相对逐帧调制为 -0.028%。开发离线局部位移拟合相对零位移的物理误差变化为 +1.091%，已训练模型在单窗干预后的下一窗口相对零位移变化为 +0.0001%。在相同自由度的实测真值拟合中，逐帧通道可解释更多剩余误差。结束这项固定空间索引上的时间位移分支，保留原完整残差的两种子结果作为精度参照。[闭环配对](results/adaptive_frame_alignment_paired.csv) · [下一窗因果对照](results/adaptive_frame_alignment_probe_paired.csv) · [离线位移拟合](results/adaptive_frame_alignment_oracle_paired.csv)

等能量局部干预在两种子复现了第 17–32 列的晚段波形放大，实际源训练联合读出相对完整残差闭环为 -0.450%。实测固定波形后只重选位置和半窗，下一窗可改善 +0.734%；同时重选位置、时段和波形且继续采用读出器的符号，可改善 +1.882%。停止部署这个标量读出。分离局部候选的有益位置、时段与波形选择，优先让训练测量能否识别下一窗的误差承接区域，再决定是否扩展有符号修正。[空间和时间响应](results/local_pulse_credit_late_early_paired.csv) · [因子干预](results/local_pulse_credit_42_factorial_paired.csv) · [自主闭环](results/local_pulse_credit_natural_paired.csv)

窗口内成对排序提高了实测收益的一致率。自主闭环相对同容量绝对回归为 -0.155%、-0.207%，局部邻接的排序一致率与打乱对照接近。只用实测撤销有害的已选修正，两开发种子的下一窗改善为 +0.337%、+0.510%。停止扩展固定局部扰动的排序和拒绝机制，保留向量化实现与跨窗响应测量。原完整残差仍是两种子验证的精度参照。[排位核验](results/local_pulse_ranking_pair_concordance.csv) · [实际闭环](results/local_pulse_ranking_natural_paired.csv) · [撤销诊断](results/local_pulse_ranking_acceptance_paired.csv)

比较连续位置和同自由度的数值修正。只拟合当窗时，形变加幅值在保留帧网格的同窗相对数值加法改善 +7.456%、+7.861%，在下一窗改善 +3.561%、+2.957%。联合拟合真实下一窗后，位置组在第三窗相对数值组为 -4.341%、-4.147%。实际自主滚动中，形变相对匹配 Simple 为 +2.229%，相对等容量加法为 +0.045%，相对共用位置为 -0.008%。暂停扩展这组形变参数化，保留联合数值拟合对后窗的可表达性结果。[连续可表达性](results/closure_deformation_paired.csv) · [实际闭环](results/closure_deformation_learned_paired.csv) · [同历史位移](results/closure_deformation_learned_probe_paired.csv)

在完整数值支路中把当窗与后窗梯度分开，前向完全匹配，并复用同预算 Simple 的主对照。只收后窗梯度的自主闭环相对 Simple 为 +2.201%，相对当窗监督为 +0.044%，相对帧序反转后窗梯度为 -0.022%。同一组已训练权重上，改变该支路的真实时间排列后，下一窗相对原序的配对结果为 -0.0416%（以原序的改善为正）。结束这组梯度分流的扩展，保留开发文件的前后梯度分布及已双种子验证的完整残差基线。[闭环配对](results/downstream_residual_paired.csv) · [真实梯度分布](results/downstream_residual_gradient_summary.csv) · [脉冲干预](results/downstream_residual_probe_paired.csv)

同一物理事件对齐跨窗接缝和窗内增量，在同预算自主滚动上相对 Simple 为 +2.400%、相对普通完整续训为 +0.087%、相对反序为 +0.080%。4 帧和 10 帧的真实接缝增量相对普通续训为 +0.066%、+0.062%。暂停继续扩展这一边界相位辅助项，保留完整残差的双种子结果为精度参照。[闭环配对](results/boundary_phase_training_paired.csv) · [真实跨相位变化](results/boundary_phase_training_phase_paired.csv)

直接读取更早的一窗已发布速度，在主指标上相对同预算匹配 Simple 改善 +2.183%，相对近期同容量对照为 −0.014%，相对同一批旧帧乱序重训为 +0.011%。同权重单窗干预后，下一窗相对乱序的改善为 +0.0002%，相对替换为近期历史为 −0.003%。结束这组直接读取旧速度的验证，保留各臂的可恢复权重和逐窗干预结果。[自主闭环](results/delayed_history_paired.csv) · [后窗实算](results/delayed_history_42_probe_paired.csv)

用完整的逐帧估计和学习的有符号边差分共同重建速度残差，相邻连接相对同预算 Simple 改善 +2.204%，相对同参数的逐帧独立为 −0.003%，相对长距离交错为 +0.033%。去掉边差分后，当窗相邻帧速度变化误差略低，下一窗整体误差差值仍在配对波动内。保留完整检查点，结束该固定时间图上的残差重建分支。[自主闭环配对](results/temporal_difference_release_paired.csv) · [下一窗原生采样干预](results/temporal_difference_release_42_probe_paired.csv)

局部移除当窗与后窗的梯度冲突，主指标相对公平匹配 Simple 为 +2.155%，相对普通全梯度对照为 −0.00016%。同幅值的离线实测方向干预，两个底座的下一窗 MSE 降低 16.49%、18.44%，反转整条时间方向则增加 11.37%、11.28%，在 2×2 空间格平均后仍有明显收益。保留对可改进范围的核验，结束冲突投影。下一项区分能否从合法输入学出实际有益的方向，并以真实的下一窗监督、等幅值逐帧读出和等幅值反序对照检验。[自主闭环](results/future_gradient_conflicts_paired.csv) · [两种子实测方向之一](results/future_gradient_conflicts_42_probe_paired.csv) · [另一底座的实测方向](results/future_gradient_conflicts_7_probe_paired.csv)

固定增量幅值为前缀波动 3% 后，直接用后续窗实测速度训练完整模型，相对匹配 Simple 的主指标为 +2.214%，相对同容量当窗组为 +0.022%，相对倒序组为 +0.024%。经过实际重算，学得方向相对置零在源和开发的下一窗收益为 −0.074%、−0.031%。同幅值的实测下降方向仍有约 15% 的离线空间。冻结后窗模型的小样本隔离拟合在四个源起点的下一窗改善 +12.00%，同四文件的其他起点为 −0.64%。后续检验应区分对单个起点的拟合能力和合法观测对跨起点方向的辨识能力。[闭环比较](results/fixed_norm_future_residual_paired.csv) · [开发的真实下一窗干预](results/fixed_norm_future_residual_42_dev_ordered_probe_paired.csv) · [源拟合与迁移](results/fixed_norm_future_residual_42_isolated_fit_metrics.csv)

将后窗误差与传播导数分开互换。开发两个底座中，保留本起点的误差，换成同文件 400 帧外的响应，仍改善下一窗 +15.46%、+17.12%；保留本起点响应、换误差则为 −42.34%、−41.02%。用可见速度或同次最终解码隐层直接训练未来误差后，开发误差差分约有 0.9% 的解释增益，实际经本轨迹导数回放的方向余弦为负。转向能辨认当前物理状态及未来误差符号的表征，避免继续扩大这组传播或简单后窗误差读出的试验。[误差与导数互换](results/feedback_factor_swap_paired.csv) · [可见输入误差读出](results/child_error_forecast_probe_intervention_paired.csv)

直接用等幅正反真实后窗差学习有符号方向，拟合源、留出源和开发的下一窗降幅为 +0.475%、+0.179%、−0.216%。开发相对普通 MSE 训练改善 +0.968%，真实有利方向与预测方向的余弦仍接近零。本轮完成了信号与符号损失的强对照；后续改变用于辨识起点误差的物理输入表征，减少对同一方向读出的损失调整。[真实下一窗配对](results/signed_child_response_paired.csv) · [角度与幅值](results/signed_child_response_geometry.csv)

直接从单条预报轨迹估计局部平移及其无法解释的有符号变化。自主闭环在主区间相对匹配 Simple 改善 +2.205%，相对同容量速度梯度组 +0.022%，相对同组几何特征乱序重训 +0.0010%。将同样的特征用在固定幅值、真实后续窗反事实训练时，开发相对无改动发布为 −0.104%，相对速度梯度和乱序变化均在 0.01% 之内。局部对齐读出完成整体与方向两种筛查，后续改变观测信息来源，不继续调整这组几何特征的时滞或尺寸。[闭环配对](results/transport_split_corrector_paired.csv) · [真实后窗方向](results/transport_direction_probe_paired.csv)

在同更新、同文件及物理提前量的抽样下，将源文件可用物理起点从 4 个扩至 24 个。同文件未重叠的后段，密集组下一窗 MSE 相对稀疏组降低 +0.398%；换到开发工况，同历史下一窗相对稀疏仅 +0.035%，自主第 21–200 帧为 −0.207%。时间段内分散起点有助于局部迁移，本次覆盖扩展没有带来开发闭环增益。保留同结构三组和不重叠的时间划分。[同历史时间及工况留出](results/phase_coverage_response_paired.csv) · [自主闭环](results/phase_coverage_response_42_rollout_paired.csv)

在七个源 Re 的同一样本抽取下，提高难工况的有符号下一窗损失权重。真实 Re 分组相对均匀训练的自主主指标改善 +0.023%，相对保留同样组大小但打乱文件分组改善 +0.056%，区间均跨零；开发同历史干预相对均匀为 +0.017%。源工况分组本身没有解决跨出训练 Re 范围的方向迁移，保留可恢复的三组权重。后续应改变使状态可比的输入或输出坐标，继续用现有直接和有符号响应对照检验。[同历史介入](results/regime_balanced_response_paired.csv) · [自主闭环](results/regime_balanced_response_42_rollout_paired.csv)

用同一次主干速度累积局部传播距离，再从对应历史帧读取时间特征。局部相对全场平均时钟、固定帧距、错配局部时钟的自主主指标变化为 −0.0072%、−0.0024%、−0.0058%。长距离实际平均回溯在三个开发 Re 上为 10.80、9.57、5.06 帧，同模型内替换为固定帧距后，局部组的下一窗优势为 +0.0044%。继续检验误差的有符号条件信息，暂时结束这组局部累计速度坐标。[自主评分](results/local_travel_time_paired.csv) · [实际下一窗](results/local_travel_time_42_probe_paired.csv)

从源实测速度预训练物理块的先后与时间间隔，再将冻结的空间关系特征用于完整残差。开发实际预测窗交界处的先后准确率为 96.46%，块内重排对照为 63.13%。按相同 240 步，原序组自主主区间相对匹配 Simple 为 +2.080%，相对块内重排和随机标签为 −0.101%、−0.103%。第 2、5、9 窗同历史下一窗相对反转关系符号为 +0.090%，相对置零关系特征为 +0.108%。该训练确认时序信号在原生预报窗口可识别，并观察到小幅单窗传递效应，尚无整体自主增益。本轮暂停继续调整同一帧序分类任务。[等预算闭环](results/phase_relation_encoder_fixed_paired.csv) · [帧序诊断](results/phase_relation_encoder_42_phase_native.csv.gz) · [下一窗干预](results/phase_relation_encoder_42_probe_paired.csv)

物理缺帧重建器在开发实测场上超过共享参考值 52.69%–68.06%，但用其在实际单轨迹上的重建差作有符号修正时，下一窗相对不改动发布为 −0.021%，相对排序重训为 +0.081%，两个区间均跨零。等幅实测残差方向在同样的下一窗重放中改善 +1.529%。暂时结束把物理重建误差直接当作修正方向的试验，之后的可观测性筛选应使用真实剩余误差和实际后窗收益，而非以实测缺帧精度筛选。[重建和回放](results/masked_time_innovation_42_paired.csv) · [方向余弦](results/masked_time_innovation_42_geometry_summary.csv)

在近八帧速度增量决定的局部坐标中学习完整残差，主指标相对匹配 Simple 为 +2.215%，相对空间错配、局部各向同性和整窗固定坐标分别为 −0.0027%、−0.0068%、−0.0083%。同历史重算下一窗时，逐帧矩阵相对整窗固定改善 +0.0049%，区间跨零。三个开发 Re 均在训练 Re 范围外，本轮换用局部二阶矩坐标没有解决这种迁移。保留已复现的完整残差模型及本轮四个可恢复对照。[自主闭环](results/temporal_covariance_coordinates_paired.csv) · [实际后一窗](results/temporal_covariance_coordinates_42_probe_paired.csv)

全窗有符号帧差读出在相同 640 步日程下从头训练。两种子相对匹配 Simple 的自主主指标分别改善 +2.976%、+2.431%，合并 +2.703%。相对同容量逐帧读出合并 +0.328%，相对去掉相对帧序的全窗读出 +0.032%，两区间均跨零。同历史重算时相对均匀混合的下一窗优势为 +0.106%、+0.047%，区间也均跨零。保留有序与无相对帧序的全窗结果，暂停继续调整这组权重与位置编码。下一类实验应检验近似整窗平均能否携带的状态范围，以及哪些真实后窗误差需要超出这种聚合的输入。[双种子闭环](results/temporal_difference_attention_paired.csv) · [均匀混合干预](results/temporal_difference_attention_42_probe_paired.csv)

用 25% 实测静止圆柱样本补充低 Re 及较强波动，主干、物理采样间隔及六窗训练预算相同。完整圆柱监督使翼型主指标 MSE 相对纯翼型有序续训增加 1.571%，也使有序相对逐帧的优势减少 0.922 个纯翼型 Simple MSE 百分点。只监督圆柱窗内变化并匹配输出梯度范数，恢复 1.084 个百分点，MSE 相对纯翼型续训仍高 0.763%，相对同训练 Simple 降低 2.955%。计划暂不扩大同一圆柱混合比例或再调该损失权重。保留源清单、各组完整和发布检查点及逐 Re 评分。[全速度混合对照](results/mixed_wake_supervision_42_paired.csv) · [时变监督对照](results/mixed_wake_dynamics_42_paired.csv)

同类翼型档案未发现明确与评测文件隔离的新训练角色。改用原翼型训练源，同批按两个真实 Re 计算窗内误差梯度；冲突时投影并匹配其合成范数，窗口均值仍按原梯度学习。真实与打散分组的冲突频率为 39.38% 和 40.63%。真实分组有序模型相对普通续训的主指标 MSE 增加 0.035%，相对同监督 Simple 降低 3.090%，普通续训对应降幅为 3.150%。暂停按相同 Re 分组投影的调参。[自主闭环与差中差](results/regime_temporal_gradients_42_paired.csv)

训练轻量提前头，把上窗保存的四个五帧预测与本窗单次原生预测按物理时间相减。正确对齐组相对匹配 Simple 的主指标降幅为 2.190%，相对倒序和整窗均值分别为 −0.00058%、−0.00019%，后窗实算也没有显示对齐收益。提前预测的波动与实测有符号误差变化余弦为 0.0240，完整预报差的 0.1577 主要来自当前原生场。暂停同一提前预测读出的调参。[闭环配对](results/learned_forecast_revision_paired.csv) · [预测技能及符号贡献](results/learned_forecast_revision_42_preview_summary.csv)

在最终发布速度上拟合保序时间重采样，两个底座的留出时空点 MSE 平均降低 2.052%，保持窗均值与波动能量后降低 1.474%，实际下一窗改善 0.083% [−0.177%, +0.229%]。等预算学习版相对匹配 Simple 改善 2.208%，相对时间差分、平滑和调幅均在 0.012% 以内。实际预测位移 RMS 为 0.047 帧，真实拟合为 1.016 帧，方向余弦 0.027。把拟合位移缩至同幅后，当窗比已学位移多改善约 0.106%，后窗收益仍落在波动内。暂停继续调整同一校时参数化。[离线门控](results/monotone_time_warp_paired.csv) · [闭环学习](results/output_time_registration_fixed_paired.csv) · [同幅下一窗重放](results/output_time_registration_42_probe_paired.csv)

直接监督当窗实测误差的局部时间方向，闭环相对匹配 Simple 改善 2.228%，相对同结构普通场监督为 −0.0063%。当窗实测投影的离线发布使当窗 MSE 降低 0.796%，实际下一窗增加 1.055%。等幅度改用实际下一窗部分测点的导数选向，留出的下一窗测点改善 7.905%。用源文件实际后窗导数训练轻量读出后，标签 MSE 在拟合源改善 5.071%，在留出源 Re 与开发分别恶化 2.996%、5.610%。同历史后窗相对当窗监督改善 0.357%，相对零方向改善 0.169% 且区间跨零。保留这类相位方向对于后窗的可表达性证据，后续测试应优先解决可观测输入中的后窗误差辨识与跨 Re 迁移。[同结构闭环](results/phase_residual_supervision_fixed_paired.csv) · [离线次窗方向](results/phase_child_direction_42_paired.csv) · [实际重放](results/phase_child_observer_42_paired.csv)

按真实后窗收益在学习型全窗方向之间排序，开发后窗的离线全选在留出测点改善 1.293%。可部署输入排序在源拟合 Re 的留出测点改善 0.834%，留出源 Re 为 +0.036%，开发为 −0.109%。同一批候选只纠正符号、只换方向读出、只撤销有害发布时，开发留出点相对清零分别改善 0.911%、0.740%、0.473%。[排序与留出结果](results/phase_candidate_ranking_42_paired.csv) · [分因素验证](results/phase_candidate_ranking_42_factorial_paired.csv)

直接学习同幅正负发布的后窗效应后，解码特征对源拟合 Re 的符号有 91.89% 幅值加权同向率，但对源留出 Re 为 44.41%，开发为 53.48%，均未超出等容量最终速度组。开发只换符号相对清零增加 0.071% MSE，相对最终速度差为 −0.012%，相对同文件错起点解码特征改善 0.014%。当前固定候选读出停止扩展。下一轮改变完整残差的训练分布，先检验横向空间反射后，冻结主干自身的变化和实际有符号残差变化各有多少，再决定是否用真实反射后的单轨迹历史做同预算闭环训练。[留出符号技能](results/phase_decoder_sign_skills_summary.csv) · [同历史效果](results/phase_decoder_sign_pooled.csv)

直接横向反射让冻结主干在开发同历史的 MSE 增加 16.853%。训练中使用一半反射物理序列，同训练末步有序模型在反射开发降低 31.600%，原坐标主指标增加 1.098%，单帧及四帧差分仍未改善。逐帧和 Simple 的原坐标末步误差也分别增加 2.183%、3.456%。三个架构的开发选模均回到初始权重。停止扩大直接反射训练。若要检验反射先验能否迁移，优先保持主干使用原生坐标，仅在 Corrector 内变换已生成的速度和残差表达，以分辨空间等变性与反射引起的主干分布偏移。[冻结主干反射诊断](results/transverse_reflection_42_summary.csv) · [固定步数自主闭环](results/reflected_residual_training_42_fixed_paired.csv)

主干保持原生坐标时，等容量的物理反射有序读出相对匹配 Simple 改善 2.212%，相对单视图有序组及物理反射逐帧组只改善 0.055%、0.005%，区间跨零。同幅还原后一窗未出现独立的物理反射收益。把等变投影施加于完整速度读出，固定原窗均值和波动 RMS 时，当窗四帧差分误差降低 0.146%，下一窗改善 0.019% 且区间跨零。结束空间反射约束的扩展。后续用实际跨窗误差检验不同尺度间的有符号响应，优先寻找在源留出 Re 和开发中都能从合法输入重现的完整残差预测目标。[同容量自主闭环](results/reflection_residual_readout_42_paired.csv) · [新增读出同幅干预](results/reflection_residual_readout_42_probe_paired.csv) · [完整校正同幅投影](results/reflection_residual_projection_42_paired.csv)

## 主要对照与投入门槛

正式比较 No Corrector、Simple Res Corrector 和 Proposed Corrector。唯一主分母是公平匹配的 Simple Res Corrector。原始实现为三层 3D 卷积的 `SimpleCorrector`，同时读入最近 20 帧历史与原生单轨迹预测，直接学习物理速度残差，输出以固定系数 1 加回。其时间卷积已能读取相邻帧。新机制需要证明超出这一能力的独立作用。[原始实现](../../research/corrector_simple_baseline/model.py) · [训练协议](../../results/corrector_simple_baseline/PROTOCOL.md)

- 从原始 3,042 参数的 Simple-2000 出发。首次对照只改变是否监督相邻帧残差变化，两组共享原始输入、架构、初始化、训练样本及抽样顺序、优化器、更新数和开发选模机会。若后续采用新容量或自主历史训练，同时训练同容量、同预算的 Simple，对照其各自实际轨迹。
- 第 21–200 帧自主预测的物理 MSE 是主要指标。三个模型均只用初始 20 帧真实观测，按自身预测反馈；逐 Re、首窗、末段和 400 帧一起报告。主要改善率为 `100 × (MSE_simple − MSE_proposed) / MSE_simple`。
- 相对匹配 Simple 的改善持续低于 1% 时，做有限重复和必要的训练检查后结束该具体分支。1%–5% 优先做能区分机制的验证，约 5% 或以上且跨工况重复时再扩大验证。历史 Strong 是额外竞争方法。Proposed 的训练与推理均独立于 Strong，使用直接实测速度监督，推理仅用单轨迹内可获得的信息。
- 从前期工作保留两个值得在 Simple 自身轨迹重新测量的现象：中段与下游相邻帧的有符号误差、实测邻帧与已发布邻帧的差别。原有在 Strong 历史上测得的幅度单独记录。

已完成第一组三方自主比较。相邻帧残差变化监督在 seed 42 的主指标上较 Simple 改善 0.110%，其中窗内波动贡献 0.018 个百分点。原单窗训练的 Simple 在自主主指标上落后 No Corrector。随后已完成同等预算的自主历史训练和两个种子的 400 帧复验。匹配 Simple 主指标为 0.00037034、0.00037060。差分监督和帧间门控记忆均未给出可重复的 1% 增益；实测增量的净收益主要集中在高 Re，整体时间偏移不能恢复它。停止这三项具体分支的微调。已完成物理帧空间对应的训练筛选。主要候选固定为同格读取两个时间均值的模型 `pool_fixed`，相同 3,042 参数、同一初始轨迹，两个权重种子均保留。模型的每帧门控读取最近历史及当窗原生预测。物理帧错位 4 和 20 对应两个源序列，比较同格、学习位移、逐帧输入及各自的时间均值。[自主三组结果](results/simple_res_dynamics_summary.csv) · [实际帧间贡献](results/simple_res_window_changes_summary.csv) · [正式结果](results/simple_res_comparison_summary.csv)

### 双时间均值候选的预定复核

三个正式方法为 No Corrector、同预算 Simple、`pool_fixed`。固定采用 42 和 7 两个种子，480 步后从各自末步再等预算训练 480 步；各臂从相同的六次开发检查选取主指标最好的权重。归因对照包括仅发布窗均值消息的 `pool_fixed_mean`、把两个均值合并为共同参照的 `pool_shared`，以及同样保留两者差值大小的 `pool_magnitude`。数据均来自同次冻结 DiPred 已有的速度场。开发新增起点为 100、300、500，同一批文件上的复测用于检验起点敏感性。

固定 960 步方案、两组权重和开发选模规则后，在仓库以往研究已使用过的原历史测试划分上复核。使用起点 0、400，自主滚动 400 帧，主指标仍为 21–200 帧。候选与对照的检查点、代码及原主干校验值均在打开该批速度场前写入冻结清单。历史结果用于核对迁移，保留其原有使用史。

### 双时间均值的复核结论

960 步冻结候选在两个种子上，相对同预算 Simple，将第 21–200 帧 MSE 在原开发文件降低 10.78%、9.63%，在历史测试文件降低 15.45%、16.11%。各种子的两个数据集均为 12/12 个文件改善。历史首窗误差增加 5.92%、4.58%，从第二窗起平均误差下降。保留该候选作为完整发布版本，主要比较分母继续使用 Simple。[逐时段开发结果](results/simple_res_correspondence_long_summary.csv) · [历史文件复核](results/simple_res_pool_historical_summary.csv)

在固定输入和容量下，两段平均速度之间的有符号差相对只给共同均值，在历史集有 3.68%、2.76% 的独立改善。重新训练只将附加修正的窗均值加回的对照后，允许该修正逐帧变化的额外主指标收益是 +0.12%、−0.46%。下一项应直接检验后续窗真实剩余误差的有符号变化。保留完整发布候选，先在训练和开发文件上使用相同输入及相同均值项，比较预测有符号的窗间误差变化与重训去掉该关系的对照。避免继续针对全段平均偏差调参。[配对机制对照](results/simple_res_pool_paired_summary.csv)

### 后续窗口中方向更新的独立作用

固定首窗的速度差符号，同时允许每窗更新差值大小、门控和完整直接残差。独立重训 960 步后，逐窗更新符号在原开发起点额外降低 MSE 2.24%、0.89%，同文件另外三个起点为 2.88%、1.32%。相较首次完整差值一直沿用的重训模型，在原起点上额外降低 3.34%、2.01%。两种子下窗均值演化分量约各贡献 0.3 个百分点，窗内波动的变化接近零。正式发布仍使用已复核的 3,042 参数双时间均值模型，Simple 是主比较分母。[匹配重训](results/contrast_evolution_dev_summary.csv) · [文件及工况配对](results/contrast_evolution_paired.csv)

允许在符号冲突时翻转方向的匹配闭环训练已完成。该版本相对 Simple 的开发收益为 10.42% / 9.82%，与只允许调幅的重训版本相差 −0.031% / 0.000%。已观测 20 帧中的短程预测误差能够帮助解释后续的真值误差，但在自主窗口以已发布速度重算后，这个额外信息消失。宽 32 的共同历史读出在有新测量时改善 5.26% / 4.92%，只有合法输入时为 +0.046% / −0.003%。这两条具体分支结束筛选。正式三个模型及其比较分母继续使用上述设置。[方向选择闭环对照](results/direction_trust_dev_summary.csv) · [短程预测误差闭环对照](results/prefix_innovation_replay_dev_summary.csv)

已训练以物理速度为单位、跨五帧段连续传递修正的模型，同预算原始 Simple 仍为主分母。开发主指标相对 Simple 的改善为 +10.39% / +9.40%，相对只传递上一段修正均值的匹配对照为 -0.09% / -0.02%。下一项优先定位初始实测前缀到底遗漏了哪些可预测的有符号变化：在相同的双均值轨迹和相同容量下，直接监督各五帧速度误差，并检验保留前缀内部空间结构的时序编码能否超过前缀末值及时间均值对照。先在源和开发集完成小规模辨别，再决定是否进入完整闭环训练。已有的历史测试成绩继续仅对应冻结发布方案。[逐段传播闭环成绩](results/segment_propagation_dev_summary.csv) · [真实误差变化](results/segment_propagation_changes.csv)



四段残差状态在相同容量与闭环训练下未超过仅传窗均值的对照。提前 80 帧预测的剩余误差变化可以解释约 3%–4% 的能量，但在目标窗口到达后，额外速度 MSE 降幅分别为 0.16%、−0.04%。结束这两种具体读出的扩展，不为其使用历史测试或预留数据。下一项聚焦已测得的符号变化位置：在开发轨迹上，约 18%–19% 的格点分量和上一窗符号不同，覆盖约 47%–51% 的当前差值能量。先在源文件检验能否预判这些位置上“当前有符号方向”和“历史传播方向”各自的真实速度误差收益，再以同容量仅能调整幅值的模型检验额外方向信息。训练和部署都只从当前轨迹读取候选方向。[实际轨迹上的误差变化](results/residual_change_paths_summary.csv) · [种子 42 的方向变化原始值](results/contrast_evolution_dev_dynamic_dynamic_42_directions.csv.gz) · [种子 7](results/contrast_evolution_dev_dynamic_dynamic_7_directions.csv.gz)

## 以历史 Strong 为参照的前期实验记录

以下保留当时的比较对象及决策；本阶段的投入门槛按上文的 Simple 计算。

32 与 64 通道首轮训练均已完成。帧间交互效果未在两个容量档一致出现，同容量的辅助分解没有提升。受限位移在强参照的开发留点上可解释 36.97% 的误差；合法网络只预测到约 0.06 个格点。已开展先学位移再开放数值分支、独立种子与短／长展开对照。两个源片段的同起点拟合可改善 31.83%，换到同文件另一起点却恶化 12.63%。加入全域空间块交互后仍比强参照高 6.48%。从初始 20 帧估计局部时间关系后，主指标比强参照高 6.68%。在物理损失下，同次解码特征相对同容量速度图只改善 0.123%。源内新增的单格位移方向选择在两个种子下都增加误差。按初始波动幅度归一化训练后，当轮最佳完整残差网络 MSE 为 0.00030535，强 Corrector 为 0.00029023。相对同结构的 0.354% 改善来自窗均值，窗内波动误差略有上升。

暂停这些位移读出、损失权重和弱增益消融，保留部署强参照及尚未使用的独立工况。184 个同目标配对显示，源强参照对第二窗波动的 MSE 比零波动低 9.83%，第三窗高 1.08%。相同容量的帧内递推比逐帧独立版高 2.42%，已结束这一分支。相隔五帧的配对监督已完成。增加真实速度变化的权重使主指标相对同数据对照降低 0.482%，其中窗内波动贡献 0.007 个百分点；第二窗的起点变化预测反而变差。停止这两项分支。第二窗有序速度增量已在全部十个源 Re 上交叉拟合，两个起点种子的直接 MSE 改善为 −0.046%、+0.399%，结束该局部读出。跨源 Re 的实测时间换算则提高了有符号波动预测的相关。已完成原速率、仅时间重采样及时间与速度联动的三组匹配训练。仅时间重采样的完整模型在本轮开发集最低，MSE 为 0.00030529，比强参照高 5.19%。在相同历史与同一次主干输出上，第二窗的正交波动方向经源定标仅降低 0.093% 的强参照 MSE，第 21–200 帧整体增加 0.006%。在两个源起点种子上，跨尺度时序通量都未超过线性匹配对照。暂停这两组机制的微调。

初始 20 帧在源 Re 留出检验中能将迎角估计到平均绝对误差 0.61°。相同迎角的跨 Re 源记录更能预测第二窗实测波动。随后在实际强参照历史上，用此前缀估计连续调节有序速度增量的读出。两个源种子的第二窗全场收益为 −0.046%、+0.301%，对照为 −0.046%、+0.399%；直接给出真实迎角同样没有稳定改善。暂停按静态迎角调节增量的路线。随后将同一次去噪输出的局部零空间放开到全部 392 维，预测各物理帧的剩余波动。在第二窗源拟合样本上可降低约 4% 的 MSE，换到留出 Re 和开发集均恶化。用源留出数据定标后也未稳定优于相同历史的可见特征，暂停这一局部读出。完成 20、10、5 帧至单帧的完整残差训练。有序传递相对逐帧版降低 0.356% 的开发 MSE，但比无序幅度版高 0.603%。三组均落后强参照。独立滚动下，有序版仅使窗间均值变化误差下降 0.077 个总 MSE 百分点，固定强参照历史后这一项也未改善。暂停该结构。

DiPred 对历史速度的导数能把真正的过去误差波动变成有用的未来方向，第二窗开发全场收益约 17%–18%，第三和第五窗约 15%–16%。离线互换同一文件的两个起点后，换错过去误差导致预测明显恶化，换导数求值历史则影响很小。三组直接用实测速度训练的合法输入估计器均未给出实质性闭环增益。对误差状态的辨认优先于继续增加传播器复杂度。正向微分单例 H200 实测约为强参照耗时的 4.4 倍，原生采样次数相同。

分段干预进一步定位到上一窗最后十帧的内部误差波形。只给出这一段的实测误差，第二窗可保留约 16%–17% 的全场收益；使用真实初始历史与一个实测速度滤波器估计同一段的趋势，重新拟合后自主主指标为 +0.027%、−0.611%，均未超过只用当窗的匹配读出。停止继续调节这一线性趋势及其增益。将实测前缀逐级移近同一个晚十帧目标后，第五窗对父窗误差的估计余弦从 0.072 升到 0.410；即使使用邻近实测前缀，源工况定标后的开发全场 MSE 变化仍低于 1%，两次拟合一好一坏。停止这类速度滤波器的微调。[观测距离对照](results/full_residual_state_age_summary.csv)

已定位到空间波长至少 8 格的误差波动。第二窗开发集上，波长至少 16 格的方向占父窗误差波动能量的 30.40%，单独传播即可降低全场 MSE 9.53%–11.24%，三个留出源 Re 也改善。随后用源实测速度训练全场的有序波形估计器。在留出源工况上，相隔 10 帧时可预测大尺度波动；但实际传播后，两个种子的自主主指标比强参照分别差 0.146%、0.773%，暂停这一相位估计器。[空间尺度与删去各尺度的结果](results/full_residual_spatial_response_summary.csv)

对于大尺度的晚十帧误差，把前五、后五帧分别翻号后做同历史的有限幅值实测。正确误差的有符号响应在第二窗仍有约 15–16 个百分点独立价值，只依靠幅值与跨两段协方差没有得到可迁移的方向。实测对流通量与四帧动量变化的开发方向余弦为 0.681，换用实际发布速度为 0.012。有序积分的两组闭环主指标仅优于速度变化对照约 0.03 个百分点。通量的二次误差项在真实同窗误差已知时也只贡献约 0.09 个百分点，大部分可解释方向来自需要误差正负的混合项。暂停该通量读出与无符号应力估计。只用上一窗实测误差推进线性化动量时，正向传播在三个开发 Re 的主时段均胜过逆向与空间原位。开发全场降低 3.66%、3.65%，其中超出只拟合时间关系的收益为 1.23、1.20 个百分点。用实际可用的有序估计替代实测误差后，开发自主主指标变化为 −0.012%、−0.249%。直接从初始实测窗口反演这一运动分量后，两组自主主指标只改善 0.090%、0.041%，每窗从自己的发布重新估计为 0.108%、0.054%。暂停这一状态反演和传播读出的微调。

两组源起点的同历史区域干预均表明，中段父窗误差对第二与第五窗全场改善贡献最大，其次是下游。第五窗中，实测父窗的相位可以恢复明显的传播收益，使用初始 20 帧拟合的固定频率相位却增加误差。按距离拟合后，全视野条件版能预测与初始化紧邻的区域波动，但在第二窗和第五窗都没有稳定提供强模型之外的误差方向。结束只从初始画面外推区域波形的分支。本窗原生速度和解码特征也未能在留出源 Re 恢复父窗的独立误差方向。已有传播器在真实父窗误差下可贡献约 5.1 个百分点。在各自自主轨迹上直接优化三个窗口后，完整反传和切断后窗梯度均带来不足 0.6% 的开发改善，主要来自窗均值。停止此类微调。实测截面误差按已发布流向传播也不足以恢复下游方向。区域分解表明，两组源起点的三种窗口均以离散梯度空间的正交补贡献最多。随后用实测邻域确定了局部旋转波形的可预测时距。初始 20 帧在近端包含相位信息，但对后窗传播仅增加约 0.002 个百分点。同期实测细尺度速度在相差目标波矢的模态间存在有用的相位关系，换用主干预测后两组起点均恶化。已在原采样器标签 33 检验细尺度联合导数并直接传递已发布的前十帧修正，两组起点未见稳定的部署增益。用实测速度训练移动空间采样网络，隔二十帧仍能预测部分波动，但实际发布中的早段误差符号仍难估计。源记录的两次独立拟合均显示，前十帧误差的 16 个有符号坐标离线可额外降低约 5% 的第 21–200 帧全场 MSE。两次拟合的前四个晚段方向共同落在下游，且以十帧内的慢变化为主；已验证它们对同一实测输入的还原方向一致。固定这四个方向后，中段和下游第 9 到第 10 帧的真实误差变化，在两个起点组中可使第 21–200 帧全场 MSE 额外降低 3.86%、3.47%。共享频谱外推和用已发布速度估计的局部增量均未给出稳定收益。后续优先检验从单轨迹能否辨认这对相邻速度的有符号状态偏差，保留同文件错起点与实测输入对照。[梯度分解](results/full_residual_gradient_subspaces_summary.csv) [后窗损失与记忆对照](results/full_residual_feedback_risk_delayed_42_summary.csv) · [流向截面实验](results/full_residual_section_source_summary.csv) [反推父窗的检验](results/full_residual_smoother_summary.csv) [固定预测距离的结果](results/full_residual_regional_dynamics_summary.csv) [区域干预](results/full_residual_streamwise_region_summary.csv) · [相位与幅值干预](results/full_residual_strip_modes_summary.csv)

旧的受限增量试验已封存。已开过的确认工况继续保留原使用史。[阶段记录](LOG.md) · [旧分支可恢复检查点](results/increment_transition_checkpoint.json)

## 早期方案记录

### Signed error propagation from overlapping forecast origins

Base commit 9ed7d5b. Only source training and development files may be opened for this screen. Keep the previous NACA, controlled-wake and VIV assessment histories. A method can be tested on those as previously studied, training-disjoint records after freezing. A new start on one file is not a new condition.

At release obtain a second trajectory from the same frozen backbone ending five frames earlier. The first auxiliary history pads its missing five earlier frames by repeating the first observed field. Subtract the five overlapping auxiliary forecasts from the five actually available fields. After release, these fields are the corrector's own publications. Also compare the two issued model trajectories over their fifteen shared future times. Neither the later consistency discrepancy nor the forecast revision is a true residual. The hypothesis is that signed temporal variation of these quantities predicts a new component of future residual relative to the current backbone. Compare a separately fitted order-invariant readout, a readout making only the primary call, and the existing strong correction. No learned confidence or stop policy. All paths roll themselves forward. Training labels use exactly the history of the current policy. Preserve failed mechanisms; inspect component ablations on development before choosing a confirmation model.
