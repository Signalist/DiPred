# 当前研究目标与运行顺序

以原 DiPred 的一次 20 帧预测为输入，从实测未来速度直接学习完整的两分量残差。最初有 20 帧实测速度，此后每一窗只接收自己的发布。主指标为开发集第 21–200 帧 MSE，另报 1–20、161–200、201–400 帧及每个 Re。默认零起始噪声，32×64 网格，每帧 0.02 秒，每窗四次原生去噪。禁止蒸馏。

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
