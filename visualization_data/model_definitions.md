# 物理量、发布规则与方法定义

每窗历史记为 H，冻结 DiPred 的四步确定性去噪输出为 B，SimpleRes 输出为 S = B + d(H,B)，当前协议强基础为 P，最终发布场为 Q，实测场为 Y。B、S、P、Q、Y 均有 u、v 两个原始速度通道。离线计算的真实主干残差为 Y−B，新增头的目标为 Y−P，最终剩余误差为 Y−Q。训练中使用的 0.02 缩放已在导出时还原。

| 任务 | 第一窗的可见量 | 第 j 窗的发布及下一窗更新 |
|---|---|---|
| A · 20→20 | 20 帧实测 H₁ | 发布 Q₁ 后计分。窗内所有提前量使用同一真实历史。 |
| B · 无观测 20→180 | 20 帧实测 H₁ | 每个模型单独发布 Qⱼ，设置 Hⱼ₊₁ = Qⱼ，重复九窗。标签只进入事后评分。 |
| C · LTTTA 20→180 | 20 帧实测 H₁ | 发布 Qⱼ，以保留的 Qⱼ 计分，随后揭示 Yⱼ，更新模型允许读取的残差及状态，设置 Hⱼ₊₁ = Yⱼ。 |

### 基础预测与历史强方法

| 方法 | 输入、输出与新增结构 | 合法任务与跨窗状态 |
|---|---|---|
| Backbone（raw） | 对 H 使用冻结的归一化、原生采样器和反归一化，直接发布 B。 | A/B/C；下一窗按协议取历史，无残差反馈。 |
| SimpleRes（simple） | 冻结三层残差网络从 H、B 产生 d，发布 S。不同 SimpleRes 种子的独立权重分别登记。 | A/B/C；网络无跨窗状态。 |
| tile16_phase | 在重叠的 16 像素尺度分块中对 H、B、d 做局部频谱读出，由可见历史的相位调节，经重叠相加后加到 S。 | 历史 A 基线；同时为 A/C 谱模型的前级，无跨窗状态。 |
| episode_plain | 首窗发布 S；后续窗由窗号专属频谱系数读取 H 和当前 S 相对历史末帧的差，增量加到 S。 | B 当前强基线；保留窗号和初始历史，自己回填，无真实残差。 |
| episode_pooled_prior | 首窗使用 conditioned 短窗模型；后续用共享谱回归读取当前 H、短窗预测和上一窗揭示的 Y−短窗预测，增量加到当前短窗预测。 | 历史 C 强基线；在计分后更新已测残差。 |
| spectral-plain | 先取 tile16_phase 输出，再用频带岭读出历史、短窗预测、四帧组内对比、初始均值及允许的上一窗误差均值，加到局部谱预测上。 | A/C 当前强基线；C 更新 prior = meanₜ(Y−tile)。归档还包含它在 B 中的独立对照。 |
| age-learned | 在局部谱前级上，按频带组合共享读出与源数据学到的低秩窗龄方向，预测谱空间残差。 | A/B/C；B 使用自身回填的窗龄，实测窗使用年龄 0；C 在计分后刷新 prior。 |

### 冻结候选

本表中“加到 P”指在本方法本窗的真实输入上运行 P。B 的每个候选仍独立回填 Q。A/C 的 P 为 spectral-plain，B 的 P 为 episode_plain。

| 方法 | 本窗计算 | 任务、状态和反馈 |
|---|---|---|
| F-FIR / F-POLE | 从 H、B、P、已知 prior 的复谱及滞后相干度推断每个模态的驱动、衰减和旋转。F-FIR 使用上一帧驱动，F-POLE 递推上一预测模态。逆变换后加到 P。 | A/C；递推状态在本窗内传播。C 的基础在上一窗计分后更新。 |
| J-G / J-R | 对 H、B、P 的分组时序与局部卷积读出窗均值和动态增量，加到 P。两者都在当前策略实际访问的历史上训练；J-G 的梯度穿过两窗之间的冻结主干，J-R 在边界截断。 | B；保留初始历史与已发布历史，九窗使用各自 Q，无实测反馈。 |
| V-NULL / V-FULL | 从下一可用的交错实测起点额外发布。V-FULL 读取已知缺陷和重叠预测差，V-NULL 用维数相同的合法时间差。复谱门控产生增量，加到 P。 | C；首窗直接发 P，余下八窗各多一次主干调用。保留上一个实测窗，按公布后揭示的次序更新。 |
| W-MIX / W-WARP | 用空间卷积混合若干历史帧或学习位移采样，输出局部均值与动态增量，加到 P。 | A/C；每窗重新编码，C 的基础读取已测信息。 |
| M-ANCH / M-CURRENT | 从初始历史或当前历史的复谱、能量及滞后相干度生成复振子，按实际提前量传播，加到 P。 | B；ANCH 持有初始历史，CURRENT 在当前窗重编码；均无真值反馈。 |
| RPOOL / RFULL | H、B、P 经时间 Haar 变换和空间邻差，在 4×4 个区域内拟合线性增量，以逐点增益调节后加到 P。RPOOL 先对连续四帧取平均，RFULL 保留有序四帧。 | A/C；区域头每窗重算，C 只通过基础读出继承已测信息。 |
| RTIED | 与 RFULL 同类的完整时序特征，16 个区域共享回归系数，保留增益。 | A/C；状态与反馈同 RFULL。 |
| RLOW / RSHRINK | 无额外学习门控的区域线性残差；RLOW 只解低带子系统，RSHRINK 同时解组内细节并对细节施加独立惩罚。 | A/C；每窗重算。 |
| FULL / POOL | 将完整时间维或四帧分组后还原的时间维送入同容量卷积头，用当前尺度、细粗空间特征、门控和线性支路产生增量。 | A/C；每窗重新初始化上下文。 |
| FIXED | 在固定 episode_plain 训练轨迹上学习状态更新和增量，部署时将增量加到自己所访问历史上的 P。 | B；保留低分辨率状态、初始锚和尺度，回填自身 Q。 |
| CARRY / CARRY260 | 当前编码产生空间驱动、收缩系数和旋转角。成对 latent 通道经收缩旋转，再加入驱动并解码成受限增量。260 标识对应更新步数版本。 | B/C；B 跨窗传递预测状态，C 可在计分后用 Y−Q 更新；具体任务和检查点在案例索引。 |
| RESET / RESET260 | 与 CARRY 同容量，每窗从当前 H、B、P 重建编码状态，再应用同类驱动和读出。 | B/C；每窗重编码，C 的基础按协议更新。 |
| DAMP / OPEN / TEACHER / NOREVEAL | DAMP 使用更强阻尼初始化；OPEN 取消末端幅值限制；TEACHER 在实测历史上训练相同架构；NOREVEAL 消融 latent 的测量更新。均在实际强基础上增加空间修正。 | DAMP、OPEN、TEACHER 为 B；NOREVEAL 为 C。真实运行的反馈规则分别同 B/C。 |
| S-NT / S-NR / S-D | 前级为 SimpleRes。卷积产生上下文与初始剩余残差，冻结传播器逐帧生成 q，发布 S + 0.02 q。NT 使用真前态训练，NR 使用预测状态训练，D 使用逐帧直接初始化。 | A 的机制诊断及归档允许的其他协议。合法推理使用自身生成的状态。 |
| 合法 phase / amplitude | 在 S-NT 第五帧，从 H、B、S 和当时预测状态给出建议。phase 保持各模态模长并更新方向；amplitude 保持方向并更新模长。之后用同一冻结传播器运行至第 20 帧。 | 源校准 A；过程只读预测时可见量。 |
| Oracle | 在第五帧用真实剩余残差替换模态方向、幅度或完整状态，另有同幅随机与合法参考，随后传播。 | 特权机制诊断。每个 JSON 的 class_of_data、refresh、strength 给出干预类型。 |

latent 的热图坐标是粗网格上的模型通道。rho 为无量纲衰减，theta 为弧度。latent_drive、latent_consumed、latent_encoded 与 latent_z 在模型内部尺度上。F 系列的 local_drive 与传播残差、S 系列的 lead5_before/after 采用速度尺度。分区修正 region_increment 的轴为 [区域行,区域列,u/v,提前量,区内行,区内列]，按行列重组即为完整 candidate_increment。

### 更早的场和统计对照

paired 数据保存早期跨域评估真正发布的端点。Backbone 是当次冻结 DiPred；historical-SimpleRes 是该研究 seed 42 对照，权重谱系与索引中另一项 SimpleRes 区分。direct_long 从历史/主干特征解码直接残差，linear_stage 使用冻结线性级，FNO 使用历史流场与其原有归一化直接预测未来场。这些 A 端点没有跨窗状态。包内保存源缓存、预测路径及真值的验证记录。

完整面板还包含以下对照。每份归档在 metrics/index.csv 给出准确方法、任务、版本和种子，单窗替代模块沿用对应协议的历史更新。

- temporal_residual 的 conv3/conv40 是卷积读出；spectral 及 blind、random_shell 更换谱分组。no_d、history、base、bd、d_only 分别选取历史、主干与残差设计矩阵的不同列；rank4、energy4 限制预测谱秩。speed、amplitude、phase、envelope、conditioned 等从可见历史提取不同门控。tile16_fixed / envelope 对照局部不变或包络门控。neural-local/state 加入帧局部或顺序传播表示，geom 与 random 变体改变训练辅助约束。hind_* 在历史内重发并读取已知缺陷或重叠差。其短窗输出均是 S 加专属读出，按记录任务重算。
- episode_* 的 current 只使用当前历史与短窗预测；anchor 加入初始历史，prior 加入上一窗可用残差，complete 同时包含两者，mean 变体对历史残差取均值，pooled 在不同窗龄共享参数。mask、shuffle、scrambled 和 cross 改变消融项或训练来源。B 的历史来自本方法上次发布，C 的反馈来自随后揭示的测量。
- observable_dynamics 的 spectral-shared / teacher 更换共享门控或训练状态来源；age-cosine / teacher 更换窗龄基或训练分布。ordinary 与 transport 在物理空间读出局部频带或邻域传播特征；mixed、teacher、short 指训练状态支持。diffusion-tape / control 读取原生去噪中间量或等维历史对照。任务与输入顺序按对应归档登记。
- J-T/F 改变训练历史来源，J-C 以窗号代替波动门控，J-Z 将额外修正约束为零时间均值。V-DEF 与 V-OVER 分别只使用已知缺陷或重叠差。所有 B/C 对照均按各自发布协议推进。

原始方法报告、关键实现及绘图代码的来源索引随包保存在 provenance/。[来源清单](provenance/index.json)
