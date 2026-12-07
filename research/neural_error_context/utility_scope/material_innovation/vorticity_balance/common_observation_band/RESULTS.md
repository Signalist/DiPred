# 从共同观测带到跨介质纠正的可辨方向

固定同一次 DiPred 的单轨迹预测、各面板交叉发行的强直接预测以及合法首帧。原实测和四个已用数值面板按原始文件等权，分别报告 0.02、0.04 秒与完整未来 20 帧。12 条独立确认原件维持封存。

## 冻结跨介质预测的空间分解

用源训练原件两种采样间隔的真实过去增量，在相对格点的 DCT-II 频带中选最小矩形，使每个介质×时距保留至少 75% 的原件等权能量。三个外折均独立选出 16×32。实际保留实测约 **81%–85%**、数值约 **98%–99%**。两个源原件 RMS 中间 80% 的交集中，约 **75%–80%** 的实测原件和 **39%–43%** 的数值原件落在共同活动范围。相同相对频带不足以使两类数据的空间带宽或物理活动一致。 [源逐窗谱](audit/source_spectrum.csv.gz) · [筛选及观测重叠](audit/source_thresholds.csv) · [原件重叠](audit/source_overlap.csv)

将上轮纯实测 960 步模型的余差和冻结增量正交投影，逐窗核验全域、共同带与其余带的 MSE、两倍有符号内积和增量能量相加对应。纯实测头跨到数值后，在共同带使 MSE 多 **33.64%–56.45%**。保持方向，把每个频带的纠正量调整到数值本域头相同能量，八个面板×时距中还有七个共同带单元有负修正效用。去窗均后仍有七组动态负效用，说明时间变化的方向失配仍在。余带中八组 MSE 都低 **19.90%–25.13%**，等能量也低 **9.09%–11.52%**。从真实频带内的损失差换算，对完整风险的贡献只有 **0.55%–1.04%**。这里的等能量与频带归因使用未来真值计分。 [同原始窗口的原始分解](audit/per_window.csv.gz) · [物理分数与等能量](audit/summary.csv)

## 用实际时间间隔配对的神经误差状态

每个窗口从过去第 8、12、16 帧发出四帧辅助短预测，未来残差始终只用作训练和评分。六对支持误差的时间间隔都是实际的 0.04 秒。相同 16,384 参数、初值、训练样本及优化设置比较正序、跨截点错配、匹配局部矢量范数的真实观测运动和未做频带投影的原始观测。错配按窗口独立选择截点轮换，每个物理相对提前量的后误差边际逐值保持。等能量控制的匹配偏差低于 10⁻⁶。相同混合介质训练顺序与此前发布的逐步索引逐项一致。所有首帧精确相等，第 2 次反向时查询键和状态编码器均得到非零梯度。 [协议](PROTOCOL.md) · [状态训练和数据身份](fits/42/receipt.json) · [配对不变量](fits/42/control_parity.csv)

表内为种子 42、960 步的完整物理 MSE 降幅，正数表示改善。帧 1–20 与时距同范围评价。首五、末五、窗均、动态、lag1、lag4、波动能及相关在原始表中一并保留。

| 面板 | 相对 Native | 相对 SimpleRes | 相对固定强直接 | 相对源联合 | 相对错配 | 相对等能量运动 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原实测 | +43.79% | +43.58% | +0.63% | −0.39% | −0.20% | +0.35% |
| 数值原激励端点 | +79.20% | +79.42% | −1.95% | −2.30% | −0.09% | −0.25% |
| 数值原激励中段 | +76.88% | +77.08% | −1.51% | −2.16% | −0.20% | −0.02% |
| 数值宽激励端点 | +75.51% | +75.81% | −1.37% | −1.63% | +0.26% | +0.08% |
| 数值宽激励中段 | +75.86% | +76.16% | −1.17% | −1.68% | +0.19% | +0.04% |

480 步时，四个数值面板仍均输给冻结强点和源联合方向，程度小于 960 步。960 步有序模型相对同权重去状态的数值整窗变化为 **−0.35% 至 −0.08%**。相同有序输入采用全频带后，五个面板的差距均小于 0.013 个百分点。此比较限制的是当前的 4×4 池化状态，其模型输入投影和解码结构共同决定幅度。对当前路线保留真实结果及失败实例，主判断以超过强参照和匹配机制为准。 [完整逐帧](fits/42/physical_leads.csv.gz) · [原件和 Reynolds 两类配对区间](score/paired.csv) · [物理绝对分数](score/absolute_scores.csv) · [早末段和共同物理时钟](score/interval_paired.csv)

在线从两条已用输入窗口各发一次，实际共 8 次原生去噪，始终只读取 20 帧观测。与复用冻结缓存的同窗输出最大速度 RMS 差为 **4.44×10⁻⁶ m/s**。预计算特征后单窗新增头约 **1.11–1.23 ms**。完整新增观测支持和既发直接底座上的读出在这两次实测约 **89–123 ms**，计时另列已发主预测和固定参照。 [实际核验](online/receipt.json) · [逐窗计时](online/windows.csv) · [参数预算和训练覆盖](fits/42/cost.csv)

图中的每条线都采用完整 20 帧的实际 MSE，1500×600。 [实测快档 MSE](score/measured_original_1_mse.png) · [实测快档相对 Native 修正率](score/measured_original_1_correction.png) · [数值原端点 MSE](score/original_endpoints_1_mse.png) · [完整图数值](score/curves.csv)

## 余带约束保留了可迁移的直接增益

新头在真实 32×64 格点上用 2×2 子格通道保留局部速度相位，只让神经输出进入正交余带。观测误差对采用两个时距都能实际观测的 0.04 和 0.08 秒提前量。固定 15,508 个可训练参数和合法首帧，使用真实 y 的完整物理 MSE。种子 42 的混合来源中，带有符号误差的模型比只用观察运动的同容量模型高 **0.0045%–0.0066%**，比带同误差范数的运动控制高 **0.0042%–0.0096%**。按符号比较无法解释余带收益。实测单源外推数值时，输出只限余带的纯观测运动模型比同容量全场模型低约 **19%–26%**。两者同源、同输入、同预算，能区分输出表示和训练覆盖。 [协议](COMPLEMENT_PROTOCOL.md) · [容量与监督](frequency_complement/42/receipt.json) · [原文件配对](frequency_complement/score/paired.csv) · [正交能量](frequency_complement/score/band_summary.csv)

三种子对纯观测运动版本的 960 步复验如下。正值是分时距计算降幅后等权平均。绝对 MSE 使用物理速度的平方单位。相对同锚点且同合法首帧的只改首帧控制，四个数值面板仍低 **1.17%–1.43%**，原实测低 **0.32%**。实测的 lag1 比冻结强点高 **0.99%**，其余四个面板更低。保留原实测纯实测递推相对本方法更强的结果。 [三种子正式配对](frequency_complement/repeat_score/paired.csv) · [逐种子](frequency_complement/repeat_score/seed_paired.csv)

| 面板 | 整窗 MSE | 相对冻结强直接降幅 | 相对同锚源联合降幅 | 相对冻结强直接的动态降幅 |
| --- | ---: | ---: | ---: | ---: |
| 原实测 | 0.001200 | +0.58% | −0.44% | +0.31% |
| 数值原激励端点 | 0.001485 | +1.53% | +1.19% | +1.43% |
| 数值原激励中段 | 0.001636 | +1.39% | +0.75% | +1.27% |
| 数值宽激励端点 | 0.001593 | +1.27% | +1.01% | +1.22% |
| 数值宽激励中段 | 0.001592 | +1.34% | +0.84% | +1.21% |

逐一替换新头的显式 Native 查询，冻结上游仍使用原 Native。同容量下，种子 42 保留 Native 高带、以严格历史替代其低带的读出比完整显式查询的数值 MSE 低 **0.29%–0.38%**。把完整显式 Native 查询换成严格历史，三种子复验中相对仅保留 Native 高带的版本更差。保留高带在四个数值面板的完整 MSE 改善为 **0.54%–0.67%**，去窗均动态改善 **0.46%–0.57%**，原实测对应改善 **0.20%** 和 **0.06%**。原件和 Reynolds 区间在五面板均高于零。该重训隔离了固定预测路径之后新增头读取的有效主干信息，完全零主干的效果沿用此前专门实验。新方法仍需证明有符号误差状态的额外贡献。 [种子 42 四路诊断](frequency_complement/native_score/paired.csv) · [三种子的显式 Native 路径](frequency_complement/native_repeat_score/paired.csv)

同协议补齐了逐原件历史均值、末帧、AR、频域外推和逆误差加权；已存有正式岭、发布组合或 FFORMA6 的面板分别读取档案，覆盖见登记。自行复算的经验组合与三处档案的共同窗口逐点相同。余带直接头相对已发学习组合的五面板 MSE 降幅为 **3.03%–33.54%**，而原实测依然输给当前最强同域递推。新增归档超过弱参照的幅度不能用作签名误差状态的成效。 [参照覆盖](archived_references/coverage.csv) · [复算一致性](archived_references/empirical_replay.csv) · [完整三种子物理 MSE 曲线](frequency_complement/repeat_score/original_endpoints_1_mse.png) · [同曲线相对 Native](frequency_complement/repeat_score/original_endpoints_1_correction.png)

两轮所有正式拟合共 **60,480** 次更新。余带模型另核查 2 个在线窗口，每窗仍是原生四次去噪，最大预测 RMS 差 **4.59×10⁻⁶ m/s**。余带启动时发现初期小范数增量的投影泄漏，将正交投影计算改为 FP64 后从原初值重跑。监督、网络更新与输出仍沿用原 FP32 数据。 [余带在线核验](frequency_complement/online/receipt.json) · [投影未通过的原始日志](complement_projection_fp32_rejected.log)

## 复现

    source env.sh
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python audit_bands.py
    python fit_band_state.py --smoke
    python fit_band_state.py
    python score_band_state.py
    python issue_band_state.py --audit
    python score_archived_references.py
    python fit_complement.py --smoke
    python fit_complement.py
    python score_complement.py
    for seed in 7 109; do python fit_complement.py --seed "$seed" --roles mixed --arms high_history; done
    python score_remainder_checks.py replicates
    python fit_complement_native.py
    python score_remainder_checks.py native
    for seed in 7 109; do python replicate_complement_native.py --seed "$seed"; done
    python score_replicated_native.py
    python issue_complement.py --audit
    python issue_complement.py --input observed20.npy --output corrected20.npy --rate 1

保留余带头作为新的数值直接参照，结束当前观测频带与有序回测对的状态路线。下一轮判别同次主干的真实隐藏激活是否能提供剩余交互信息。两种时距已完成本征张量和最终预测对齐核验，尚无隐藏激活带来预测改善的结果。 [隐藏激活核验和协议](../native_hidden_crosslead/PROTOCOL.md) · [实测张量形状和误差](../native_hidden_crosslead/interface/shapes.csv)
