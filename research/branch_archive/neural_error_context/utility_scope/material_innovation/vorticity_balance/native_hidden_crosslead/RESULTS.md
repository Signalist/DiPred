# 单轨迹内部激活与随后的帧间误差

冻结 DiPred 权重、原归一化、每窗单轨迹与四次原生去噪。所有方法仅观察过去 20 帧，并直接预测未来整窗。保留同一合规首帧、跨拟合强直接、强历史和学习组合，以及上一轮三种子的余带参照。三个 Reynolds 外折继续使用 5 个已开封开发面板，12 条独立确认原件保持封存。

## 合法捕获与匹配模型

使用原生步骤 99、66、33、0，在已用档案按观测内容去重，对 740 个唯一真实窗口各保留一次单轨迹复放。相同内容跨外折共享特征缓存，每一折的训练窗与其留出窗之间无完全相同的内容。冻结 Native 与事先发行结果的最大速度 RMS 差 **3.31×10⁻⁸ m/s**。去噪物理字段保存为半精度后，最大每窗口量化 RMS **4.81×10⁻⁵ m/s**。记录末层前和中层各 16 个与真实未来无关的正交投影，保留 8×16 的空间布局与实际去噪坐标。缓存只保存观测指纹和特征，没有真实未来标签。其 2,960 次离线去噪是采集已发窗口的替代轨迹，每窗对应训练信息仍只有一条原生轨迹。最初另对 8 个窗口做了真实缓存检查。 [逐窗身份](captured/roster.csv.gz) · [复发差](captured/prediction_parity.csv) · [冻结缓存回执](captured/receipt.json)

匹配比较最终物理场、四个干净物理阶段、对齐隐藏激活、等局部能量跨原件错配、对齐隐藏但每帧重置的并行读出。五组匹配参数、优化器、初始输出、学习率和数据批次。历史回测特征全组共享。初始逐项等于冻结加回点，第二步可读出状态与查询梯度。正式的物理 MSE、逐提前量、两类相关和波动、窗均及去窗均、lag1 和 lag4 都有原始记录。 [匹配约定](SCREEN_PROTOCOL.md) · [配对位置](fits/mixed_42/matched_hidden_packets.csv.gz) · [训练回执](fits/mixed_42/receipt.json)

## 混合介质的初筛和机制拆分

下表为种子 42、960 步、两个时距等权汇总的整窗 MSE 降幅。正数表示对齐隐藏递推误差更低。

| 面板 | 冻结强直接 | 固定余带 Native 参照 | 干净阶段估计 | 隐藏错配 | 隐藏并行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原实测 | +3.66% | +3.02% | +2.59% | +3.49% | +1.61% |
| 数值原激励端点 | −1.33% | −3.25% | +1.87% | +3.65% | +0.60% |
| 数值原激励中段 | −0.98% | −2.71% | +1.04% | +3.14% | +0.58% |
| 数值宽激励端点 | +0.37% | −1.18% | +2.48% | +2.93% | +0.61% |
| 数值宽激励中段 | −0.52% | −2.17% | +1.35% | +1.69% | +0.35% |

对齐相对干净场、错配和并行的正点估计具有不同置信区间。相对并行的五个原件区间均跨零。更强的同域旧实测递推在该面板仍低 **2.99%**。固定全增量方向而配平到干净场模型的逐窗能量后，实测相对只改首帧的全窗效用为 **+3.10%**，四个数值面板为 **−1.55% 至 −0.04%**。混合模型的有符号方向在实测较强，数值完整动态质量仍受限。 [原件与 Reynolds 配对](score/mixed_42/paired.csv) · [等能量原始表](score/mixed_42/equal_energy_windows.csv.gz) · [真实逐帧曲线](score/mixed_42/curves.csv)

保留完全相同的合法物理查询，仅重复末次去噪的隐藏张量，或者保留终态并错配其余阶段的变化方向。混合组全阶段相对终态的效果为 **−0.71% 至 +0.20%**，相对同窗错阶段为 **−0.26% 至 +0.15%**。五个面板均无正向的原件区间。跨原件配对对结果有影响，当前控制将主要可复现信息定位到同一窗口的内部表示。 [阶段配对](score/stage_controls/paired.csv) · [实际对照及训练](stage_controls/receipt.json)

## 固定更强余带参照，只纠正去均动态

将训练空间限制为共有频带及第 2–20 帧去均动态，直接在已验证的余带头后评分。两个空间增量正交，源端用冻结直接点作为加回点与加入固定余带头的训练梯度相同。三个候选均保持合法首帧和同样的 960 次更新。 [正交协议](DYNAMIC_PROTOCOL.md) · [正交与预算核验](dynamic_fine/orthogonal_checks.csv)

混合隐藏递推相对实际固定余带点，原实测完整 MSE 低 **1.17% [−1.29%, +3.24%]**，去均动态低 **1.93% [−1.64%, +5.09%]**。它在四个数值面板的整窗 MSE 高 **0.70%–1.37%**，动态高 **0.85%–1.94%**。实测的干净阶段递推点估计也优于隐藏递推。四数值面板中有两处匹配并行明确领先隐藏递推。原实测和数值均需要保留真实预测而非将隐空间相关视为任务增益。 [整窗与动态配对](score/dynamic_fine/paired.csv) · [正交分支实际逐帧](dynamic_fine/physical_leads.csv.gz) · [MSE 曲线](score/dynamic_fine/original_endpoints_1_mse.png) · [相对 Native 修正率](score/dynamic_fine/original_endpoints_1_correction.png)

## 纯实测训练保留了同域递推优势

三个种子在相同冻结底座和正式 960 步预算下均优于各自同种子的旧实测递推，在原实测的逐种子整窗降幅为 **3.18%、4.56%、2.79%**。三个种子的原件等权物理 MSE 约 **0.001095 (m/s)²**。下表相对差为两个时距各自等权后汇总，原始文件是重采样单位。 [三种子主表](score/measured_42_7_109/paired.csv) · [各个种子](score/measured_seed_details/seed_paired.csv) · [逐文件绝对值](score/measured_42_7_109/file_scores.csv)

| 原实测参照 | 整窗 MSE 降幅 | 原件 95% 区间 | 去窗均动态降幅 | 末五帧降幅 |
| --- | ---: | ---: | ---: | ---: |
| Native | +48.72% | [+44.24%, +53.28%] | +45.49% | +40.28% |
| SimpleRes | +48.55% | [+44.10%, +53.09%] | +45.85% | +40.19% |
| 冻结强直接 | +9.70% | [+5.63%, +13.64%] | +7.15% | +9.89% |
| 同锚点实测源联合 | +7.53% | [+3.03%, +11.76%] | +5.39% | +8.29% |
| 旧实测递推 | +3.53% | [+0.53%, +6.61%] | +2.17% | +3.85% |
| 同容量干净阶段 | +3.62% | [+1.35%, +5.48%] | +2.11% | +2.74% |
| 同容量隐藏并行 | +6.40% | [+4.12%, +8.74%] | +4.86% | +7.40% |
| 同容量保能量跨原件错配 | +13.09% | [+10.13%, +15.70%] | +9.81% | +13.83% |

相对旧实测递推的去窗均及末五帧原件区间跨零，一帧增量误差多 **1.71%**。相对新匹配并行的完整、动态、末五帧及 lag1 有正向原件和 Reynolds 区间。相对干净阶段的 Reynolds 区间跨零。纯实测的单种子同窗阶段对照也能定位信号。使用四阶段相对只读终态的整窗降幅为 **−0.22% [−3.59%, +3.19%]**；相对同窗错阶段为 **+2.00% [−0.22%, +4.58%]**。整窗同域正结果支持样本对齐的内部表示与跨物理帧计算。四阶段变化是否有可复验的必要性仍缺证据。 [同域阶段消融](score/measured_stage_controls/paired.csv) · [实测逐帧 MSE](score/measured_42_7_109/measured_original_1_mse.png) · [实测逐帧相对 Native](score/measured_42_7_109/measured_original_1_correction.png)

纯实测权重应用到四个数值面板，完整 MSE 相对各自冻结强直接升高 **73.50%–84.97%**。这一固定头的跨介质失败比混合版显著。当前训练分布、场的过渡及各自强点的水平限制同域结果的解释。 [同一源角色切换](score/source_roles/paired.csv) · [跨介质绝对物理分数](score/measured_42_7_109/absolute_scores.csv)

## 旧 Poitiers 外设施回放

用原比较的第 3 外折和相同的源抽取规则拟合三个种子，全程沿用旧设施的真实 0.10 秒与模型等效 0.04 秒约定。冻结权重在读取独立存储的真实未来前发出 5 个旧原件的全部 35 窗。每窗为获取隐空间重新发行一次原生轨迹，最大 Native 缓存 RMS 差 **2.95×10⁻⁶ m/s**。该面板有历史使用记录。

原实测的排序未迁移。960 步隐藏递推比该设施的固定直接点高 **25.86%**，比旧实测递推高 **27.18% [13.27%, 36.45%]**，比同输入的隐藏并行高 **6.67%**，比匹配干净场高 **4.06%**。它对 Native 与 SimpleRes 的 MSE 仍分别低 **21.90%**、**22.19%**。相对干净场，纠正的两倍对齐为基准风险的 **19.32%**，纠正能量达 **23.38%**，主要损失集中在窗均与末五帧。960 步比自己的 480 步高 **13.24%**。原实测同域优势不足以通过外设施晋级条件。 [源模型训练](external_source/) · [发报与计分回执](poitiers/receipt.json) · [原件配对](poitiers/paired.csv) · [相对干净场的方向和能量](poitiers/signed_vs_clean.csv.gz) · [旧设施逐帧 MSE](poitiers/poitiers_mse.png)

正式训练合计 77,760 次更新。缓存、实测检查、独立入口和额外旧源/Poitiers 复发合计 3,428 次原生去噪。部署每窗仍为一次轨迹、四次去噪。当前保留同域末层前内部表示和递推作为候选，改变跨条件学习机制之前先定位传输失配，12 条独立确认继续封存。

## 推理核验与复现

新增头均为 31,274 个可训练参数，每次取 8 个窗口。独立入口在两种实测时距各实际执行一次单轨迹发报，与完全缓存的预测最大 RMS 差 **4.50×10⁻⁶ m/s**。两次共 8 次去噪。计时来自同一 GPU 上还有拟合任务的验证运行。第一次拟合的同权重消融在单个 FP32 元素上超出初始绝对容差，按实测舍入规模修正后从原初值完整重跑。段内错配脚本的第一次评分复用变量名覆盖了训练锚点，修复后重跑匹配两臂，旧日志与检查点保留。 [在线实测](online/hidden_aligned/windows.csv) · [舍入核验日志](attempts/fp32_erasure/fit_run.log) · [阶段对照第一次运行](attempts/stage_scope/fit_error.log)

    source env.sh
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python hidden_cache.py --smoke
    python hidden_cache.py
    python fit_hidden.py --smoke
    python fit_hidden.py
    python score_hidden.py
    python fit_hidden_controls.py
    python fit_dynamic_hidden.py
    for section in stages dynamic roles; do python score_hidden_followups.py "$section"; done
    for seed in 42 7 109; do python fit_hidden.py --role measured --seed "$seed" --arms clean_fields hidden_aligned hidden_parallel hidden_mismatch; done
    python score_hidden.py --role measured --seeds 42 7 109
    python verify_measured_stage.py
    python score_measured_hidden.py
    python issue_hidden.py --audit
    python issue_hidden.py --input observed20.npy --output corrected20.npy --rate 1
    python replay_hidden_poitiers.py --capture-only
    python fit_poitiers_hidden_source.py
    python replay_hidden_poitiers.py
