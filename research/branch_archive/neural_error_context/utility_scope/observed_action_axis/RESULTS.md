# 观测运动轴对跨设施残差方向的判别

固定两支实测预报的等权场、原岭回归有符号余差和源组两段缩放后，从每个样本的十九个已观测速度增量提取局部协方差的主轴。沿主轴和垂直主轴分别缩放，仅改变两支预报差向量之外的余差。旋转 45° 的局部轴及固定速度分量轴以相同容量和来源分组训练。逐帧匹配全场修正能量后，局部主轴没有产生跨面板的独立收益。 [实验协议](PROTOCOL.md)

## 完整 20 帧物理 MSE

下表给出相对固定等权场的物理 MSE 降幅，正值表示改善。三种子先在每条原件内聚合，再对原件等权。两组实测源留出分别有 64 和 32 个不同历史窗口，旧 Poitiers 有 5 条旧原件的 35 个掩码窗口。所有评估已有开发使用史。Poitiers 的实际帧间隔为 0.1 s，原尺度换算的相应采样约 0.036 s。前两组的实际采样为 0.02 和 0.04 s，不能把设施差异单独归因于采样间隔。 [原面板](results/comparison/measured_original/paired.csv) · [扩展面板](results/comparison/measured_expanded/paired.csv) · [旧 Poitiers](results/comparison/poitiers/paired.csv)

| 方法 | 原实测面板 | 扩展实测面板 | 旧 Poitiers |
| --- | ---: | ---: | ---: |
| 先前源组两段校准岭 | +2.20% | +1.09% | −0.29% |
| 沿分歧和方向外分开校准，方向外用单系数 | +2.22% | +0.88% | +0.12% |
| 观测局部轴，同能量 | +2.24% | +0.83% | +0.08% |
| 旋转局部轴，同能量 | +2.22% | +0.89% | +0.11% |
| 固定速度轴，同能量 | +2.23% | +0.85% | +0.27% |

观测轴相对同域单系数的 MSE 降幅依次是 0.015%、−0.043%、−0.045%。固定速度轴在旧 Poitiers 的点估计最高，相对固定等权的组区间为 [−0.51%, 1.80%]。观测轴相对固定轴多错 0.19%，观察到的组区间为 [−0.28%, −0.06%]。单独允许方向外场有更保守的源组增益，大致回收了之前两段幅值在旧 Poitiers 的点估计劣势。扩展面板牺牲约 0.22 个百分点。Poitiers 的能量匹配是在固定全场执行，实际评分仍使用该帧原有效测速掩码，掩码内的修正能量在配套表中另行保留。 [原面板对齐与能量](results/comparison/measured_original/outside_action.csv) · [扩展面板](results/comparison/measured_expanded/outside_action.csv) · [旧 Poitiers](results/comparison/poitiers/outside_action.csv)

用旧 Poitiers 未来真值为单系数的同一个方向外向量逐帧解最优系数，允许的幅值不超过当前向量。只允许正向时，最多回收约 0.44% 的整窗误差。允许反向时，最多回收约 0.77%。这两个离线界限只覆盖该向量的一维自由度。它们说明继续把学习投入同一向量的标量缩放，空间有限。 [原件等权离线上界](results/comparison/poitiers/outside_oracle.csv)

同能量观测轴相对充分训练的 SimpleRes 在两个实测面板和旧 Poitiers 的整套预报 MSE 分别低 45.21%、37.50%、42.59%。这些差值包括两支预报的既有收益。旧 Poitiers 上相对强岭参照仅低 1.59%，组区间为 [−7.06%, 13.66%]。 [实际预报配对和参照](results/comparison/poitiers/paired.csv)

## 核验与复现

四折三种子，源折用 15 条开发原件的真实未来拟合。每个源组的训练向量由排除该组的岭回归产生。观测轴使用既有 20 帧，固定坐标和旋转对照与观测轴各四个拟合系数。逐帧等能量及方向外投影数值核验通过。旧 Poitiers 新的实际点先锁定，再读取此前已开封的掩码标签。所有预测复用上轮四步原生发报，新增去噪与新确认开封均为零。代码在运行中修复了旧模块路径冲突、缓存键、评分设备、回执字段及汇总 API，失败记录保留。 [冻结回执](results/poitiers/receipt.json) · [掩码评分](results/poitiers/score/receipt.json) · [核验](verification.json)

归档观测主轴的幅值候选。保留原固定等权、源组两段岭和方向外单系数作为强实际参照。下一轮需要换能表达新残差方向的表示，优先检查可观测到的空间相位偏差，先与匹配幅值的空间错配及原轴对照，再决定是否值得训练一个有符号神经状态。 [原面板 MSE](results/figures/measured_original_rate2_mse.png) · [原面板相对 Native](results/figures/measured_original_rate2_correction.png) · [旧 Poitiers MSE](results/figures/poitiers_rate2_mse.png)

    source ../mixed_piv_state/measured_archive_env.sh
    source env.sh
    python audit_direction.py issue
    python audit_direction.py poitiers
    python score_direction.py
    python verify_direction.py
