# 固定强预报的空间相位方向

上一轮在已有岭修正向量上重估幅值。这里展开新的八维空间方向，对齐组取冻结场波动的空间梯度，所有组再去掉两支实际预报的分歧和原岭修正方向。对齐、空间错位、观测历史、Native 创新四组的秩与全场修正能量预算相同。实测仍按 20 帧和原件等权计分，Poitiers 保留原始逐帧测速掩码。 [协议](PROTOCOL.md)

## 可表示空间与实际预测

表内数字是相对源组两段校准岭的整窗物理 MSE 降幅，正值表示改善。离线一栏在已开封未来上求每帧实际能量预算内的最优系数，只衡量这个空间能表示多少剩余误差。

| 方向或读出 | 原实测面板 | 扩展实测面板 | 旧 Poitiers |
| --- | ---: | ---: | ---: |
| 对齐相位，八方向离线 | +6.15% | +6.37% | +8.05% |
| 空间错位，八方向离线 | +3.23% | +3.30% | +4.03% |
| 观测历史，八方向离线 | +4.50% | +4.43% | +6.57% |
| Native 创新，八方向离线 | +4.31% | +4.25% | +5.23% |
| 对齐相位，提前量岭读出 | +0.70% | +0.21% | +0.63% |
| 对齐相位，压缩有符号回测读出 | +0.59% | −0.46% | −0.22% |
| 空间错位，同实际增量能量 | −1.27% | −1.91% | −2.55% |

对齐与错位的离线比对，在三个面板的组配对降幅分别为 3.02% [2.25%, 3.78%]、3.18% [2.66%, 3.46%] 和 4.18% [2.33%, 5.23%]。对齐相位的提前量读出在原面板的区间为 [0.41%, 0.98%]，扩展和旧设施均跨零。实际有符号读出在扩展面板和旧 Poitiers 分别比提前量读出多错 0.67% 和 0.86%。在旧 Poitiers，与同能量的无符号读出差约 0.006%。校准岭之外存在具空间对应的修正方向，如何从观测段识别修正系数仍是主要问题。 [原面板](results/comparison/measured_original/paired.csv) · [扩展面板](results/comparison/measured_expanded/paired.csv) · [旧 Poitiers](results/comparison/poitiers/paired.csv) · [离线同秩配对](results/comparison/poitiers/paired_ceiling.csv)

全部读出使用相同的 15 条旧开发原件、四折和三种子，每个窗口的源岭中心由排除该训练窗口 Reynolds 组的拟合生成。旧 Poitiers 先锁定实际预报，再读取已有掩码标签。复用原生四步缓存在 96 个同设施窗口和 35 个旧跨设施窗口计分，本阶段新增主干调用和独立确认开封均为零。首次数值检查发现基向量近似白化后，仅匹配系数范数会残留约 0.047% 的场幅值差异。正式比较改为匹配解码后的实际场能量，所用容差和失败日志保留。 [预报锁定](results/poitiers/receipt.json) · [验证](verification.json) · [结果图](results/figures/poitiers_rate2_mse.png) · [相对 Native](results/figures/poitiers_rate2_correction.png)

    source ../mixed_piv_state/measured_archive_env.sh
    source env.sh
    python run_phase.py issue
    python run_phase.py poitiers
    python score_phase_tangents.py
    python verify_phase_tangents.py
