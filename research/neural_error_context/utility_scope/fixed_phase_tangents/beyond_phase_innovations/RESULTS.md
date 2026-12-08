# 相位及已发校正之外的 Native 时距增量

保持每窗已有单次 Native、纯历史和强校正，定义 Native 与纯历史在同一物理跨度上的速度增量差。先移除八个空间相位方向、两条已发校正与强提前量相位增量，再按相同秩和物理范数比较。纯历史增量保留两条方向，空间错位对照将 Native 增量平移后执行同一剔除。原实测、扩展实测和数值面板分别验证了 32、16、26 对完全相同的未来十时点。旧 Poitiers 按原有档案时钟和掩码单列。 [预登记](PROTOCOL.md) · [时钟和发报验证](verification.json)

## 实际 20 帧预报

正值是相对各面板冻结强点的物理 MSE 降幅。实测源拟合的线性头在数值开发面板零样本迁移，数值基准用既有历史消息强头，绝对 MSE 为 0.00261810 (m/s)²。

| 实际源监督读出 | 原实测 | 扩展实测 | 旧 Poitiers | 数值追加激励 |
| --- | ---: | ---: | ---: | ---: |
| Native 方向加对齐观测误差 | +0.187% | +0.050% | +0.029% | −0.131% |
| Native 方向只读物理提前量 | +0.181% | +0.056% | +0.042% | −0.098% |
| Native 方向加错位观测误差 | +0.180% | +0.054% | +0.036% | −0.105% |
| 纯历史方向加对齐观测误差 | +0.450% | −0.016% | +0.226% | +0.236% |

原实测的对齐 Native 读出相对冻结强点区间为 [0.110%, 0.230%]，高于只读提前量的差值约 0.006 个百分点。对齐观测误差没有跨域的独立优势。数值组同物理时点下，Native 的 0.02/0.04 两档收益分别为 −0.200% 与 +0.038%。纯历史在完整窗的 +0.236% 到共有物理时点变为 −0.069% 与 −0.144%。需要同时看完整目标和严格匹配的时间跨度。 [原实测](assay/comparison/measured_original/paired.csv) · [扩展实测](assay/comparison/measured_expanded/paired.csv) · [旧 Poitiers](assay/comparison/poitiers/paired.csv) · [数值](assay/comparison/numeric/paired.csv)

## 同预算的离线方向上限

| 逐提前量、同秩同范数真值系数 | 原实测 | 扩展实测 | 旧 Poitiers | 数值追加激励 |
| --- | ---: | ---: | ---: | ---: |
| 历史方向 | 2.279% | 2.597% | 3.961% | 3.085% |
| Native 方向 | 1.090% | 1.031% | 1.625% | 1.946% |
| 错位 Native 方向 | 0.478% | 0.508% | 0.530% | 1.266% |

四组同秩比较均支持 Native 的空间对应性，同时历史增量方向在本次固定预算里更强。这个比较保留相同的完整强场及真实误差，所有方向都由各自合法预报构造。真值只在离线求系数时使用。下一项将 Native 方向剔除同秩历史方向，并与真实历史修正后剩余的误差做独立配对。 [旧 Poitiers 上限](assay/comparison/poitiers/oracle.csv) · [数值上限](assay/comparison/numeric/oracle.csv)

12 个测量源折种子组合共有 72 个解析线性读出。四个领域均使用既有登记窗口，旧 Poitiers 和数值真实目标在新增预测锁定后读取。没有新增原生去噪及开封独立确认。首次正交核验发现浮点矩阵模式产生可见误差，复跑用双精度核对 Gram，系数计算关闭 TF32。首次绘图索引错误及修复记录保留。 [数字回执](verification.json) · [原实测物理曲线](assay/figures/measured_original_rate1.png) · [数值物理曲线](assay/figures/numeric_rate1.png)

    source ../../mixed_piv_state/measured_archive_env.sh
    source env.sh
    python innovation_assay.py measured
    python innovation_assay.py issue
    python innovation_assay.py score
    python score_innovation_assay.py
    python verify_innovation_assay.py
