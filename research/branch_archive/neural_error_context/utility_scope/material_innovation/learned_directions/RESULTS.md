# 局部学习方向与幅度、符号、角度的分离

实测转态中，使用同次 Native 预测生成的二秩修正使完整 20 帧物理 MSE 比冻结 SimpleRes 高 **2.24%**，按 15 条原始文件配对的 95% 区间为 **[0.08%, 4.61%]**。受控数值圆柱比 SimpleRes 低 **47.07%**，比同容量全场读出低 **1.57%**，仍比已有强直接点高 **11.84%**。五臂均使用一次相同 DiPred 轨迹及预先登记的原始文件划分。 [设计](PROTOCOL.md) · [数据、训练批次及权重](screen/42/receipt.json)

## 完整 20 帧预测

| 开发材料 | 文件 | 相对 SimpleRes | 相对历史方向 | 相对错配方向 | 相对全场读出 | 相对已有强直接点 |
|---|---:|---:|---:|---:|---:|---:|
| 实测转态 | 15 | −2.24% | −0.92% | −0.50% | +0.21% | +13.70% |
| 实测原起点 | 15 | −0.74% | −0.41% | +0.17% | −0.32% | +6.10% |
| 受控数值圆柱 | 6 | +47.07% | +13.95% | +13.09% | +1.57% | −11.84% |
| 热对流转态 | 6 | +6.72% | +0.73% | +1.07% | −0.49% | −5.77% |

正值表示物理 MSE 更低。有多个采样倍率的文件，共同倍率的风险比在对数尺度平均。实测转态的原始文件等权均值为 SimpleRes **1.2382×10⁻⁴**，Native 二秩 **1.2660×10⁻⁴**。二秩去窗均动态误差高 **2.25%**，前五帧低 **1.12%**，末五帧高 **3.02%**。预测波动能量低 **10.73%**，相关由 **0.6083** 降至 **0.6057**。实测原起点只用 MSE 训练的二秩臂比 SimpleRes 低 **0.51%**，仍高于普通学习组合，未达到晋级门槛。受控圆柱相对自由读出的优势从 360 步的 **6.25%** 收窄到 720 步的 **1.57% [0.70%, 2.43%]**；相对 SimpleRes 首帧误差高 **20.30%**。 [逐文件配对、早晚帧和增量误差](screen/42/paired.csv) · [绝对指标](screen/42/absolute.csv)

## 局部方向和系数

实测转态中，720 步投影监督把等实际能量的离线可达改善从点损失臂的 **5.23%** 扩到 **7.52%**，实际 MSE 两臂相差 **0.04%**。历史和错配方向同能量可达改善分别为 **7.45%** 和 **7.71%**。原生方向相对历史在此指标仅低 **0.07% [−0.27%, 0.43%]**。等实际能量后直接用合法预测方向，原生局部基仍比 SimpleRes 高 **0.86%**，相对历史方向低 **1.31%** 的区间跨零。实测臂未触及观测幅度上限。 [共同能量、实际方向和真值投影](screen/42/geometry_paired.csv)

冻结各臂并采用三种匹配二秩臂的共同半径，允许真值只改变已发方向的非负幅值、翻转其符号、或在二维基内选角度。实测转态依次达到 **2.13%、3.45%、6.96%** 的改善。以投影后的合法原生与历史差作固定轴，可达 **3.50%**。用原拟合实测文件合法拟合共享幅度，系数为 1；分五段拟合后 MSE 仍高 **2.09%**。当前瓶颈在于局部有符号系数的估计，整体收缩只能解释有限差距。 [诊断登记](ORIENTATION_PROTOCOL.md) · [训练幅度与原始文件评分](screen/42/orientation/paired.csv)

## 同预算推理与复现

各臂有 19,958 个可训练参数，720 步使用完全相同的 7,200 次训练窗口呈现。规模为 2,199 个原窗加 90 个活动配对窗；计分覆盖 372 个原窗加 42 个活动窗。核验了 231,840 条唯一的真实逐帧记录、828 个逐窗几何核对和 12 张 5:2 曲线。实测与热对流共 30 次窗–臂在线回放，单样本中位耗时为 192–213 ms，全部使用一次原生轨迹及 99、66、33、0 四次去噪。实时与缓存的最大完整 MSE 相对漂移为 0.0017%，热对流逐点新增量最大差约 0.00673 物理速度单位。结果为单种子开发证据，12 条独立确认继续封存。 [回放与延迟](screen/42/online.csv) · [核验](verify.log)

[实测 1–20 帧 MSE](screen/42/activity_source_transition_mse.png) · [实测相对 Native 修正率](screen/42/activity_source_transition_correction.png) · [受控圆柱 MSE](screen/42/canonical_numerical_controlled_cylinder_canonical_mse.png) · [受控圆柱相对 Native 修正率](screen/42/canonical_numerical_controlled_cylinder_canonical_correction.png) · [完整逐帧结果](screen/42/physical_leads.csv.gz)

```bash
source env.sh
OMP_NUM_THREADS=4 python train_directions.py --out smoke --smoke
OMP_NUM_THREADS=4 python train_directions.py
OMP_NUM_THREADS=4 python issue_directions.py --audit
OMP_NUM_THREADS=4 python orientation_audit.py
OMP_NUM_THREADS=4 python verify_directions.py
OMP_NUM_THREADS=4 python issue_directions.py native_basis observed_20.npy forecast_20.npy
```

独立入口使用形状为 [2,20,32,64] 或带批次维度的物理速度。环境中的双线性插值需要 FP32，修正后重新完成小样本检查。等能量比较按 FP32 相对精度复核。方向诊断首次运行的 Pandas 列名与方法冲突，修正后重新生成整个诊断。 [插值失败](smoke_bfloat16_interpolation_rejected.log) · [等能量初次检查](verify_absolute_roundoff_rejected.log) · [诊断初次运行](orientation_column_name_rejected.log)
