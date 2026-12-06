# 梯度与正交余量都未改善实测转态点预测

在相同的二维离散边界定义下，实测转态的 SimpleRes 剩余误差能量中，梯度占 **47.53%**，正交余量占 **52.47%**。将相对网格间距改为 0.5 或 2 后，梯度份额在 **36.97%–59.89%**。已有读出在两个分量均有净损失，三种间距都保留这一现象。用实际实测场检验分解，最大相对重构误差约 **1.63×10⁻⁸**，余量的最大归一化伴随散度约 **2.67×10⁻⁸**。该余量取决于所用离散边界，可能含面内谐和贡献。 [定义及边界](PROTOCOL.md) · [实际能量分解](records/frozen_decomposition_summary.csv) · [代数检验](records/operator_checks.json)

| 720 步的实测转态比较 | 物理 20 帧 MSE 变化 | 原始文件配对区间 |
|---|---:|---:|
| 梯度 Native，相对 SimpleRes | 高 3.57% | 高 0.04%–7.07% |
| 余量 Native，相对 SimpleRes | 高 2.65% | 高 1.43%–3.82% |
| 梯度 Native，相对同分量历史查询 | 低 1.35% | 低 −2.08%–4.34% |
| 余量 Native，相对同分量历史查询 | 高 0.02% | 低 −1.90%–2.02% |

四个新头各为 55,168 个参数，共用 961 个训练窗口、相同批次、固定 SimpleRes 和完整物理 MSE。梯度与余量原生查询头在整个拟合集分别低 **2.45%**、**2.51%**，留出转态上正确方向的点积只抵消新增能量的 **18.67%**、**34.10%**。识别到的方向跨文件退化仍存在。余量头比原不分解的 Native 查询低 **1.16%**，区间跨零，两头都没有超过冻结基准。在原实测窗口和稳定活动窗口也未过冻结 SimpleRes。 [原始文件比较](records/paired.csv) · [拟合与留出对齐](records/fitted_component_alignment_windows.csv.gz)

核验了 64,800 个逐帧得分和六个真实现场窗，发行各用一次原生轨迹和 [99,66,33,0] 四次去噪，最大物理速度差约 **1.1×10⁻⁵**。这是单种子开发结果，独立确认组保持封存。 [训练](records/receipt.json) · [实际发行](records/online.csv) · [核验](audit.log)

[实测转态全 20 帧 MSE](records/activity_transition_mse.png) · [同窗相对 Native 修正率](records/activity_transition_correction.png) · [物理逐帧记录](records/physical_leads.csv.gz)

```bash
source env.sh
OMP_NUM_THREADS=4 python fit_components.py
OMP_NUM_THREADS=4 python component_audit.py --audit
OMP_NUM_THREADS=4 python component_audit.py gradient_native observed_20.npy forecast_20.npy
```
