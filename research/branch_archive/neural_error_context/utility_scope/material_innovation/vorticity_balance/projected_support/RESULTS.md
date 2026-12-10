# 观测内预测分歧余量的 20→20 验证

固定逆 MSE 融合 V，将三处严格前缀的有符号回测误差，按每个已观测时距、每个 4×4 格块，投影到神经代理、持续性与线性趋势预测的两条分歧方向之外。未来端仍用上轮相同的双方向投影和 12,554 参数读出。五组使用同一真实训练窗口、批次、优化器、初值和种子 42。三个原件组外折，每臂 480 步，共 7,200 次更新。相同的 20→20 规则、物理单位和五个开发面板。 [预登记](PROTOCOL.md) · [逐步优化回执](fit/receipt.json)

## 整窗结果

正数表示窗口物理 MSE 下降。按原件等权，两个实际时距分别评估后等权平均。区间按原始轨迹组配对重抽样。

| 实测参照 | 投影回测 MSE 改善 | 95% 分组区间 |
| --- | ---: | ---: |
| Native | +55.656% | [+50.586%, +59.918%] |
| SimpleRes | +55.520% | [+50.228%, +59.576%] |
| 冻结逆 MSE 融合 V | +0.569% | [+0.125%, +0.810%] |
| 同架构既有双方向读出 | +0.012% | [−0.068%, +0.189%] |
| 原始回测误差，等能量 | −0.003% | [−0.037%, +0.059%] |
| 过去位移，等能量 | +0.011% | [−0.046%, +0.130%] |
| 空间错置投影误差，等能量 | +0.065% | [−0.041%, +0.142%] |
| 只留分量幅值，等能量 | −0.017% | [−0.067%, +0.108%] |

投影后保留实测原窗口粗化回测总能量的约 25.3%，四个数值开发面板约 9.9%–11.2%。实测相对 V，首帧与前五帧误差分别上升 4.28% 和 0.43%，末五帧降低 1.06%，去窗均动态误差下降 0.46%，一帧、四帧增量误差分别上升 0.62% 和 0.10%。四个数值面板的整窗误差相对 V 均增加 3.93%–4.47%。等能量控制复现了实测的微小整窗变化。当前证据支持保留双方向读出作参照，尚无理由扩大这种回测表示。 [配对结果](score/paired.csv) · [有符号对齐与修正能量](score/signed_utility.csv) · [观测内能量](fit/observed_energy.csv.gz)

## 实际发报和复现

两个实际采样时距分别重发一条未改动的原生 DiPred 轨迹，合计八次原生去噪，阶段为 `[99,66,33,0]`。实际入口读取的未来标签为零，在线与缓存输入评估的最大 RMS 差为 3.36×10⁻⁶ m/s。本次两个窗口与解码上限审计共享设备，延迟原值仅用于复核。首次检查把不同批形状送给 CUDA 卷积，对比受到计算路径数值差异影响。以相同批形状重验，三个截点的前缀预测在后缀修改下逐位不变。独立确认仍封存。 [在线核验](online/measured_42_projected_480/receipt.json) · [首次拒绝日志](failures/prefix_batch_shape.log) · [通过日志](smoke.log)

```bash
source env.sh
python fit_projected_support.py --smoke
python fit_projected_support.py
python score_projected_support.py
python issue_projected_support.py --audit
python issue_projected_support.py --input observed.npy --output predicted.npy --rate 1
```

[完整逐帧物理分数](fit/physical_leads.csv.gz) · [快档 MSE](score/measured_original_1_mse.png) · [快档相对 Native 修正率](score/measured_original_1_correction.png) · [慢档逐帧数据](score/curves.csv)
