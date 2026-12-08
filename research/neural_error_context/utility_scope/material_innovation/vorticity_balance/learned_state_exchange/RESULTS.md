# 可学习空间交换的 20→20 残差状态

固定同一个已发强组合，在三个原件折训练四个 22,566 参数头。每个头每折 240 步、1,920 次窗口呈现，共 2,880 步。四臂使用相同随机种子和样本次序。120 与 240 步的 `.pt` 权重保存在本地，仓库包含训练回执及权重哈希。互为相反数的成对交换与同号交换共享邻接、特征、参数量和训练目标。另保留使用相同信息的并行交换、以及将有符号回测换为等能量运动的交换。每侧评分 16 个实测或数值原件、64 个已用发报窗。所有完整指标来自原始 20 帧物理速度。 [协议](PROTOCOL.md) · [训练预算和权重回执](fits/receipt.json)

## 配对整窗 MSE

正数表示误差下降。240 步的冻结强组合平均物理 MSE 为实测 **9.371×10⁻⁴**、数值 **1.645×10⁻³**，交换状态对应 **9.413×10⁻⁴**、**1.642×10⁻³**，单位均为 `(m/s)²`。表中的降幅先做逐原件配对，分别在两档平均。

| 比较对象 | 实测 120 步 | 实测 240 步 | 数值 120 步 | 数值 240 步 |
|:--|--:|--:|--:|--:|
| Native DiPred | +56.045% | +55.931% | +77.684% | +77.693% |
| SimpleRes | +55.912% | +55.797% | +77.915% | +77.923% |
| 严格纯历史 | +51.555% | +51.423% | +2.786% | +2.813% |
| 冻结强组合 | −0.188% | −0.462% | +0.092% | +0.119% |
| 同号邻边递推 | +0.021% | +0.173% | −0.014% | +0.060% |
| 同结构并行交换 | +0.050% | −0.085% | −0.007% | −0.073% |
| 同能量运动递推 | +0.001% | −0.022% | −0.007% | +0.025% |

240 步实测相对强组合的 Reynolds 组区间为 **[−1.273%, −0.223%]**，数值为 **[−0.111%, +0.286%]**。相对同号和并行控制，两侧整窗区间都跨零。有符号支持相对等能量运动，数值 240 步的分组区间为 **[+0.016%, +0.104%]**，效应小，120 步区间跨零。相对 Native 和 SimpleRes 的收益包含固定强组合已有贡献。 [完整配对表与原件组区间](fits/paired.csv)

240 步实测前五帧和末五帧相对强组合分别为 **−0.436%** 与 **−0.404%**，窗均场为 **−1.542%**。数值首帧、去窗均动态及末五帧分别为 **+1.830%**、**+0.149%**、**+0.204%**，但 lag1 和 lag4 分别为 **−0.023%**、**−0.017%**。训练前后各 20 步平均 MSE 在三折都下降。零增量、第二步梯度、边界无绕回和后段条件扰动核验通过。训练日志中主臂交换项各通道的最大绝对空间和为 **7.2×10⁻⁷**，说明实现了预定的相反数更新。预测收益没有通过晋级条件。数据、实现和权重随记录保留。 [真实逐帧分数](fits/physical_leads.csv.gz) · [源原件风险](fits/source_mse.csv.gz) · [原始训练记录示例](fits/0/exchange_recurrent/train.csv) · [小规模核验回执](smoke/receipt.json)

训练和评分复用缓存。研究恢复后，实测与数值各挑一个已用留出窗口复核实际发报。每窗按 99、66、33、0 执行四次去噪，缓存与线上速度 RMS 差为 3.3×10⁻⁶ 和 3.8×10⁻⁶ m/s，单帧 MSE 的最大差为 8.8×10⁻⁹ 和 3.5×10⁻⁸。预热后的交换头在这两个样本耗时 5.09–5.63 ms，匹配并行头 1.50–1.51 ms。日志中的流水线耗时各只测一次，包含冷启动差异。同一入口仅读取 20 帧观测，目标仅用于离线核验。此核验合计发报两次，未打开独立确认。 [单窗核验](online_verification/online.csv) · [单头耗时](online_verification/timings.csv)

首次核验误将整个外层包在 inference mode 中，已有历史滤波器在发报前需要局部自动求导，因而提前退出。恢复继承入口原有的局部梯度边界后，通过两窗核验。 [正式运行回执](online_verification/receipt.json)

| 240 步曲线 | 物理 MSE | 相对 Native 修正率 |
|:--|:--|:--|
| 实测 0.02 s | [MSE](figures/measured_original_1_240_mse.png) | [修正率](figures/measured_original_1_240_correction.png) |
| 实测 0.04 s | [MSE](figures/measured_original_2_240_mse.png) | [修正率](figures/measured_original_2_240_correction.png) |
| 数值 0.02 s | [MSE](figures/original_endpoints_1_240_mse.png) | [修正率](figures/original_endpoints_1_240_correction.png) |
| 数值 0.04 s | [MSE](figures/original_endpoints_2_240_mse.png) | [修正率](figures/original_endpoints_2_240_correction.png) |

120 步和 240 步均有完整的 5:2 逐帧曲线和原始数值。 [曲线 CSV](figures/curves.csv) · [作图回执](figures/receipt.json) · [单窗推理入口](issue_exchange.py)

```bash
source env.sh
export OPENBLAS_NUM_THREADS=1
python fit_exchange.py --smoke
python fit_exchange.py
python plot_exchange.py
python verify_one_issue.py
python issue_exchange.py --help
```
