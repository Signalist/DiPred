# 单轨迹末次隐藏状态的时间特异性

研究仍以相同的 20→20 点预测比较。每个窗口只输入 20 帧真实观测，原 DiPred 权重、归一化与四次去噪冻结。新增头保留固定神经首帧和直接预测，以单条原生轨迹中的末次隐藏激活校正第 2–20 帧。供体替换只用于离线反驳。五个开发面板及 Poitiers 均有使用史，12 条独立确认原件保持封存。主分数为完整速度场 `(m/s)²`，按原件配对并对两档物理采样间隔等权，区间为原件配对 bootstrap。 [对照协议](PROTOCOL.md) · [先前强点及基线](../native_hidden_crosslead/RESULTS.md)

## 当前窗口的时间变化有独立信号

正式固定权重干预保留同一目标窗口的观测、物理查询、强直接加回点及每个局地隐藏向量的范数。原实测纯实测权重的完整四阶段隐藏在同原件、同物理时距换窗后，整窗 MSE 上升 **47.77% [27.18%, 77.92%]**，去均动态 MSE 上升 **34.56%**。单独使用末次隐藏的种子 42 对应上升 **48.34% [27.17%, 80.33%]** 与 **33.97%**。另换原件但保持同起点可见类似影响，保持同一原件与起点只换采样间隔的影响较小。 [实际供体](frozen/frozen_donors.csv.gz) · [固定权重配对](score/frozen/paired.csv)

用相同原件划分、骨干记录、初值、目标、样本顺序和训练更新，重训只能读取同原件、同时距错窗隐藏的头。原实测的对齐头整窗 MSE 为 **0.00107619**，错窗重训头为 **0.00122848**，配对降幅 **12.39% [7.56%, 16.65%]**。去窗均动态降幅 **9.49% [5.03%, 13.47%]**，末五帧 **10.88%**，lag1 **3.05%**，lag4 **6.81%**。给错窗重训头换回当前隐藏仍有 **13.98%** 整窗差距。原件身份与沿用固定权重的失配均不足以解释同域结果。该处比较只单种子，四个数值面板也未出现同方向重训优势。 [匹配重训回执](window_controls/receipt.json) · [原件配对及各指标](score/window_controls/paired.csv)

旧 Poitiers 的五个原件、35 个窗口上，三组源拟合权重固定后，对齐隐藏相对同原件、同 0.10 秒物理时距的错窗隐藏低 **8.60% [4.68%, 16.24%]**。相对同起点换原件低 **10.77% [−1.36%, 29.84%]**。该设施已有的对齐隐藏模型整体仍落后于强直接和旧实测递推。两者共同表明，窗口时间信息可以被模型使用，而其源训练得到的速度纠正方向在外设施仍会失配。 [旧设施对齐干预](poitiers_window/paired.csv) · [有符号效用](poitiers_window/signed_utility.csv.gz) · [旧设施强点](../native_hidden_crosslead/RESULTS.md#旧-poitiers-外设施回放)

## 同原件差分与局地坐标

加强同原件同采样间隔的窗口间实际变化监督，普通 MSE 在混合源的原实测整窗上比该差分臂低 **1.93%**，在四个数值面板低 **0.28%–1.17%**。普通 MSE 用纯实测源训练时，在原实测低 **3.54%**，在四个数值面板低 **3.32%–5.13%**。两臂共用每次八个窗口和相同训练预算。使用同介质跨原件的差分提供了强度相同的安慰对照。识别到同域时段信息后，直接加重该训练差分并未改善留出预测。 [混合原件配对](score/pair_fit_mixed_42/paired.csv) · [纯实测原件配对](score/pair_fit_measured_42/paired.csv)

两个采样时距都能从前 20 帧找到同一组十帧速度观测。以这些观测的 0.04 秒增量估计局部 2×2 协方差，比较物理坐标、标量单位、完整两分量矩阵、以及保留相同局地特征值但空间错配方向的矩阵。混合源种子 42 的完整矩阵相对物理坐标在原实测 MSE 高 **1.36%**，四数值面板效果 **−1.20% 至 +0.43%**，原实测相对空间错配方向的降幅仅 **0.05%**。提高局地坐标的针对性未产生可复验的方向收益。 [坐标协议](MATRIX_PROTOCOL.md) · [混合源坐标匹配](score/matrix_fit_mixed_42/paired.csv)

## 按真实物理时刻配对

快档观测的偶数帧与慢档最后 10 帧逐点一致，快档未来的偶数帧与慢档未来前 10 帧也逐点一致。在训练集上对这 10 个真实共同时刻比较普通 MSE、实际同原件配对和跨原件配对。两档样本均使用完整自身 20 帧 MSE，额外项强度固定为 0.75 倍半误差差分的平方。推理每个样本独立运行。混合源的种子 42 在原实测相对普通 MSE 的整窗降幅 **+0.21%**，四个数值面板降幅 **−1.23% 到 −0.52%**。 [物理配对定义](CLOCK_PROTOCOL.md) · [混合训练结果](score/clock_fit_mixed_42/paired.csv)

纯实测训练，960 步、三个种子的逐窗物理 MSE 为 **0.00107587**。相对普通训练的三个种子降幅分别为 **2.84%、3.90%、1.24%**。相对错配对照则为 **1.37%、1.55%、0.75%**。下表为两个时距等权汇总。

| 原实测参照 | 完整 1–20 帧 MSE 降幅 | 原件 95% 区间 |
| --- | ---: | ---: |
| Native | 49.63% | [45.47%, 54.25%] |
| SimpleRes | 49.48% | [45.29%, 54.08%] |
| 冻结强直接 | 11.50% | [7.98%, 15.33%] |
| Native 余带参照 | 10.92% | [7.39%, 14.76%] |
| 旧隐藏递推 | 2.05% | [0.69%, 3.70%] |
| 同架构普通 MSE | 2.67% | [0.78%, 4.57%] |
| 同架构错原件时刻配对 | 1.23% | [−0.90%, 3.20%] |

相对普通 MSE，去窗均动态降 **2.52% [0.83%, 4.55%]**，lag1 降 **1.44%**，lag4 降 **1.92%**，末五帧降 **3.13% [−0.23%, 6.01%]**。对错原件配对，共同实际时刻的 MSE 降 **1.44% [0.01%, 2.96%]**、完整窗口的区间跨零。三个实测种子应用到四数值面板后，相对各自强直接 MSE 高 **75.60%–91.84%**，相对普通训练高 **1.48%–3.16%**。本轮比较识别了对应时刻约束和一般训练效应；递推对并行读出的证据沿用上轮匹配重训，尚无同一时刻损失下的平行重训，也没有独立确认。 [完整三种子配对](score/clock_fit_measured_42_7_109/paired.csv) · [逐文件、逐帧及提前量](score/clock_fit_measured_42_7_109/) · [原实测 MSE 曲线](score/clock_fit_measured_42_7_109/measured_original_1_mse.png) · [相对 Native 修正率](score/clock_fit_measured_42_7_109/measured_original_1_correction.png)

纯实测坐标组的完整矩阵相对普通物理坐标，原实测 MSE 高 **0.51% [−2.87%, 4.38%]**，四数值面板高 **7.36%–18.71%**。两个训练来源的矩阵证据均不足以推进。 [纯实测坐标匹配](score/matrix_fit_measured_42/paired.csv)

旧 Poitiers 上用同一历史源折、同源批次和三个种子额外重训，缓存复用原有外设施发报。对齐物理配对的 MSE 为 **0.00099419**，比普通时刻对照低 **1.62% [−0.38%, 2.54%]**，比错原件对照低 **0.81% [0.05%, 2.26%]**。相对 Native 和 SimpleRes 分别低 **23.46%**、**23.74%**。相对该设施的冻结强直接和旧实测递推仍高 **23.35%**、**24.64%**。同模型 960 步相对 480 步高 **12.53%**。 [外设施原件配对](clock_poitiers/paired.csv) · [完整 20 帧 MSE](clock_poitiers/poitiers_mse.png) · [相对 Native 修正率](clock_poitiers/poitiers_correction.png)

## 复现、配额与决定

新增头继续沿用 31,274 个可训练参数、每批 8 个来源窗口的终态递推架构。正式计算共 **89,280** 次优化更新，包括错窗匹配重训 5,760、同原件与错原件差分 17,280、两档物理时刻同源 34,560、坐标 23,040、旧 Poitiers 的源拟合 8,640。缓存套用数据原件及物理时刻、冻结权重和原生采样已登记的身份。缓存实验新增去噪为 0；独立入口为两种时距各发报一次，共 8 次去噪，最大速度 RMS 复现差 **5.09×10⁻⁶ m/s**。日志保留评分缺失步数字段、提前启动评分，以及首轮 TF32 矩阵逆核验的失败。 [单轨迹入口回执](online/measured_42_clock_matched/receipt.json) · [逐窗实测复发](online/measured_42_clock_matched/windows.csv) · [矩阵 FP32 预检](matrix_smoke_tf32_rejected.log)

保留按物理时刻配对的同域训练信号和同原件匹配对照。当前跨数值和旧设施的完整整窗优势仍缺失。接下来的判别重点是只凭目标窗口的过去观测，能否估计当前终态读出的有符号增量方向是否可靠。首先以过去的合法短前缀预测和已观察子段检验候选方向在相同物理时间单位上的符号一致性，并设置同容量、相同合法观测及消除符号对应的重训对照。确认集继续封存。

```bash
source env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python audit_window.py
python score_window.py frozen
python fit_window_control.py
python score_window.py window
for role in mixed measured; do
    python paired_training.py --role "$role"
    python score_window.py pair_fit --role "$role"
    python fit_matrix.py --role "$role"
    python score_matrix.py --role "$role"
done
python train_clock.py --role mixed
python score_window.py clock_fit --role mixed
for seed in 42 7 109; do
    python train_clock.py --role measured --seed "$seed"
done
python score_window.py clock_fit --role measured --seeds 42 7 109
python audit_poitiers_window.py
python external_clock.py
python issue_terminal_window.py --family clock --arm clock_matched --role measured --audit
python issue_terminal_window.py --family clock --arm clock_matched --role measured --input observed20.npy --output corrected20.npy --rate 1
```
