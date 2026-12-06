# 涡量输运缺陷与完整 20 帧速度误差

在数值受控圆柱的六条留出轨迹和九条已用复放轨迹中，Native 输运缺陷的合法读出相对冻结强各半点，整窗物理 MSE 只低 **0.002%–0.016%**。末态速度增量和错位对照可得到相当或更大的改善。离线换入真实未来缺陷或真实速度误差的线性化结果后，同一伴随方向的局部上限分别升到 **1.80%–1.97%** 和 **2.75%–3.07%**。观测背景构造出的缺陷与线性化真实方向对齐很弱。另一个在同一预测点上训练的空间读出使各半点整窗 MSE 低 **3.38%–3.73%**，应纳入进一步比较。 [数据和方案](PROTOCOL.md) · [整窗配对](results/full/paired.csv) · [真值诊断](bridge/paired.csv) · [竞争空间读出](smoothing_scope/paired.csv)

## 实际发行与对照

使用 28 条原始拟合文件的 224 个真实窗口，分离的原始留出为六文件 48 窗，复放为九个同设施文件 36 窗。原留出和拟合雷诺数组不重叠。复放的雷诺数组与二者都有重叠，文件以前已经用于本项目。所有 43 条原文件的物理网格坐标逐值相同。主读出用后向差分，首帧接过去末帧，并以观察窗最后八个导数的背景量校准输运缺陷。各对照在空间块和五帧段内使用等范数方向，排除两个冻结端点之差以及 Native 相对各半的方向。拟合每倍率每五帧三项系数，训练目标为真实物理速度。存储阶段、拟合与评分均复用原始一次四去噪。 [逐窗、原文件与真实时钟](windows.csv) · [缓存与数据身份](data_receipt.json) · [输运和伴随实现](transport_directions.py)

| 相对冻结各半点的整窗 MSE 降幅 | 原留出 0.02 | 原留出 0.04 | 九文件复放 0.02 | 九文件复放 0.04 |
|---|---:|---:|---:|---:|
| Native 输运缺陷，合法读出 | 0.002% | 0.016% | 0.002% | 0.015% |
| Native 方向逐块真值调幅上限 | 0.406% | 0.294% | 0.447% | 0.351% |
| 同伴随算子，用各半点的真实未来输运差，真值调幅 | 1.879% | 1.821% | 1.970% | 1.804% |
| 同伴随算子，用真实速度误差的线性化差，真值调幅 | 2.754% | 3.072% | 2.847% | 3.001% |

Native 输运缺陷对各半点的快速率区间跨零。慢速率的配对区间在两个队列分别为 [0.005%, 0.035%]、[0.011%, 0.018%]，但首帧的约 0.9%–1.0% 改善没有转成整窗优势。复放快、慢倍率相对 Native 表面上低 63.04% 和 61.75%，固定各半点分别已获得约 63.04% 和 61.74%。在共同的 10 个真实目标时刻统一改用 0.04 差分、相同跨度的观察与目标，Native 输运在四个栏位的增益仍只有 0.002%–0.045%。有限差分复核的伴随相对误差小于 8 × 10⁻¹⁰。 [完整 20 帧原始分数](results/full/physical_leads.csv.gz) · [共同差分的逐窗结果](results/shared_stencil/paired.csv) · [有限差分与范数回执](results/full/receipt.json)

在上述真值诊断中，观测背景与线性化真实缺陷的平均方向余弦约为 0.010–0.042，把候选换成各半点与真实未来之间的输运差后为 0.69–0.73。所有用到真实未来的方向和幅值均隔离在离线评分。格点过滤、时间差分和被遗漏的动力学项仍共同作用。结论限定在本轮的输运缺陷定义、冻结底座及匹配方向。 [逐窗对齐](bridge/directions.csv) · [离线诊断逐帧](bridge/physical_leads.csv.gz)

## 同一强点的空间竞争读出

各半点自身的输运缺陷降低整窗 MSE **0.47%–0.60%**。去掉显式观察缺陷背景反而低 0.03%–0.08%，对应位置的背景也未胜过错位背景。相同底座上，按源真值拟合的空间平滑方向比时间平滑与错位空间方向的 MSE 更低。沿固定端点之外的严格正交空间方向得到了 2.83%–2.97% 的改善；其中 81%–99% 的净 MSE 减少落在第一层 Haar 的低空间频带。速度预测的改善主要发生在较粗结构。 [同中心配对](midpoint_controls/paired.csv) · [逐频带能量](smoothing_scope/file_scales.csv)

| 空间读出相对自身冻结中心 | 原留出 0.02 | 原留出 0.04 | 九文件复放 0.02 | 九文件复放 0.04 |
|---|---:|---:|---:|---:|
| 强各半整窗 MSE 降幅 | 3.65% | 3.38% | 3.73% | 3.58% |
| 强各半首帧 MSE 降幅 | −2.26% | 7.90% | −3.67% | 8.68% |
| 纯历史预测整窗 MSE 降幅 | 4.43% | 3.73% | 4.54% | 4.01% |

九文件上的强各半整窗降幅区间分别为 [3.28%, 4.15%] 和 [2.92%, 4.31%]，完整 MSE 分别为 2.025 × 10⁻³ 和 3.317 × 10⁻³。对纯历史预测的读出只用观察及纯历史端点，类似的空间现象在零 Native 输入时出现。各半空间读出仍比同类纯历史空间读出低 5.41%–9.48%。该差值包括既有各半点的收益。校正后的一帧、四帧增量误差下降，与空间控制的收益并存，无法单独建立跨帧状态机制。空间读出作为新的强竞争基线；本轮没有据此晋级输运状态。12 个独立确认文件继续封存。 [绝对 MSE、首段与末段](smoothing_scope/paired.csv) · [逐频带逐帧](smoothing_scope/scale_leads.csv.gz) · [快倍率 MSE](smoothing_scope/registered_replay_rate1_mse.png) · [快倍率相对 Native 修正率](smoothing_scope/registered_replay_rate1_correction.png) · [慢倍率 MSE](smoothing_scope/registered_replay_rate2_mse.png) · [慢倍率相对 Native 修正率](smoothing_scope/registered_replay_rate2_correction.png)

## 独立推理与重现

独立入口在快慢倍率与两类输运读出的四次实际发行中均记录 [99, 66, 33, 0]。最大逐点速度差 5.80 × 10⁻⁴，均方根差不超过 4.59 × 10⁻⁵。热运行串行计时 448–456 ms，包含冻结端点、各对照方向用于配对范数的计算以及本次输出。空间竞争读出的四次独立复算分别核验了各半点的四次去噪和纯历史路径的零次去噪，最大逐点速度差为 5.66 × 10⁻⁴。所有图均用完整的 20 个真实物理提前量，长宽比 5:2。 [空间读出在线回执](smoothing_scope/online.csv) [实际调用](online.csv) · [第一次样本索引预检](data_index_rejected.log) · [模块名冲突日志](screen_module_collision_rejected.log) · [时钟列访问日志](screen_dt_accessor_rejected.log)

```bash
source env.sh
OMP_NUM_THREADS=4 python data.py
OMP_NUM_THREADS=4 python screen.py
OMP_NUM_THREADS=4 python oracle_bridge.py
OMP_NUM_THREADS=4 python midpoint_controls.py
OMP_NUM_THREADS=4 python smoothing_scope.py
python plot_competitors.py
OMP_NUM_THREADS=4 python issue_transport.py --audit
OMP_NUM_THREADS=4 python issue_spatial.py --audit
OMP_NUM_THREADS=4 python issue_transport.py --rate 1 observed.npy forecast.npy
OMP_NUM_THREADS=4 python issue_spatial.py --anchor history_endpoint --rate 1 observed.npy forecast_spatial.npy
```
