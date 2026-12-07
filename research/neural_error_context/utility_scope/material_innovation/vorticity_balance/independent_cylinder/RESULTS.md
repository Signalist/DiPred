# 数值训练的修正器转到实际 PIV 时出现分化

在 16 条已用 RealPDEBench 受控圆柱实测原轨迹的 64 个窗口中，冻结全频带整窗物理 MSE 为 **0.001879**。相对重新拟合的 SimpleRes 低 **11.61%**，相对历史上的两头混合高 **1.10%**，相对普通岭组合高 **19.83%**。普通岭组合的误差在全部 16 条实测原记录上更低。三种子各自评分，原始文件等权。 [配对区间及逐种子曲线](modality_scores/paired.csv)

| 参照 | 参照物理 MSE | 全频带 MSE 降幅 | 95% 原文件配对区间 |
| --- | ---: | ---: | ---: |
| Native DiPred | 0.002137 | 12.08% | [8.07%, 16.69%] |
| SimpleRes refit | 0.002126 | 11.61% | [7.79%, 15.95%] |
| 严格纯历史全频带 | 0.002035 | 7.66% | [6.31%, 9.29%] |
| 既有两头混合 | 0.001858 | −1.10% | [−2.41%, −0.21%] |
| 既有强纯历史 | 0.001595 | −17.80% | [−21.49%, −13.62%] |
| 既有强神经读出 | 0.001576 | −19.20% | [−23.25%, −14.67%] |
| 普通岭组合 | 0.001568 | −19.83% | [−24.02%, −15.46%] |

0.02 秒时全频带相对 SimpleRes 低 **23.59%**，0.04 秒相对 SimpleRes 高 0.12%，区间跨零。用两倍率恰好共享的 10 个实际物理目标，合计相对岭组合依旧高 **12.30%**。同名实测和数值文件分别发报和评分，二者的时间索引和速度从未按帧作真值配对。实测原格点为 64×128，数值原格点为 128×256。二者使用各自真实像素面积平均到 32×64。实测投影空间采样间距比数值原训练配置约小 7%–8%，冻结空间特征继续沿用其训练参数。这项实验同时包含观测介质和视场变化。 [原始坐标及文件使用史](modality_registration.json) · [同物理目标的实测误差](modality_scores/common_clock.csv.gz)

## 转移损失主要在强参照之前，新增方向也失去对齐

与已有两头混合相比，新增全频带的实测首帧、前五帧和去窗均动态 MSE 分别高 **24.84%、11.24%、3.26%**，末五帧低 0.29%，区间跨零。对真实剩余误差使用同一个恒等分解，数值档案上新增动态项的两倍内积约为 +1.10 × 10⁻⁴，实测档案为 −1.8 × 10⁻⁵。实测新增方向能量约为 2.1 × 10⁻⁵，二者导致动态净损失。允许离线用真值逐窗给这条已有方向选 [0,1] 中最优系数，动态相对旧混合的改善上限仍只约 **0.019%**。相对岭组合的大部分绝对差异在旧两头混合处已出现。源训练后的高频支路与递推幅值微调均无法单独解释这个缺口。 [带符号分解、逐窗结果和离线余量](modality_attribution/summary.csv)

相同空间锚点下，实测正序查询在并行读出相对保完整时间 Gram 的反射低 **2.02%**，在递推读出只低 **0.43%**，后者的原文件区间跨零。正序递推比正序并行高 **1.67%**。在 0.02 秒时高 **2.50%**，原文件区间 [1.64%, 3.65%]。方向与递推的整窗交互为 **−1.62 点**，区间 [−2.66, −0.65] 点。正序查询的信息可被并行利用，数值开发档案中的递推放大效应没有在这批实测复现。 [四格逐条件结果](modality_scores/paired.csv)

所有模型和三种子共用每窗一次原生四步 DiPred，64 窗累计 256 次窗级去噪。严格历史路径为零。观测发报和真值分开执行，已保存输入、预测和目标摘要。复核从原始数据重算 20 帧误差和全部主比较。 [发报回执](modality_issue.json) · [独立重算回执](modality_verified.json) · [0.02 秒 MSE](modality_scores/measured_rate1_mse.png) · [0.04 秒 MSE](modality_scores/measured_rate2_mse.png)

## 外部资格与复现

普瓦捷公开数据 v1.0 的五份原件都匹配发布方 MD5，包含最初 ZIP 传输中断后以原件字节范围重新取得的 0803。实测时间戳约 0.10 秒，等黏度近似下换算约 0.036 秒，统一采用冻结的 0.04 秒档。35 窗、每窗四次去噪的基础预测与实测训练读出均在解码未来之前锁定。按原文件评估，完整内容复查未排除任何原件。 [发布文件身份](publisher.json) · [采样与网格](poitiers_geometry.json) · [发报证据](issue.json) · [目标身份](target.json)

旧全频带在普瓦捷比重训 SimpleRes 低 18.20%，原件配对区间 [−3.55%, 28.52%]，比归一化一致的冻结普通岭高 40.24%。同容量机制比较中，正序递推比正序并行高 2.02%，五个原件均高。相对保完整时间 Gram 的反射，正序在并行下低 1.78%，在递推下高 2.08%。方向与递推整窗交互为 −3.89 点，原件区间 [−5.78, −2.44] 点。去窗均交互为 −4.09 点。外部时钟、视场及流动状态共同变化，结果限制当前递推实现的转移。 [外部机制配对](scores/paired.csv) · [20 帧 MSE](scores/poitiers_mse.png) · [相对 Native 修正率](scores/poitiers_correction.png) · [实测监督结果](../ridge_residual_modality/RESULTS.md)

4TU/VUB 的详细技术报告采用 Re=100、直径 0.1 m 和 40 Hz 的独立数值模拟。报告中给出的尾流观测网格为 105×61，数据门户概述为 31×31。发布原数组未核验。由于雷诺数跨度和观测区域的差异，该数据不登记为近工况实测验证。 [4TU 发布记录](https://doi.org/10.4121/77985fa6-c546-4450-9d84-14b85f2d7e86) · [原始技术报告](https://drive.google.com/file/d/1RoUOo9qoD2id-p8EpLV8JUCdxAvrf8u3/view)

```bash
source env.sh
python -u lock_models.py
python -u check_issuer.py
python -u register_modality.py
python -u matched_modality.py issue
python -u matched_modality.py score
python -u audit_modality_gap.py
python -u verify_modality.py
```

外部档案保存到 `DIPRED_INDEPENDENT_CYLINDER_CACHE`，默认 `/tmp/dipred-independent-cylinder-v1`。已完整取得并匹配发布校验和的文件能在重跑时复用。取得全部登记原文件后，按以下顺序完成外部评价；发报脚本会复用已锁定的单档案预测。

```bash
source env.sh
python -u acquire_poitiers.py --download --geometry
python -u poitiers_panel.py
python -u issue_external.py
source ../ridge_residual_modality/env.sh
python -u ../ridge_residual_modality/external_ridge.py issue
python -u score_external.py
python -u ../ridge_residual_modality/external_ridge.py score
python -u ../ridge_residual_modality/external_ridge_attribution.py
```
