# 强组合余差的空间尺度初筛

在 8 条已用外迫端点原件的 32 个完整窗口上，一个不跨边界的正交空间分解复原了全部物理 MSE。相邻 4–8 网格单元的细节带占 **27.55%**，8–16 网格单元占 **23.54%**。第 6–15 帧和第 16–20 帧分别占 **53.06%** 和 **35.71%**。两条空间带与中末两段的交集占强组合总余差 **46.11%**，覆盖面大于上一轮的上游到达空间带。 [逐窗、逐尺度、逐预测段](development/window_scales.csv.gz) · [原件等权汇总](development/scales.csv)

等能量加回已发 Native 的去均差异方向时，各尺度和时段的整窗净收益合计 **0.074%**。观察历史末四个间隔的趋势合计 **0.092%**，空间反射后的 Native 方向为 **−0.069%**。原 Native 方向在中间 10 帧的 4–8 和 8–16 网格带分别降低 **0.020%**、**0.028%**，相同区域的历史趋势为 **−0.029%**、**+0.006%**。这两处是待检验的开发信号。逐窗、逐尺度、逐时段用真值选正系数的合计上限是 Native 方向 **1.83%**，观察趋势 **2.23%**。这项上限使用多个未来标签确定的系数，仅用于判断方向容量。 [对齐、能量与事后系数上限](development/scales.csv)

初筛使用各尺度内的固定等能量动作，未拟合参数。下面的神经读出在原来的 16 条组外开发原件上单独评价。 [初筛发报和评分标识](development/receipt.json)

## 三种子学习读出与匹配重训

各处理使用 **33,720** 个可训练参数，相同已发强组合、源文件、更新顺序和 20 帧 MSE 监督。每折拟合 **176、168、152** 个已登记实测窗，留出对应 Reynolds 组的 **28、24、12** 窗。三种子五臂合计 **21,600** 次更新。所有输出从精确等于冻结强组合开始，随后查询、有符号支持编码与输出头均有非零梯度。回测来自源训练的短程辅助器与已观测目标，使用原生输出的机制由正确 Native、同文件错窗 Native 和历史运动三种重训比较检验。 [训练曲线与权重](readout_fits/42/receipt.json) · [三种子与原件配对](readout_score_42_7_109/paired.csv) · [逐种子](readout_score_42_7_109/by_seed.csv)

| 比较对象 | 240 步整窗 MSE 降幅 | 480 步整窗 MSE 降幅 |
|---|---:|---:|
| 冻结强组合 | +0.156% | −0.276% |
| 同容量观察运动查询 | +0.186% | +0.301% |
| 同原件错窗 Native | +0.316% | +0.438% |
| 用等能量运动替换有符号回测 | +0.004% | −0.105% |
| 同容量局部调幅 | +0.062% | −0.034% |
| 冻结逆 MSE 组合 | +1.841% | +1.416% |

480 步相对强组合的 Reynolds 组配对区间为 **[−0.935%, +0.646%]**。相对观察运动和错窗 Native 的区间分别为 **[+0.025%, +0.448%]** 和 **[+0.295%, +0.609%]**。240 步的三种子分别比错窗低 **0.272%、0.193%、0.483%**。这支持合法 Native 查询在试验中的独立用处。替换有符号回测效应小，且正确查询仍未兑现相对冻结组合的整窗收益。480 步实际 MSE 为 **0.000939227 (m/s)²**，冻结强组合为 **0.000937034 (m/s)²**，Native 为 **0.002137070 (m/s)²**，SimpleRes 为 **0.002125701 (m/s)²**。 [绝对误差和动态指标](readout_score_42_7_109/absolute.csv)

首帧与前五帧在 240 步分别高 **8.00%、3.14%**，在 480 步高 **27.08%、8.51%**。末五帧仍分别低 **1.15%、1.60%**。480 步的 lag1 和 lag4 误差分别高 **1.27%、0.98%**，窗均场保持一致。联合结论受早段退化和方向迁移限制。 [完整 MSE 曲线](readout_score_42_7_109/rate1_mse.png) · [相对 Native 修正率](readout_score_42_7_109/rate1_correction.png) · [0.04 秒档 MSE](readout_score_42_7_109/rate2_mse.png) · [0.04 秒档修正率](readout_score_42_7_109/rate2_correction.png)

同一空间与时间约束下，真实余差投影在留出组可承担 **35.98%** 的整窗误差。实际 480 步源侧物理 MSE 降低 **4.84%–5.23%**。源侧余弦为 **0.220–0.229**，留出降至 **0.109–0.126**。留出增量能量占冻结组合 MSE 的 **5.45%–6.30%**，而 240 步为 **1.69%–2.39%**。在源窗拟合一个缩放系数再作用于留出，三个种子全部比原 480 步预测更差。对每个留出窗口用真值选择非负单系数，最多降低 **1.57%–1.90%**。空间容量充足，模型预测的方向和能量在留出组之间缺少匹配。 [源与留出分解](readout_capacity/alignment.csv) · [源调幅及真值上限](readout_capacity/scaling_summary.csv)

新增训练和评分复用冻结预测。两个实测独立发报窗口各调用一次原生 DiPred，阶段 `[99,66,33,0]`，物理速度相对缓存的最大 RMS 差为 **3.29×10⁻⁶ m/s**。首个评分尝试包含不同用途的数据镜像，校验退出后将比较固定在原实测面板。容量诊断的首个报告进程遇到旧 pandas 的方法兼容问题，修正后使用同一权重重新评分。原始失败日志已保留。独立确认集继续封存。 [在线核验](readout_online/measured_42_native_signed_480/receipt.json)

```bash
source ../native_directional_response/env.sh
export PYTHONPATH="$PWD/../actuation_state:$PYTHONPATH"
OPENBLAS_NUM_THREADS=1 python audit_scale.py
OPENBLAS_NUM_THREADS=1 python fit_scale_readout.py --smoke
for seed in 42 7 109; do OPENBLAS_NUM_THREADS=1 python fit_scale_readout.py --seed "$seed"; done
OPENBLAS_NUM_THREADS=1 python score_scale_readout.py --seeds 42 7 109
OPENBLAS_NUM_THREADS=1 python audit_readout_capacity.py
OPENBLAS_NUM_THREADS=1 python issue_scale_readout.py --audit
```

实际推理入口从物理速度历史读入 `{2,20,32,64}`，预测相同形状的未来速度。`--rate 1` 和 `--rate 2` 分别代表 0.02 秒及 0.04 秒采样。

```bash
python issue_scale_readout.py --input observed.npy --output predicted.npy --rate 1 --fold 0
```
