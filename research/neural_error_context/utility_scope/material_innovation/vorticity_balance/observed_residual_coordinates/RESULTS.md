# 真实观测坐标、状态搬运与组外幅度校准

本轮固定原 DiPred 权重、归一化和 20→20 单次发报的四次原生去噪。统一使用两个冻结神经专家的源组外逆 MSE 组合为加回点。新增头的源专家预测依据既有内层组外权重，Native 专家的旧底部预测仍存在已登记的源暴露。训练仅以真实速度为监督。主分数是原文件等权的完整 20 帧物理 MSE，实测、同结构数值范围及旧 Poitiers 分别报告。独立确认未打开。

## 从真实过去定义局部坐标

快慢两档的十个共同过去物理时刻与在这些观测下得到的局部轴逐元素相同。在同一冻结加回点，实际过去速度趋势的方向定义第一轴，输出两个自由速度系数。对照包括世界坐标、同能量空间错配、实际专家分歧方向、同范数观测运动、空回测及屏蔽新增头显式 Native 查询。最后一组保留同一冻结强融合。所有模型用匹配参数量、样本、预算和零增量初始化。 [定义与范围](PROTOCOL.md)

| 原实测正常发报，三种子，960 步 | 整窗 MSE 降幅 | 按原组区间 |
| --- | ---: | ---: |
| 观测坐标相对冻结逆 MSE | −2.061% | [−2.609%, −0.186%] |
| 观测坐标相对同容量世界坐标 | +0.981% | [−0.002%, +1.974%] |
| 观测坐标相对空间错配坐标 | +0.241% | [+0.084%, +0.490%] |
| 观测坐标相对专家逐帧分歧坐标 | +0.581% | [−0.271%, +2.608%] |
| 有符号回测相对同范数观测运动 | −0.211% | [−0.311%, −0.082%] |
| 有符号回测相对空回测 | −0.318% | [−0.453%, +0.005%] |
| 真实显式 Native 相对屏蔽重训 | +0.013% | [−0.144%, +0.479%] |
| 观测坐标相对 SimpleRes | +54.422% | [+49.977%, +58.963%] |
| 观测坐标相对 Native 神经强点 | +4.340% | [+3.084%, +4.676%] |

四个已用数值分组中，观测坐标相对世界坐标好约 9.40%–11.35%，相比空间错配坐标高 1.84%–4.13% MSE，相比同一固定逆 MSE 仍高 4.64%–10.53%。在原实测，单种子 42 相对固定逆 MSE 的效应随更新数由 240 步 −1.471%、480 步 −1.694% 变为 960 步 −2.235%。这一区间延长训练没有恢复点预测优势。 [三种子配对](score/42_7_109_960/paired.csv) · [物理绝对误差](score/42_7_109_960/absolute_scores.csv) · [各时段与校正量](score/42_7_109_960/signed_utility.csv)

## 正确的观察运动可预测，未来隐状态搬运未带来同样效用

在真实共同过去拟合局部速度图的位移，保留最后两个已经观测时刻作时序留出。正向搬运相对零位移将这两个已观测时刻的误差降低 **48.62% 和 46.34%**，反向显著变差。原实测估计平均位移约是每 0.04 s **0.293 个粗网格单元**。统一用 0.04 s 搬运前一隐向量时，完整未来 20 帧正向模型相对零位移重训的效应为 **−0.092% [−0.293%, +0.162%]**，相对反向为 **−0.107%**，相对不循环的单次提案搬运为 **−0.134%**，相对冻结逆 MSE 为 **−1.816%**。运动估计可复现已观测速度的位移，该状态实现没有把方向变成未来修正收益。 [过去运动验证](state_transport/score/42_480/observed_transport_summary.csv) · [整窗状态对照](state_transport/score/42_480/paired.csv)

## 四坐标平均与独立设施复查

在同样一次主干之后用共享网络经过四个坐标，解回物理速度后训练平均增量。原实测 480 步，观测坐标平均相对固定逆 MSE 为 **−1.812%**，相对世界坐标同成本平均为 **+0.355%**，相对空间错配平均为 **−0.116%**，相对观测运动平均为 **−0.214%**，相对同预算单次读出为 **−0.116%**。四读出未提高原实测点预测。 [匹配坐标平均](frame_average/score/paired.csv) · [成员动作分歧](frame_average/42_480/frame_disagreement.csv)

旧 Poitiers 只复用已开发的外域缓存。相对该设施的同一冻结逆 MSE，观测坐标、正向隐状态搬运及观测坐标平均的完整 MSE 分别高约 6%–7%。它们使用真实 0.10 s、沿用源等效 0.04 s。历史训练档的时间和设施映射与原实测分别保留。 [旧设施原始配对](facility/poitiers/paired.csv) · [发报与标签读取记录](facility/poitiers/issue.json)

## 来源校准定位动作过强

原实测种子 42 快档未校准头的 (2\langle r,d\rangle) 约 2.3×10⁻⁵ (m/s)²，动作能量约 4.5×10⁻⁵ (m/s)²。慢档分别约 4.5×10⁻⁵、6.4×10⁻⁵。内积为正但净效用仍负。对两组来源内层原件分别重训头，使用头未训练过的来源窗拟合一个每档标量，应用到冻结 480 步外折头。原实测相对逆 MSE 得到 **+0.371% [0.079%, 0.992%]**。用拟合内动作估计的同样标量相对逆 MSE 为 **−1.581%**。组外分窗均和动态标量为 +0.270%，追加可学习角度校准为 +0.193%，二者均未超过单标量。这里的内层留出仅针对新增头，底层组件沿用项目中已有的组外专家定义。这给出过量动作的证据，并保留方向机制的匹配复查。 [校准配对](calibration/score/paired.csv) · [来源系数](calibration/42_480/source_coefficients.csv)

## 复现和真实推理

在本目录执行下列命令。训练、配对统计和在线审计均保存身份回执。完整逐帧曲线采用 5:2，原始 CSV 中保留首帧、前后五帧、去窗均和 lag1/4。 [原实测快档完整 MSE](score/42_7_109_960/measured_original_1_mse.png) · [相对 Native 修正率](score/42_7_109_960/measured_original_1_correction.png)

```bash
source env.sh
python fit_residual_coordinates.py --smoke
python fit_residual_coordinates.py --seed 42
python fit_residual_coordinates.py --seed 7
python fit_residual_coordinates.py --seed 109
python score_coordinates.py coordinates --seeds 42 7 109
python fit_state_transport.py --smoke
python fit_state_transport.py
python score_coordinates.py transport --steps 480
python fit_frame_average.py
python score_coordinate_extensions.py average
python fit_aligned_support.py
python score_coordinate_extensions.py support
python fit_readout_calibration.py
python score_coordinate_extensions.py calibration
python fit_calibration_controls.py
python score_calibration_controls.py
python issue_observed_coordinates.py --audit
python issue_observed_coordinates.py --family transport --audit
python issue_observed_coordinates.py --family average --audit
python replay_coordinate_poitiers.py
python replay_calibration_poitiers.py
python verify_coordinate_experiments.py
```

单窗入口 `python issue_observed_coordinates.py --input past20.npy --rate 2 --output prediction20.npy` 接受 `(2,20,32,64)` 的物理速度。三个发行家族的两个采样档均通过真实一次调用、四次原生去噪与既有缓存结果核验，物理 RMS 差约 3–4×10⁻⁶ m/s。运行计时与其他正在运行的训练共享 GPU。 [观测坐标发行](online/measured_42_observed_coords_960/receipt.json) · [状态搬运发行](online/measured_42_forward_state_480/receipt.json) · [平均发行](online/measured_42_observed_orbit_480/receipt.json)

## 过去回测误差空间对齐与校准复查

把已经观测的六个短回测误差从各自过去时刻平移到观测终点，使每个输入误差场的幅值匹配。正向重训相对未搬运回测的同容量头为 **+0.016% [−0.277%, +0.064%]**，相对反向为 **−0.081%**，相对错配年龄为 **+0.030%**，相对统一固定逆 MSE 为 **−1.678%**。观察运动可预测的优势没有迁移到这个短回测向量对齐试验。 [匹配错误时长与方向](aligned_support/score/paired.csv)

用同样的组外校准预算另拟合错配坐标，固定各自 seed 42 的来源系数，套用到三个外折训练种子。正常实测下，观测坐标相对固定逆 MSE 为 **+0.444% [0.192%, 0.948%]**，错配坐标为 **+0.430% [0.185%, 0.857%]**，二者差 **+0.014% [−0.035%, +0.191%]**。观测坐标在四个数值范围相对逆 MSE 分别 −0.272%、−0.872%、+2.003%、+1.344%，错配模型在相同范围为 +1.252%、+0.912%、+2.789%、+2.245%。相对固定逐提前量融合的比较也保留，两种逆 MSE 增量在部分范围仍落后于它。当前证据支持对组外剩余动作做小幅保守校准，没有建立观测坐标对新增点预测的独立收益。 [三个外折种子和各域实际配对](calibration_controls/score/paired.csv) · [冻结来源系数](calibration_controls/fit/source_coefficients.csv)

首次过去对齐试验暴露了零位移的插值舍入差，恢复后对零步保持原值。后一次继续训练检测到了早期试验的身份冲突，部分权重移入失败档后重跑。错配标量控制也保留一次来源系数筛选的实现错误及部分训练回执。完成训练和失败档的权重哈希均已检查。 [失败档](failures/) · [汇总核验](verify.log)

固定来源标量在旧 Poitiers 的三读出种子上，观测坐标和错配坐标相对同一逆 MSE 的效应分别为 **−2.829% [−5.387%, +1.124%]** 与 **−1.609% [−3.083%, +0.817%]**。二者相对当地旧强学习组合仍为 −5.775% 和 −4.520%。原实测小幅正结果未在这一既有外设施重现。 [冻结校准外域复查](calibration_controls/facility/paired.csv)
