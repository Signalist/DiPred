# 观测内误差拟合对 20→20 预测的贡献

在既有受控圆柱开发数据上，三个种子的有符号局部回归比最强同种子实测冻结基准降低 **2.19%** 的整窗物理 MSE。与同容量直接读出相比只低 **0.07%**，比同局地范数的错配回归高 **0.16%**。同一实测训练方案移植到四个数值面板后，相对其冻结基准的 MSE 增加 **4.27%–5.11%**。暂不晋级这套回归机制。现有 12 条独立确认轨迹仍封存。 [三种子原件级配对](score/measured_prefix_42_7_109_480/paired.csv) · [绝对物理误差](score/measured_prefix_42_7_109_480/seed_absolute.csv)

## 固定入口与匹配控制

每窗只读真实过去 20 帧和同一次冻结 DiPred 的输出及内部特征。保留原权重、归一化和原生四次去噪。新头有 20,543 个可训练参数。每个 8×8 原生格区块使用六个学习方向对已观测的两分量速度误差做岭拟合。辅助预测器以三个严格前缀发报，回归标签取自已观测后缀。实际未来标签仅用于源训练的外层物理 MSE 与隔离评分。所有臂共享同一个冻结加回点及可直接读取真实观测回测的旁路。同参对照更换局部求解为直接归一化矩，或更换进入求解的误差方向、符号和梯度。首步预测严格等于基准，第二步检查各分支梯度。 [预登记](PROTOCOL.md) · [模型](episode_model.py) · [观测截点与梯度检查](smoke_42.log)

两种加回点分别为适用混合源的冻结 Native 余带修正，以及实测上更强的冻结终态增量专家。训练、留出和实际部署读取各自版本。实测头与原已发终态专家核对了相同留出窗口，逐窗逐帧的 MSE 最大偏差小于 2×10⁻⁸。每折混合源有 416、392、376 个训练窗口，对应实测源有 208、196、188 个。相同原件聚合后配对，重复窗口不计为独立观测。主表按原件等权，报告 Reynolds 组层面的 95% 配对重抽样区间。原实测面板有 16 条原件，数值面板分别有 11 或 16 条。所有面板保留开发使用史。 [混合源覆盖](fits/mixed_prefix_42_480/coverage.csv) · [实测拟合与身份](fits/measured_prefix_42_480/definition.json) · [主干缓存身份](fits/mixed_prefix_42_480/definition.json)

## 实测三种子

完整 1–20 帧物理 MSE 为 **0.00105187 (m/s)²**。下表正值表示新头的误差更低，使用两个物理时距分别配对后汇总。 [配对原始结果](score/measured_prefix_42_7_109_480/paired.csv)

| 比较参照 | 新头 MSE 改善 | 95% 组区间 |
|---|---:|---:|
| Native | +50.76% | [46.94%, 55.94%] |
| SimpleRes | +50.60% | [46.81%, 55.61%] |
| 旧强冻结直接点 | +13.45% | [11.57%, 15.12%] |
| 最强同种子实测冻结点 | +2.19% | [1.61%, 2.72%] |
| 同容量直接归一化矩 | +0.07% | [−0.12%, 0.33%] |
| 同局地范数错配 | −0.16% | [−0.43%, 0.22%] |
| 去除回归符号 | −0.07% | [−0.22%, 0.27%] |
| 阻断内层系数反传 | −0.12% | [−0.31%, 0.12%] |
| 新头屏蔽显式 Native | +0.39% | [0.17%, 0.53%] |

屏蔽显式 Native 的对照与完整候选共享依赖 Native 的冻结加回点，0.39% 只衡量新增分支的输入贡献。较同一加回点，首帧误差增加 3.11%，前五帧和末五帧误差分别下降 0.87% 和 2.64%。窗均场误差下降 3.16%，去窗均动态误差下降 1.69%，lag1 和 lag4 增量误差下降 0.34% 和 0.96%。完整增益与较弱的增量误差改善并存。 [逐原件和时段数据](score/measured_prefix_42_7_109_480/file_scores.csv) · [逐帧原始曲线值](score/measured_prefix_42_7_109_480/curves.csv) · [快档 MSE](score/measured_prefix_42_7_109_480/measured_original_1_mse.png) · [快档对 Native 修正率](score/measured_prefix_42_7_109_480/measured_original_1_correction.png) · [慢档 MSE](score/measured_prefix_42_7_109_480/measured_original_2_mse.png) · [慢档对 Native 修正率](score/measured_prefix_42_7_109_480/measured_original_2_correction.png)

## 观测内改善为何没有兑现

| 判别实验 | 观测内结果 | 对真实 20 帧预测的影响 |
|---|---|---|
| 换用局部运动代理 | 在原实测的最后两个已观测时刻，回归改进该代理 10.48%，MSE 从 0.0002411 降为 0.0002158 | 相对混合源冻结点，原实测整窗 MSE 高 0.07%，四个数值面板高 0.07%–0.59% |
| 用固定更早截点预测同一组六个标签 | 原实测回归使长代理的最后两个标签误差下降 20.54%，绝对 MSE 仍为 0.0010139。短代理经回归为 0.0001999 | 相对滚动截点训练的同结构，原实测整窗 MSE 高 0.39%。长截点相对混合源冻结点快档低 0.72%、慢档高 2.10% |
| 查询改用提前 0.04 s 及更早的已发布轨迹状态 | 时距标签和局地历史窗分开控制，查询索引严格早于目标 | 自身同锚未来监督版本相比，整窗实测混合源低 0.52%、纯实测源低 0.29%。混合源的直接矩对照也低 0.56% |
| 增加权重 0.5 的观测留出损失 | 纯实测原件最后两个观测时刻，相对辅助代理下降 5.64%。仅未来损失的同种子头上升 | 相对同种子仅未来 MSE 的回归头，原实测整窗在纯实测训练时高 0.17%，混合训练时低 0.11% |

[运动代理短回测](score/mixed_warp_42_480/short_leaveout.csv) · [相同标签长短对照](score/horizon_mixed_42/paired.csv) · [长短代理的观测绝对误差](score/horizon_mixed_42/short_leaveout.csv) · [时距查询混合重训](score/query_mixed_42/matched_original.csv) · [时距查询实测重训](score/query_measured_42/matched_original.csv) · [双目标混合重训](score/dual_mixed_42/matched_original.csv) · [双目标实测重训](score/dual_measured_42/matched_original.csv)

内层能拟合严格前缀之后、当前窗口内已实际观测的误差。换代理、延长提前量与增加具备实际梯度的观测目标，均未建立转移到真正未来的独立优势。带权观测损失在共享方向与编码器上的梯度范数相对未来损失，中位数为纯实测 3.65、混合源 12.83，纯实测中位余弦为 −0.17。梯度证据限于各折五个登记步骤。短时目标可以有效改变拟合，故单纯扩大回测拟合预算的优先级降低。下一次机制筛选先检验源留出中同一未来方向的跨独立原件可重复性，并将观测内风险降低与真实未来方向对齐分别计分。 [纯实测梯度原始记录](dual_fit/measured_42/0/dual_signed/train.csv) · [混合源梯度原始记录](dual_fit/mixed_42/0/dual_signed/train.csv)

## 实际发报与复现

正式训练共 **69,120** 次更新。训练和评分复用核对过身份的单轨迹缓存。独立入口在两个参考方案、两个观测采样档各重发一次，合计 16 次原生去噪，未来读取 0 次。与缓存特征重算的最大物理 RMS 差约 5.0×10⁻⁶ m/s。更换采样档时，以实际采样间隔构造相同的过去观测时刻。这里的在线延迟来自少量共享环境运行。 [部署入口](issue_episode.py) · [实测锚回执](online/measured_prefix_42_ridge_signed/receipt.json) · [混合锚回执](online/mixed_prefix_42_ridge_signed/receipt.json) · [训练回执](fits/) · [回测掩码首次失败](smoke_mixed_rate_perturbation_rejected.log) · [评分入口兼容性失败](score_query_mixed_py38_rejected.log)

从本目录执行，训练与发报需要项目原数据、权重与 CUDA。身份记录和已提交的逐帧 CSV 可用于离线复核。每张图有真实的 1–20 帧值，图像比例为 5:2。

```bash
source env.sh
python fit_episode.py --smoke
python fit_episode.py --role mixed
for seed in 42 7 109; do
    python fit_episode.py --role measured --seed "$seed"
done
python fit_episode.py --role mixed --proxy warp --arms ridge_signed ridge_mispaired direct_moment
python fit_support_clocks.py
python fit_horizon_episode.py --role mixed
for role in mixed measured; do
    python fit_causal_query.py --role "$role"
    python fit_dual_objective.py --role "$role"
    python score_followup.py query "$role"
    python score_followup.py dual "$role"
    python issue_episode.py --audit --role "$role"
done
python score_episode.py episode --role mixed --full
python score_episode.py episode --role measured --full
python score_episode.py episode --role measured --seeds 42 7 109
python score_episode.py episode --role mixed --proxy warp --full
python score_episode.py horizon --role mixed --full
python issue_episode.py --role measured --rate 1 --input observed.npy --output corrected.npy
```
