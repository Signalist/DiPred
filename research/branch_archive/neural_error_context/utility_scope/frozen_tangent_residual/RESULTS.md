# 额外切向能否独立修正冻结神经预测

在同一 20→20 协议和原来的一次原生四步下，固定两个已发行、独立评价的点预测，SimpleRes 重训和既有神经点头 `prior_final`。每个窗口上分别评估二者。以真实剩余速度作为监督，学习每个五帧、8×16 空间块的一条附加切向的有符号系数。所有组都去除共同的 Native 和强历史方向，并保持原来窗均场。匹配对照为错时的观测误差切向、普通高斯切向、已发 Native 的确定性方向。纯历史重训采用同容量头和历史场，全路径不运行 DiPred。真实同窗的强历史、经验加权和普通组合继续作为绝对参照。 [方法预登记](PROTOCOL.md)

## 冻结基准后的完整物理 MSE

2,199 个原协议拟合窗和 90 个观察转态拟合窗，独立于 372 和 42 个原始文件留出开发窗。九个匹配头各有 **17,425** 个可训练参数，种子 42，各 600 步。冻结基准在每个比较内逐值相同。尺度、权重、拟合顺序和 20 帧原件随记录保存。初始增量为零，随后内部参数有非零梯度。

| 开发组及底座 | 对固定底座 | 对确定性方向 | 对错时切向 |
| --- | ---: | ---: | ---: |
| 实测转态，SimpleRes 重训 | −0.105% | +0.049% | −0.033% |
| 实测转态，既有神经点头 | +0.006% | +0.003% | +0.012% |
| 热对流转态，SimpleRes 重训 | +0.010% | −0.021% | +0.009% |
| 热对流转态，既有神经点头 | +0.009% | −0.035% | +0.007% |

正值表示整窗 MSE 降幅。实测上的观测误差切向未独立超过确定性与错时，也未提高 SimpleRes 重训。热对流已发行更强基准的变化约为百分之一百分点。改变联合训练方式并锁定底座后，仍未达到预先登记的物理和机制条件。 [SimpleRes 转态配对](fit/42/activity/simple_refit/paired.csv)、[既有神经点头转态配对](fit/42/activity/prior_final/paired.csv)、[原始协议对照](fit/42/canonical/simple_refit/paired.csv)

## 实测的切向空间存在，系数尚无法估计

在实测转态、冻结 SimpleRes 的同一方向上，给每个块的系数配未来真值，完整 MSE 的余量约 **1.70%**。固定已学符号并仅用真值调幅，余量降到 **0.89%**。按每块真值可达改善量加权，已学符号命中率约 **52.2%**。在每个窗口只对实际网络输出乘一个真值最优的非负尺度，整窗余量仅 **0.037%**。因此结果不能由全窗幅值偏小解释。热对流转态的局部真值余量更低，约 0.38% 至 0.44%。这种后验只用于诊断系数，实际推理不会读到任何真值。 [系数诊断的先验定义](COEFFICIENT_DIAGNOSTIC.md)、[转态符号和幅度分解](coefficient_diagnosis/activity/strata.csv)、[原协议符号和幅度分解](coefficient_diagnosis/canonical/strata.csv)

## 独立真实回放

两条冻结神经入口均核验每窗四次去噪。纯历史入口不实例化主干，核验为零次。18 个真实窗口覆盖两域和三个入口。在同一张 A100 上前两条完整切向出场约 459–476 ms，纯历史约 200 ms。训练后的首次评价因推理模式关闭了前向微分而中断，使用原权重复评。独立入口初次用了 SimpleRes 发布端而非登记的监督重训端，改回锁定编码器和归一化后重新核验。 [输入、耗时和漂移](fit/42/online.csv)、[原始评价错误](fit_evaluation_forward_ad_failure.log)、[首轮入口不匹配回执](online_simple_wrapper_mismatch.log)

## 改变输入切向的构造

前一试验给固定方向学习标量。这一分支令网络从二十帧观察及已验证的短回测误差直接预测初始潜变量的切向方向。原生四步的零初值点轨迹保持冻结。两条真实拟合窗口上，真实速度损失经切向路径传回后获得非零梯度。用中央差分核对，方向梯度相对误差约 **0.40%**。原生点与登记结果最大差约 1.5×10⁻⁷。 [新机制登记](LEARNED_PERTURBATION.md)、[真实梯度及四次调用回执](perturbation_smoke.json)

四个头采用相同的训练窗口、真实速度损失和 300 次更新。实测转态上，学习初始切向相对同容量直接网络低 **0.124%** MSE，相对错时回测低 **0.431%**，仍比固定 SimpleRes 高 **0.418%**。热对流转态相对固定 SimpleRes 的变化近零，且仍落后既有较强点头。真实观察入口检查到学习切向和同容量直接组各用四次去噪，纯历史组用零次。 [实际整窗结果](perturbation/42/activity/paired.csv)、[原协议各域](perturbation/42/canonical/paired.csv)、[逐窗口出场核验](perturbation/42/online.csv)

### 等幅的未来辅助诊断

固定模型实际发出的潜变量切向幅度，用真正的未来剩余误差算其在零均值物理输出上的离散伴随。在实测转态，使用相同的逐窗 L2 预算及现有逐点上限，改用真值选出的伴随方向，完整 MSE 可下降 **24.62%**。实际学到的方向使 MSE 增加 **0.42%**，其有符号内积约为同半径上限的 **−0.12%**。热对流转态在相同预算下，真值方向本身只改善约 **1.23%**。这个量是带未来真值的方向诊断，说明这批实测窗口的瓶颈更接近方向估计，不可用来评价部署预测性能。 [等幅协议](ADJOINT_BOUND.md)、[真实逐窗内积和可实现余量](adjoint/windows.csv)

## 在本次原生去噪过程中更新切向

让同一网络在前两次去噪后读取已经算出的当前原生场，再更新导数通道。其余原生步按原顺序推进。四组各用 240 步，同一真速度损失和冻结 SimpleRes。对照包括同一中间场的直接速度修正、用合法观测漂移替代中间场，以及错时的观察回测误差。在实测转态上，使用原生中间场的切向相对同输入直接组低 **0.330%** MSE，相对错时低 **0.431%**，却比只读历史状态的切向控制高 **0.264%**，也仍比固定 SimpleRes 高 **0.067%**。热对流转态比固定 SimpleRes 低 **0.135%**，与同输入直接修正仅差 **0.007%**，并比同窗既有强点预测高 **13.24%**。读取已发中间结果仍未把离线方向余量转化成稳定的强基准优势。 [中间切向登记](PARTIAL_ISSUE.md)、[实测和热对流完整物理 MSE](partial/42/activity/paired.csv)、[原协议 372 个窗口](partial/42/canonical/paired.csv)

现有切向沿三种路径试验，分别固定方向只估系数、在输入前学习方向、在单次去噪的两个中间阶段更新方向。全部使用真实未来监督，未晋级独立确认。在实测转态方向空间仍有余量，本轮的合法选择无法取得有用的符号和相位。下一轮更换科学问题，按整个辅助预报器族留出，检验有符号观察回测中是否有可跨预报器移植的共同误差状态。在已观测的非重叠末段先分开已知候选差异与实际误差迁移，再决定是否投资完整二十帧修正。12 条独立确认记录继续封存。

## 复现

在本目录执行以下命令。首次评价若在训练完成后中断，可调用 `fit_frozen.py --resume-evaluation` 恢复原权重。各真实拟合结果和附加切向的可复算缓存通过代码、现有原始场记录和权重哈希绑定。梯度、真实上界和线上路径使用独立入口。

```bash
source env.sh
python fit_frozen.py
python issue_frozen.py --audit
python coefficient_error.py
python perturbation_smoke.py
python learned_perturbation.py
python issue_perturbation.py --audit
python adjoint_bound.py
python partial_issue.py
python issue_partial.py --audit
python verify_frozen_package.py
python issue_partial.py stage_tangent observed.npy forecast.npy
```

[冻结 SimpleRes 实测转态 20 帧 MSE](fit/42/activity/simple_refit/source_transition_r1_mse.png)、[相对 Native 的完整修正率](fit/42/activity/simple_refit/source_transition_r1_correction.png)、[中间切向的实测整窗曲线](partial/42/activity/source_transition_r1_mse.png)、[最终核验记录](verify.log)
