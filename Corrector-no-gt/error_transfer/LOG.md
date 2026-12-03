# 帧间修正的开发记录

## 单轨迹残差方向门控 · 2026-12-03

固定源训练的方向读出作为当前残差提案。每个物理帧从前一预测残差经中心和四邻域得到传播候选，或在逐帧对照中从当前残差提案作等容量混合。方向门控读取候选与两段原生去噪变化、当前提案的局部余弦关系。提前量、幅值和固定半权对照使用同一传播构造。每个门控架构有 69 个额外参数，连同固定读出总计 **7,105**，容量匹配 Simple 为 7,103。输出继续排除由原生及修正后场逐帧全场调幅形成的子空间。门控辅助标签为实际局部误差下完整释放当前候选的潜在净收益是否为正，整个预测继续以真实未来速度为监督。每组使用 899 个源拟合窗、两个种子各 480 步，60 个源留出窗选模型。种子 42 均选零传播，种子 7 各组均选 120 步。[训练及输入流](single_window_direction_gate.py) · [训练预算](results/single_window_direction_gate_verification.json)

方向递推相对同容量逐帧版，同域开发与历史整窗 MSE 分别低 **0.0011%、0.0027%**，但相对不加传播的同一方向读出仅改善 0.0035%、0.0055%，区间跨零。相对容量匹配 Simple，开发、历史整窗 MSE 分别降 **1.047%、0.372%**，历史区间跨零。两个翼型档案首次和内段起点，方向递推整窗比逐帧版高 **0.0026%–0.0030%**，相对原方向读出高 **0.0030%–0.0046%**。相对容量匹配 Simple 的档案降幅为 **7.15%–7.85%**，整窗仍落后原完整阶段线性读出。[同域配对](results/single_window_direction_gate_paired.csv) · [翼型配对](results/single_window_direction_gate_transfer_paired.csv)

在种子 7 的同一个非零传播候选及相同真实收益标签上，方向门控在 72 个档案起点的 175,104 个有效补丁帧上得到约 **0.2463–0.2464** 的 Brier 损失。相对源留出正例率常数降 **1.78%–1.83%**，相对提前量和范数门控降约 **2.05%–2.26%**。源留出常数为 0.5099，翼型档案上该门控的平均分数仍约 0.510，实际正例率为 0.455–0.464。概率输出尚未跨域校准。[同候选 Brier 配对](results/single_window_direction_gate_transfer_common_brier_paired.csv) · [分箱计数](results/single_window_direction_gate_transfer_common_confidence.csv.gz)

固定同一传播候选，在源留出用实际 MSE 对门控分数进行偏置和斜率校准。方向分数的最优网格斜率为 **0**，与固定门控发布相同；这种校准后的翼型整窗 MSE 相对原方向读出仍高 **0.014%–0.020%**。因此保留方向分数作为潜在收益观测的证据，发布继续使用已验证的完整阶段线性读出。归档评估的 72 个起点属于已研究的 24 条轨迹，单次发布均使用 20 帧实测历史、单轨迹及四次去噪。[源留出强度校准](results/single_window_direction_calibration_selection.csv) · [校准配对](results/single_window_direction_calibration_paired.csv)

```bash
source env.sh
python -m error_transfer.single_window_direction_gate
python -m error_transfer.single_window_direction_gate_transfer freeze
python -m error_transfer.single_window_direction_gate_transfer score
python -m error_transfer.single_window_direction_calibration
```

## 末阶段读出、逐帧调幅与正交误差方向 · 2026-12-03

以固定流动条件读出为起点，重新拟合末阶段内部对比量。等容量最终速度对照将该对比量替换为原生两帧速度差，双方共享原生速度、四帧变化、一帧变化、实测末帧和基础修正。各读出 408 个新系数，同一 899 个源窗拟合，以 60 个源留出窗选岭惩罚。末阶段内部版相对最终速度版在源留出差异约 0.0001%，翼型首次及内段起点的整窗 MSE 高 **0.034%–0.060%**，相对上一轮完整阶段线性版高 **1.34%–1.65%**。固定主干、容量匹配 Simple 和已发布线性入口保持同一 20→20 预算。[末阶段重训](single_window_endpoint.py) · [源内配对](results/single_window_endpoint_paired.csv) · [翼型配对](results/single_window_endpoint_transfer_paired.csv)

将上一轮事后移除 66、33 阶段得到的预测修正，分为与原生时间波动同方向的分量和正交分量。在两组既有翼型档案，原修正相对固定读出的整窗 MSE 降 **15.88%–16.35%**；只保留同方向分量即降 **16.77%–17.31%**；只保留正交分量反使 MSE 升 **0.89%–0.98%**。各档案组的同方向能量比例中位数为 79%–83%，其系数对应压低原生低频时变幅度约 35%–36%。同一个未校准修正使同域开发、历史的整窗 MSE 分别升 **3.37%、6.02%**。源留出在预设离散幅值中选零更新；随后对同一提案做连续二次目标校准，源留出最优系数为 **0.0456**，翼型整窗降幅回落到 **0.95%–0.99%**，同域历史区间跨零。[分解指标](results/single_window_endpoint_transfer_mask_diagnostics.csv.gz) · [末阶段与调幅配对](results/single_window_endpoint_transfer_paired.csv) · [连续校准](results/single_window_endpoint_calibration_paired.csv)

对上一轮完整阶段线性读出也进行更宽的调幅分解。逐帧允许分别缩放原生速度的低频波动和固定修正后的低频波动，再沿时间中心化；将预测修正正交投影到这 40 个方向的张成空间。投影只读取冻结模型的合法输入和输出。翼型中，调幅分量相对固定读出降 **1.61%–1.90%** 整窗 MSE，正交形状分量单独使用使整窗误差升 **0.33%–0.44%**。同域历史的正交形状分量则改善 **0.129% [0.039%, 0.220%]**。当前档案上的完整读出净收益主要来自该幅值空间。[逐帧分解](single_window_stage_amplitude.py) · [整窗配对](results/single_window_stage_amplitude_paired.csv)

在全源正规方程中进一步约束预测修正处于上述幅值空间的正交补。内部特征、阶段速度、最终速度和时序错位四组均 664 个新系数，并按同一源留出低频误差选择正则。内部特征组相对固定读出在源留出降 **0.132%**，历史降 **0.158%**，开发区间跨零；在既有翼型档案的首次和内段起点上反而使整窗 MSE 升 **0.21%–0.32%**。与将旧模型事后投影相比，正交约束重训减少了档案损失，尚未得到可迁移的净增益。现有部署入口保持完整阶段版。所有外部回放单样本只执行原生四次去噪。[约束拟合](single_window_stage_shape.py) · [源内](results/single_window_stage_shape_paired.csv) · [翼型](results/single_window_stage_shape_transfer_paired.csv)

```bash
source env.sh
python -m error_transfer.single_window_endpoint
python -m error_transfer.single_window_endpoint_transfer freeze
python -m error_transfer.single_window_endpoint_transfer score
python -m error_transfer.single_window_endpoint_calibration
python -m error_transfer.single_window_stage_amplitude
python -m error_transfer.single_window_stage_shape fit
python -m error_transfer.single_window_stage_shape freeze
python -m error_transfer.single_window_stage_shape score
```

## 按物理帧重组单轨迹解码贡献 · 2026-12-03

冻结 DiPred 的 99、66、33、0 原生调度。读取 66、33、0 的末层解码，将两组内部通道通过固有输出核映射为与各物理帧一一对应的速度场。两组之和与完整输出经数值核验吻合。使用各阶段完整场和两组贡献之差，在相同八个低频 Patch 方向上直接监督固定同帧读出之后的剩余误差。对照读取同维最终速度及历史、仅各阶段速度及四帧差分，或将 66、33 的物理帧位置错移五帧。神经分支有 764 个可训练参数，线性分支 664 个；新增读出各占一次原生轨迹。线性方案总参数 7,036，现有容量匹配 Simple 为 7,103。[神经拟合](single_window_stage_observer.py) · [全源线性拟合](single_window_stage_linear.py)

神经分支在同一 899 个源拟合窗、60 个留出窗上完成两种子各 480 步。种子 42 各组均选初始零更新，种子 7 各组选 120 步。对齐神经版相对固定同帧读出的翼型整窗 MSE 降 0.076%–0.083%，同域区间跨零。档案整窗优于同结构递推版约 0.002%。同权重错移输入会退化 0.025%–0.032%，错移特征重新训练则略优于对齐神经版。[神经配对](results/single_window_stage_observer_transfer_paired.csv)

线性分支使用全源正规方程拟合，用同一留出集选岭惩罚。相对固定同帧读出，同域开发、历史整窗 MSE 分别降 **0.195%、0.182%**，仅历史区间排除零。相对容量匹配 Simple 分别降 **1.089%、0.391%**，历史区间跨零。冻权后在已使用的两组翼型档案的 72 个观测起点，整窗相对固定同帧读出降 **1.196%–1.566%**、相对最终速度特征降 **1.355%–1.636%**、相对同维阶段速度降 **0.278%–0.379%**。相对容量匹配 Simple 降 **8.656%–9.222%**，相对原始 Simple 降 **10.581%–10.959%**。对齐读出相对固定同帧读出的四帧差分误差降 **1.611%–2.486%**，但相对仅阶段速度读出在多数组的该指标上稍弱。[留出选模](results/single_window_stage_linear_selection.csv) · [同域](results/single_window_stage_linear_paired.csv) · [翼型](results/single_window_stage_linear_transfer_paired.csv)

同权重移除所有内部解码对比量、只保留各阶段完整速度时，档案整窗误差增加约 0.30%–0.34%。事后移除 66 和 33 的全部特征时，整窗相对固定同帧读出则下降 **15.9%–16.4%**。这个大效应来自对同一批翼型档案的组件干预，需要源留出重新选模及独立数据确认。命令行发布完整阶段读出；用实测输入复算档案的速度预测形状为 2×20×32×64，MSE 等指标的最大绝对差约 9.3×10⁻¹⁷。A100 同一次热启动中位耗时为 **9.288 ms**，固定同帧读出 **7.589 ms**；实验采集同时计算对照张量。每个预测保持单轨迹与四次原生去噪。[阶段干预](results/single_window_stage_linear_ablation_paired.csv) · [时间测量](results/single_window_stage_linear_runtime.csv)

```bash
source env.sh
python -m error_transfer.single_window_stage_observer
python -m error_transfer.single_window_stage_observer_transfer freeze
python -m error_transfer.single_window_stage_observer_transfer score
python -m error_transfer.single_window_stage_linear
python -m error_transfer.single_window_stage_linear_transfer freeze
python -m error_transfer.single_window_stage_linear_transfer score
python -m error_transfer.single_window_stage_linear_ablation
python -m error_transfer.single_window_ridge_benchmark --linear-decoder
python -m error_transfer.single_window_ridge_forecast prefix.npy future.npy --arm linear_decoder
```

## 冻结同帧读出后的短历史状态观测 · 2026-12-03

固定已发布的流动条件同帧读出及其所有参数。新观测器使用每个预测帧的原生速度和有符号四帧变化查询实测窗口，将各实测帧速度与相应的有符号变化加权读出。低频状态分支接受实际未来速度相对固定读出的剩余误差监督。四组各有 **708 个可训练参数，7,080 个总参数**。比较前一预测状态的空间递推、当帧空间混合及两者各自的错配实测条件重训。错配保留实测信号的分布并重排查询匹配到的值。复用同一 899 个源拟合窗、60 个源留出窗和两个种子的 480 次更新协议，容量匹配 Simple 为 7,103 参数。种子 42 的四组均选中零更新的初始检查点，种子 7 均选择 120 步。[训练与固定读出](single_window_frozen_observer.py) · [预算与回放](results/single_window_frozen_observer_verification.json)

开发、同域历史的递推版相对固定读出仅改善整窗 MSE **0.00058%、0.00018%**，区间均跨零。相对同容量逐帧版，整窗误差分别高 0.00046%、0.00011%。相对容量匹配 Simple，整窗 MSE 分别降 **0.896%、0.209%**，历史区间跨零。[同域整窗配对](results/single_window_frozen_observer_paired.csv) · [同域低频指标](results/single_window_frozen_observer_low_paired.csv)

在两个已研究翼型面板的首次及内段共 72 个起点，递推版相对固定读出的整窗 MSE 降 **0.044%–0.054%**，四帧速度差分 MSE 降 **0.293%–0.326%**。同容量逐帧版的整窗降幅为 **0.045%–0.055%**；递推相对逐帧的整窗 MSE 高 0.0010%–0.0013%。实测值与其测量帧的正确配对相对错位重训只改善 0.002%–0.003% 的整窗 MSE。同权重改变实测匹配的效果更小。递推版相对容量匹配 Simple 的档案整窗 MSE 降 **7.45%–8.17%**。脉冲核验中种子 7 的前帧状态确实影响邻接 Patch，并由同帧版本保留在原帧。[翼型整窗配对](results/single_window_frozen_observer_transfer_paired.csv) · [低频状态](results/single_window_frozen_observer_transfer_low_paired.csv) · [脉冲及输入](results/single_window_frozen_observer_transfer_verification.json)

所有发布保持单轨迹和四次 DiPred 去噪。同一次 A100 单样本热启动测试的中位延时为容量匹配 Simple 14.843 ms、固定读出 14.833 ms、逐帧观测器 15.217 ms、递推观测器 17.295 ms。现阶段发布继续使用固定读出，观察器保留为状态估计实验。[计时](results/single_window_frozen_observer_runtime.csv)

```bash
source env.sh
python -m error_transfer.single_window_frozen_observer
python -m error_transfer.single_window_frozen_observer_transfer freeze
python -m error_transfer.single_window_frozen_observer_transfer score
```

## 单窗显式低频状态监督 · 2026-12-03

在每个 4×4 Patch 的八个固定低频方向上，估计有符号残差状态。新增两层逐 Patch 编码器读取当前原生速度、原生四帧变化、实测窗口统计、逐帧实测速度及实测四帧变化。空间递推使用前一模型预测状态；逐帧对照以当帧状态使用同一空间核。新增监督直接来自真实未来速度投影，对窗内的低频状态和相邻帧变化分别加权 0.125。每个结构均重训只用完整场 MSE 的对应版本，四组各 **7,040 参数**。保持原 Simple 和历史宽 Simple 参照，并新增 **7,103 参数**的同结构 Simple，用相同 899 个源窗、两个种子、每种子 480 次更新。每个候选按 60 个源留出窗整窗 MSE 选检查点。种子 42 的四组均选初始检查点，种子 7 均选 480 步；第 6 帧局部脉冲在种子 7 的其他 Patch 上产生第 7 帧响应。[训练及推理](single_window_supervised_state.py) · [预算与回放](results/single_window_supervised_state_verification.json) · [状态脉冲](results/single_window_supervised_state_pulse.csv)

相对同容量逐帧版，递推版开发整窗 MSE 降 **0.003%**，同域历史升 **0.010%**。额外状态监督相对同递推结构的仅全场 MSE 训练，在这两组的整窗增益分别为 0.005%、0.001%，区间均跨零。相对新增匹配 Simple，开发降 0.851%，同域历史降 0.180%，历史区间跨零。[同域配对](results/single_window_supervised_state_paired.csv) · [低频残差指标](results/single_window_supervised_state_low_paired.csv)

冻结外部 72 个 20→20 样本后，递推版相对新增匹配 Simple 的翼型整窗 MSE 低 **5.67%–6.33%**，相对原始 Simple 低 **7.66%–8.12%**。递推版相对同容量逐帧版的 MSE 高 **0.008%–0.012%**，相对既有流动条件同帧读出高 **1.75%–1.95%**。状态监督相对同结构的仅全场 MSE 训练，翼型低频误差降 0.19%–0.21%，整窗只降 0.061%–0.064%。翼型复核覆盖同一 24 条已用轨迹的三个观测起点。[整窗配对](results/single_window_supervised_state_transfer_paired.csv) · [低频误差配对](results/single_window_supervised_state_transfer_low_paired.csv)

在同一批翼型样本中交换初始化和联合训练后的读出权重，并分别控制新增状态分支。只保留联合训练后的基础读出，会使 MSE 相对初始化升 **1.08%–1.13%**；把已拟合的状态分支接回初始化读出，整窗 MSE 降 **0.033%–0.050%**。只打乱新编码器中的逐帧实测信号和实测变化时序，整窗变化在 0.004% 以内，区间均跨零。这是同权重和组件交换诊断。保留原同帧发布入口，下一轮先保持同一直接读出，独立训练状态观测分支，避免把基础读出共同漂移误计为状态质量。[组件交换诊断](single_window_supervised_state_factorial.py) · [交换配对结果](results/single_window_supervised_state_factorial_paired.csv)

```bash
source env.sh
python -m error_transfer.single_window_supervised_state
python -m error_transfer.single_window_supervised_state_transfer freeze
python -m error_transfer.single_window_supervised_state_transfer score
python -m error_transfer.single_window_supervised_state_factorial
```

## 单窗条件化传播与误差状态可观测性 · 2026-12-03

从上一轮的同帧空间读出生成八维局部残差系数。传播核根据固定项、一个预测帧余弦项和当前原生速度的两个局部平均分量变化。备用条件只含四个预测帧基函数。学习空间递推、逐点递推、同帧空间混合及对应的提前量对照，每组有 80 个新系数，总参数 6,372。核的局部绝对行和限于 0.65。训练使用相同 899 个源窗，全源线性响应拟合候选，60 个独立源留出窗用实际发布 MSE 选模。两种空间递推均选中零核；逐点递推的留出 MSE 相对零核降低约 0.000012%。同帧和跨帧各组的输入与参数数目匹配，宽 Simple 为 6,291 参数。[实现](single_window_condition_transport.py) · [源留出及系数](results/single_window_condition_transport_selection.csv) · [逐窗核验](results/single_window_condition_transport_verification.json)

冻结后对两组翼型档案的首次与文件内段起点共 72 个实测 20→20 样本复核。流动条件同帧混合相对上一轮同帧空间读出降低 **0.627%–0.778%** 的整窗 MSE，相对同容量仅提前量调制降低 **0.667%–0.798%**。同权重将局部速度条件错移五个预测帧后，正确配对的优势为 0.024%–0.047%。相对原始 Simple，整窗 MSE 降 **9.35%–9.88%**；相对宽 Simple 降 **7.44%–8.20%**。同域开发相对宽 Simple 降 0.902%，同域历史降 0.203%，历史区间跨零。A100 单样本热启动中位数 8.768 ms，宽 Simple 7.786 ms。实测命令行输出为 2×20×32×64，评分复算差小于 8×10⁻¹⁷。[外部配对](results/single_window_condition_transfer_paired.csv) · [同域配对](results/single_window_condition_transport_paired.csv) · [时间测量](results/single_window_condition_transport_runtime.csv)

为定位失败原因，额外固定同帧空间读出，比较同样 80 参数的单步误差状态诊断。从第 2 帧起，诊断分别读取真实前一帧残差、真实第 1 帧残差、模型预测的前一帧残差、或末端实测速差。真实残差投影后减去同一个已预测窗均分量，输出更新只使用更早的物理帧标签，所有对照均保持第 1 帧输出。仅用于离线诊断的真实前帧状态在开发、历史将整窗 MSE 降 **57.61%、57.39%**，真实首帧状态的降幅为 **0.86%、1.70%**。从模型估计状态重新拟合时，源留出选中零更新。用真实前帧拟合的核直接接模型估计，开发、历史的 MSE 分别升 0.049%、0.329%；末端实测速差也无稳定收益。接下来优先从合法观测估计可传播的低频误差分量，训练目标保持实际实测速度和完整残差。[状态诊断](single_window_condition_state_probe.py) · [选模结果](results/single_window_condition_state_probe_selection.csv) · [状态配对](results/single_window_condition_state_probe_paired.csv)

档案复核沿用 24 条已研究过的轨迹，不扩展预测长度。对本地备用域只核了元数据和使用史。相同物理采样间隔的圆柱文件均有既往使用记录；受控圆柱中，粗筛剩余记录已有参考拟合或先前评分记录。未读取这些备用文件的速度场。

```bash
source env.sh
python -m error_transfer.single_window_condition_transport
python -m error_transfer.single_window_condition_transfer freeze
python -m error_transfer.single_window_condition_transfer score
python -m error_transfer.single_window_condition_state_probe
python -m error_transfer.single_window_ridge_benchmark --flow-current
python -m error_transfer.single_window_ridge_forecast prefix.npy future.npy --arm flow_current
```

## 单窗内预测残差状态的空间递推 · 2026-12-03

沿用双速度分量各四个低频 Patch 方向。每帧从合法输入产生有符号残差提案，投影为 8 个系数通道。空间递推用上帧预测系数经中心及四个邻接 Patch 的线性传播，再加当帧提案。两个速度分量共享同编号 Patch 模式的传播权重。传播核的最大绝对行和小于 0.85；时间均值和补空间继续输出完整残差。同容量逐点递推混合前帧同一 Patch 内的系数。逐帧空间对照使用同一空间邻域和当帧提案。三组各有 **6,292** 个参数，宽 Simple 有 6,291 个参数。拟合源为同一 899 窗，留出选择为同一 60 窗。预测第 1 帧以当前模型提案初始化，后续从预测系数递推。[实现](single_window_patch_transport.py) · [预算、权重和同轨迹核验](results/single_window_patch_transport_verification.json)

两种子均从源监督拟合的分解读出初始化，执行相同的 480 次更新。种子 42 三组在源留出均选中初始检查点。种子 7 三组选中第 480 步，对应空间递推核的最大绝对行和为 0.245。保持当帧提案不变，在第 6 帧只扰动一个 Patch，种子 7 空间版的第 7 帧其他 Patch 响应平方和为 0.0691，逐点递推对应值为零。两种子合并，空间版相对逐帧空间对照的整窗 MSE 在开发和历史分别升 0.014%、0.009%。在两个翼型档案首次起点，空间版相对上一轮分解读出分别升 **1.542%、1.399%**；在同权重关闭递推后，MSE 分别低于开启版约 **0.156%、0.147%**。这一差异在文件内段起点也保持。[脉冲响应](results/single_window_patch_transport_pulse.csv) · [同域配对](results/single_window_patch_transport_paired.csv) · [翼型配对](results/single_window_transport_transfer_adam_paired.csv)

另固定已拟合的分解读出，以全源样本拟合 20 个传播参数。正则化线性方程估计相对零核的局部方向，候选均用实际递推后的留出整窗 MSE 选择。空间和逐点递推均选中零核。按同样方法拟合的同帧空间对照选中非零核，留出最大绝对行和为 0.670。相对分解读出，两个翼型档案的首次起点整窗 MSE 再降 **0.664%、0.639%**，同文件内段起点再降 **0.661%、0.638%**。相对宽 Simple，首次分别降 **7.380%、6.774%**，内段分别降 **7.477%、7.163%**；同域开发降 0.875%，历史降 0.184%，历史区间跨零。同帧空间对照在此作为匹配竞争方法，其新增路径使用当帧提案。[全源求解](single_window_transport_tangent.py) · [留出选择](results/single_window_transport_tangent_selection.csv) · [翼型配对](results/single_window_transport_transfer_tangent_paired.csv) · [相对 Simple 的主指标](results/single_window_transport_tangent_frame_simple_paired.csv)

翼型复核的 72 个实测起点来自既有 24 个物理轨迹，两种训练方案各执行 288 次样本级去噪。每条预测用单轨迹和原生四个阶段。同帧空间对照的 A100 单样本热启动中位数为 7.257 ms，宽 Simple 为 6.728 ms。命令行回放输出为 2×20×32×64，指标最大差约 9×10⁻¹⁷。[冻结及输入复核](results/single_window_transport_transfer_tangent_verification.json) · [热启动延时](results/single_window_transport_tangent_runtime.csv)

```bash
source env.sh
python -m error_transfer.single_window_patch_transport
python -m error_transfer.single_window_transport_tangent
python -m error_transfer.single_window_transport_transfer freeze --solver adam
python -m error_transfer.single_window_transport_transfer score --solver adam
python -m error_transfer.single_window_transport_transfer freeze --solver tangent
python -m error_transfer.single_window_transport_transfer score --solver tangent
python -m error_transfer.single_window_ridge_benchmark --frame-spatial
python -m error_transfer.single_window_ridge_forecast prefix.npy future.npy --arm frame_spatial
```

## 单窗均值与帧内变化的独立读出 · 2026-12-03

同一个 Patch 读出保留 6,272 个系数。114 个输入列在窗内恒定，用于预测窗均残差。81 个输入列使用当帧原生速度、四帧增量和实测历史末端趋势，其中部分低频系数按预测帧调制，沿 20 个物理帧中心化后用于预测残差变化。拟合内积的两组交叉块最大绝对值为 1.91×10⁻⁷。部署分别计算两组输出并相加。窗均和帧内变化共同恢复完整残差。四组均使用同样的 899 个源拟合窗和 60 个源留出窗；留出整窗 MSE 选择岭惩罚。匹配对照包含空间梯度、有序字段按能量重排和错配提前量。同权重只错配提前量时，24 个翼型首次窗口的平均预测场最大绝对变化为 1.19×10⁻⁸。[读出与训练](single_window_split_state.py) · [留出选模](results/single_window_split_state_selection.csv) · [干预与回放](results/single_window_split_transfer_verification.json)

相对容量匹配 Simple，开发和同域历史整窗 MSE 分别降 **0.918%、0.198%**，历史区间跨零；相对原随帧读出分别升 **0.077%、0.096%**。相对同一分解的空间梯度重训，同域整窗无清晰收益。[同域配对](results/single_window_split_state_paired.csv)

两个翼型档案首次起点，整窗 MSE 相对 No Corrector 降 **10.145%、9.658%**，相对原始 Simple 降 **8.517%、8.113%**，相对宽 Simple 降 **6.761%、6.174%**。相对原随帧读出，整窗再降 0.192%、0.162%，仅第一组的区间排除零；四帧差分降 1.081%、0.949%。第 1–5 帧分别改善 1.233%、0.881%，第 16–20 帧分别退化 1.482%、1.496%。相对同容量分解空间梯度组，整窗 MSE 分别低 0.567%、0.423%，四帧差分低 5.767%、4.802%。[首次起点配对](results/single_window_split_transfer_paired.csv)

冻结同一组权重后，每文件再取两个由元数据确定的内段实测起点，共 48 个 20→20 样本。两个档案的整窗 MSE 相对宽 Simple 分别降 **6.861%、6.568%**，相对原随帧读出降 0.218%、0.008%；四帧差分相对原随帧读出降 **1.071%、0.841%**。第 1–5 帧改善 1.288%、0.608%，第 16–20 帧退化 1.511%、1.557%。相对同容量分解空间梯度组，整窗 MSE 降 0.635%、0.374%，四帧差分降 5.529%、4.632%。这些起点来自已研究过的轨迹，用于检验同文件内的结果稳定性。现有 98 个翼型文件按既有使用清单核对，72 个已有档案登记，其余 26 个曾用于训练、校准或评估。[内段起点冻结](results/single_window_split_origins_registration.json) · [内段配对及分帧结果](results/single_window_split_origins_paired.csv)

A100 单样本热启动中位数为分解版 7.000 ms、原随帧版 6.838 ms、宽 Simple 6.660 ms。各次推理使用单轨迹和四次原生去噪。[热启动延时](results/single_window_split_state_runtime.csv)

```bash
source env.sh
python -m error_transfer.single_window_split_state
python -m error_transfer.single_window_split_transfer freeze
python -m error_transfer.single_window_split_transfer score
python -m error_transfer.single_window_split_origins freeze
python -m error_transfer.single_window_split_origins score
python -m error_transfer.single_window_ridge_benchmark --split
python -m error_transfer.single_window_ridge_forecast prefix.npy future.npy --arm split_ordered
```

## 单窗随预测帧变化的残差读出 · 2026-12-03

共享读出的两组有符号时间特征改用 4×4 Patch DCT。每组保留两个速度分量各八个低频系数，并将每分量前四个系数分别乘以两个随预测帧变化的余弦基函数。两组输入维度和四组公共场特征保持一致，共 6,272 个训练系数。各岭读出使用相同的 899 个源拟合窗、60 个源留出窗与惩罚选择。宽 Simple 为 6,291 参数，训练样本和留出一致，沿用 480 步监督优化，岭读出以加权正规方程求解。[训练实现](single_window_lead_state.py) · [选模](results/single_window_lead_state_selection.csv) · [权重与回放](results/single_window_lead_state_verification.json)

开发和同域历史的整窗 MSE 相对宽 Simple 分别低 **0.995%、0.294%**，历史区间跨零。相对原始 Simple 分别低 0.930%、0.534%。相对等容量共享读出分别低 0.139%、0.087%，两区间均跨零。相同读出在开发和同域历史分别比同容量逐帧空间梯度对照高 0.056%、0.207% MSE，两区间均跨零。[源内配对](results/single_window_lead_state_paired.csv)

冻结后在两组已研究过的翼型档案分别复核 16 和 8 个文件。相对 No Corrector，整窗 MSE 下降 **9.972%、9.511%**，相对原始 Simple 下降 **8.340%、7.964%**，相对宽 Simple 下降 **6.581%、6.022%**。与共享读出相比，整窗额外降 0.104%、0.036%，两区间均跨零。四帧速度差分 MSE 降 **3.346% [2.878%, 3.822%]、2.933% [2.543%, 3.565%]**。第 16–20 帧 MSE 降 0.876%、1.100%，第 1–5 帧升 1.172%、1.403%。窗均误差也略升，因此整窗收益有限。[冻结清单](results/single_window_lead_transfer_registration.json) · [翼型配对及分段结果](results/single_window_lead_transfer_paired.csv)

相对同容量、同预测帧调制的空间梯度重训，有序组在两个翼型面板的整窗 MSE 低 0.662%、0.451%，四帧差分低 4.893%、4.038%。保持输入场与已拟合权重，只错配调制的预测帧，正确顺序的整窗 MSE 低 0.435%、0.346%。相对以同一错配重训，本结果为 0.394%、0.289%。两组的首次 40 帧数据与既有记录逐文件哈希一致。部署每样本由原生 DiPred 调用四次去噪，A100 热启动中位数为随帧读出 7.470 ms、共享读出 7.326 ms、宽 Simple 7.250 ms。命令行用翼型实测输入复算，输出为 2×20×32×64，指标最大差约 1×10⁻¹⁶。[输入与调用核验](results/single_window_lead_transfer_verification.json) · [延时](results/single_window_lead_state_runtime.csv)

```bash
source env.sh
python -m error_transfer.single_window_lead_state
python -m error_transfer.single_window_lead_transfer freeze
python -m error_transfer.single_window_lead_transfer score
python -m error_transfer.single_window_ridge_benchmark --lead
python -m error_transfer.single_window_ridge_forecast prefix.npy future.npy --arm lead_ordered
```

## 单窗物理帧差分的正则化残差读出 · 2026-12-03

从同样的 31 个拟合源文件取 29 个实测起点，保留旧的 8 个起点作为稀疏训练对照。每个起点只取 20 帧历史与紧邻 20 帧未来。以冻结 DiPred 的单轨迹结果和实测历史构造局部 Patch 输入，其中四组公共特征为当帧原生、原生窗均值、实测窗均值和实测末帧。两组匹配附加特征分别读取原生四帧差及实测末端趋势、按能量排序后的同一组帧差，或当帧原生空间梯度。三个共享线性读出均有 6,272 个系数，源留出选择岭惩罚，直接输出双通道完整 Patch 残差。新增 6,291 参数宽 Simple 在相同 899 个训练窗上重训。部署每预测 20 帧使用四次 DiPred 去噪。本报告的数据准备调用 4,220 次样本级去噪，修正脚本入口前另执行过一次同样的准备。[实现](single_window_ridge_state.py) · [岭参数选择](results/single_window_ridge_state_selection.csv) · [权重及调用核验](results/single_window_ridge_state_verification.json)

第 1–20 帧，有序读出相对原生 DiPred 在开发和历史分别低 **0.739%、0.067%**，历史区间跨零。密集有序读出相对八起点版本分别降低 **0.527%、0.490%**。开发效应集中在 Re 26761 和第 6–10 帧。有序版在开发全场 MSE 与空间梯度对照相差 −0.026 个改善百分点，区间跨零。空间梯度读出相对原生 DiPred 在开发和历史下降 **0.765%、0.263%**，相对等容量宽 Simple 分别降 **0.882%、0.402%**，后者区间跨零。[单窗配对](results/single_window_ridge_state_paired.csv) · [容量补充配对](results/single_window_ridge_state_additional_paired.csv) · [按 Re 和帧段的符号与幅值](results/single_window_ridge_state_by_re_lead.csv)

固定权重后，以两组既有翼型档案的 16 和 8 个文件复核，各只使用最初 20 帧实测速度预测紧邻 20 帧。相对原生 DiPred，有序版的全场 MSE 分别降 **9.877%、9.478%**；相对同一密集源样本训练的宽 Simple 降 **6.483%、5.988%**。相对空间梯度重训，有序版全场 MSE 分别额外降 **0.662%、0.578%**，四帧差分 MSE 降 **2.919%、2.352%**。相对乱序重训，全场分别降 0.439%、0.429%。这两个面板沿用档案的既有使用史，当前读出及对照均只在原源工况拟合和选模。[冻结清单](results/single_window_ridge_transfer_registration.json) · [外部配对](results/single_window_ridge_transfer_paired.csv)

在同一权重和同一输入上，各自只把原生四帧差特征循环提前或延后 5 个物理帧。正确对齐的整窗 MSE 在旧面板分别低 **1.404%、0.666%**，在追加面板分别低 **1.525%、0.493%**。四个对照的第 11–15 帧也改善，且该帧段的移动在原窗口范围内。窗均误差在此干预中没有变化，差别来自窗内变化。A100 单样本热启动中位耗时为有序版 7.184 ms、宽 Simple 7.119 ms、原生版 6.741 ms。[同权重物理时间对齐及公平 Simple 区间](results/single_window_ridge_alignment_paired.csv) · [温启动计时](results/single_window_ridge_state_runtime.csv)

```bash
source env.sh
python -m error_transfer.single_window_ridge_state
python -m error_transfer.single_window_ridge_transfer freeze
python -m error_transfer.single_window_ridge_transfer score
python -m error_transfer.single_window_ridge_alignment
python -m error_transfer.single_window_ridge_benchmark
python -m error_transfer.single_window_ridge_forecast prefix.npy future.npy --arm ordered
```

## 单窗末端解码特征的匹配读出 · 2026-12-03

每个样本只提供连续 20 帧实测速度。一次原生去噪同时保留标签 33、0 的去噪输出和最后一层解码头的输入特征。对照只使用同次最终速度及其时间差分。三个条件都接收相同的完整实测和原生速度字段，使用相同 6,329 参数读出、两种子、480 次更新与源留出选模。每路双标签保存的 48×16×32 特征共 192 KiB 每样本，实验采集用 1,616 次样本级去噪，部署每个样本为 4 次。同权重将潜特征换成同文件另一实测起点进行对齐诊断。实时读取与缓存回放一致。[实现](single_window_decoder_probe.py) · [采集及重放](results/single_window_decoder_probe_verification.json)

相对同容量最终速度读出，潜特征版开发、历史整窗 MSE 分别升 **0.141%、0.234%**，两区间均跨零。相对原生 DiPred，开发升 0.048%，历史升 **1.075%** [0.911%, 1.525%]。使用标签 33 和 0 的去噪输出，相对最终速度读出的 MSE 在历史低 0.479%，在开发高 0.148%。同权重替换潜特征时，正确对齐在开发 MSE 上改善 0.177%，历史区间跨零。[逐窗和配对结果](results/single_window_decoder_probe_paired.csv)

```bash
source env.sh
python -m error_transfer.single_window_decoder_probe
```

## 单窗显式有符号增量与四帧变化监督 · 2026-12-03

在相同的 20 帧观测和 20 帧目标上比较两个变量。训练目标在全场 MSE 上加权 0.25 的四帧差分误差。结构对照另用递推读出有符号逐帧增量，沿帧积分，去掉该积分的窗均，再加上从当前输入估计的均值系数。增量尺度按 19 个步长的平方根归一。合成核验中，给定真实增量和窗口均值可恢复任意系数轨迹。增量版、普通系数版、逐点与逐帧增量读出保持相同参数量，两个种子均执行 480 次更新。选模统一使用留出源的整窗 MSE。[实现](single_window_increment.py) · [调用及权重](results/single_window_increment_verification.json)

相对同目标的宽 Simple，空间增量版的开发整窗 MSE 升 0.047%，区间跨零，四帧差分误差升 0.335% [0.010%, 0.640%]。历史整窗 MSE 降 0.272% [0.204%, 0.459%]，四帧误差区间跨零。只用全场监督的积分版相对原空间版在开发、历史分别降 0.055%、0.253%。空间积分版相对同目标的逐点积分在历史 MSE 升 0.116%，开发差值区间跨零。原生 DiPred 在历史整窗仍优于本轮空间积分版约 0.312%。[单窗配对及相邻帧差分](results/single_window_increment_paired.csv)

```bash
source env.sh
python -m error_transfer.single_window_increment
```

## 单窗 20 帧到 20 帧 · 2026-12-03

每个样本只提供连续 20 帧实测速度，以紧邻的后 20 帧为监督。对同一实测输入生成一次原 DiPred 轨迹，在各个 Corrector 之间共用。五组各完成 480 次参数更新、每步四样本。按 Re 和文件配对比较，检查点只用留出源选择。拟合源有 248 个输入窗，留出源 60 个，开发和历史各 48 个。每窗按 99、66、33、0 去噪，单窗实际入口与评分重放核对通过。[训练实现](single_window_residual.py) · [窗口、权重和调用核验](results/single_window_residual_verification.json)

开发第 1–20 帧，空间版相对匹配 Simple 降 **0.010%** [−0.163%, 0.254%]，相对逐点重训升 **0.043%** [−0.025%, 0.217%]，相对原 DiPred 升 **0.103%**，区间跨零。历史复核相对匹配 Simple 降 **0.048%**，区间跨零，相对原 DiPred 升 **0.426%** [0.277%, 0.607%]。两组的四帧差分相对匹配 Simple 均无明确改善。单窗入口使用实测样本核对输出为两个速度分量和 20 帧。[配对结果及四段五帧误差](results/single_window_residual_paired.csv) · [推理入口](single_window_forecast.py)

```bash
source env.sh
python -m error_transfer.single_window_residual
python -m error_transfer.single_window_forecast prefix.npy future.npy --arm spatial --seed 42
```

## 后窗发布加权下的匹配空间递推 · 2026-12-03

空间、逐点和逐帧模型从相同初始张量和源样本重训，每臂 6,231 参数，后续可微窗的全场发布损失统一乘 1.5。比较对象是同目标、同算力的 6,291 参数 Simple。空间和逐点保留旧状态，逐点仅允许中心 Patch 接收旧状态，三个版本均读取当前窗口邻域。保留同权重点化和逐帧化干预。[训练](late_release_patch_state.py) · [匹配评估](score_late_release_patch_state.py)

在读速度场前按文件身份封存额外翼型面板。8 个文件覆盖 7 个 Re，排除前四个翼型面板及已计入风险训练、评分或迁移记录的文件，按 0.02 秒取样。本组保留已有开发或校准角色；Re 组已在过往研究中出现。本次冻结对照将按完整文件保留，按 Re 聚类自助采样。[封存面板](results/prospective_foil_release_cohort.json)

各臂双种子训练分别执行 29,648 和 31,120 次样本级去噪，每种子前后各类监督窗总数为 780，其中 420 个后窗加权。在真实第二窗的当前驱动上扰动旧状态，空间版在后续帧产生邻域响应，逐点干预只改变原 Patch，逐帧干预在首帧之后不保留扰动。[预算及脉冲 42](results/late_release_patch_state_42_audit.json) · [预算及脉冲 7](results/late_release_patch_state_7_audit.json)

开发第 21–200 帧，相对匹配 Simple 降 **2.354%** [1.146%, 4.246%]，相对逐点重训降 0.453% [−0.075%, 1.478%]，相对逐帧重训降 0.908% [0.158%, 2.229%]。源留出相对匹配 Simple 降 0.859%，区间跨零。开发第 401–800 帧相对匹配 Simple 升 **2.928%** [0.447%, 5.605%]。[开发及源留出](results/late_release_patch_state_42_7_paired.csv)

旧翼型档案第 21–200 帧，相对匹配 Simple 降 **1.629%** [0.998%, 2.278%]，相对原无限幅空间版降 0.522% [0.324%, 0.739%]。空间相对逐点、逐帧重训分别降 **4.417%、9.301%**，比同权重点化、逐帧化分别降 **1.874%、2.876%**。相对逐点重训的 4.417 个百分点中，4.377 来自主干在各自发布历史上的差异，0.040 来自直接修正收益差。相对逐点重训的四帧差分 MSE 升 6.839%，整场净收益集中于较慢误差项。[旧档案跨 Re 配对](results/late_release_patch_state_external_42_7_paired.csv)

追加面板在评分前冻结权重和比较设置。第 21–200 帧，相对匹配 Simple 降 **1.616%** [0.567%, 2.532%]，相对逐点重训降 **4.428%** [3.880%, 4.949%]，7 个 Re 的均值均优于逐点。相对普通 Simple 降 2.882%，相对原无限幅空间版降 0.302%。第 201–400 帧相对匹配 Simple 降 **4.190%** [2.331%, 5.738%]，相对逐点重训降 2.511%。第 401–800 帧相对匹配 Simple 升 1.775%，区间跨零；Re 6093 和 7656 的两个文件分别升 25.64% 和 12.51%。第 21–200 帧的四帧差分相对匹配 Simple 无明确改善。追加面板共执行 17,920 次样本级去噪。[模型冻结](results/prospective_foil_release_registration.json) · [追加面板](results/prospective_foil_release_paired.csv) · [逐窗及输入核验](results/prospective_foil_release_verification.json)

推理入口复跑两个种子合计 960 个窗口，每窗 99、66、33、0 四步，逐窗 MSE 最大绝对差约 2.33×10⁻¹⁰。A100 单样本 200 帧耗时约 101 ms，匹配 Simple 约 68–69 ms，同场原无限幅空间版约 101 ms。[部署核验](results/late_release_patch_state_forecast_verification.json) · [计时](results/gated_patch_state_interleaved_runtime_plus_late_release.csv)

```bash
source env.sh
for seed in 42 7; do python -m error_transfer.late_release_patch_state --seed "$seed"; done
python -m error_transfer.score_late_release_patch_state
python -m error_transfer.score_late_release_patch_state --external
python -m error_transfer.prospective_foil_release cohort
python -m error_transfer.prospective_foil_release freeze
python -m error_transfer.prospective_foil_release score
python -m error_transfer.verify_patch_forecast --late-release
python -m error_transfer.benchmark_gated_patch --late-release
python -m error_transfer.gated_patch_forecast prefix.npy prediction.npy --late-release --horizon 200
```

## 监督冻结 DiPred 的下一窗原生误差 · 2026-12-03

在真实多窗展开的正常发布损失之外，从第二个可微窗起，加权 0.5 的原生预测 MSE。原生调用沿模型自身发布的历史运行，由该损失通过冻结 DiPred 回传到前窗发布。匹配对照仅给同一批后窗的修正后 MSE 加相同权重。增量模型和宽 Simple 分别训练两种目标，保留相同样本、步数、优化器、源选择规则和部署入口。使用源中的实际两窗核验，梯度到达前窗发布和增量提案，后窗直接发布没有接入原生辅助损失，检查过程实际调用八次原生去噪。[训练实现](native_feedback_loss.py) · [梯度核验 42](results/native_feedback_loss_42_gradient.json) · [梯度核验 7](results/native_feedback_loss_7_gradient.json)

四臂每种子均训练 360 次更新、780 个监督窗，其中 420 个后窗使用辅助损失。两个种子每臂分别执行 29,648 和 31,120 次样本级训练去噪。相对增加后窗发布权重，原生监督使开发第 21–200 帧的增量版 MSE 升 **0.134%** [0.040%, 0.221%]，宽 Simple 降 0.160%，区间跨零。外部档案主区间，增量版和宽 Simple 的 MSE 分别升 **1.093%、1.839%**，各自在自主历史上的后续原生误差也更高。增加后窗发布权重使宽 Simple 的外部主区间 MSE 比其普通训练版本低 **1.196%** [0.965%, 1.427%]。原无限幅空间版相对这一更强宽 Simple，开发和外部 MSE 分别低 **2.504%、1.113%**。相同后窗发布目标下，显式增量版相对宽 Simple 在开发低 3.869%，外部高 1.975%。[开发及源留出](results/native_feedback_loss_42_7_paired.csv) · [外部复测](results/native_feedback_loss_external_42_7_paired.csv)

在同一合法历史上替换一次发布，量化由该发布诱发的下一窗原生误差。外部相对等权增加后窗发布损失，原生监督的增量版和宽 Simple 分别使下一窗原生 MSE 升 **0.048%** [0.017%, 0.074%] 和 **0.173%** [0.150%, 0.193%]。相对各自普通训练版，下一窗原生 MSE 分别降 0.399%、0.108%。因此原生监督能改变后续轨迹，后窗发布损失的匹配对照在这项干预中也有更好的外部结果。最终干预回放用 12,800 次样本级去噪，汇总列修复前另执行过同样规模的回放。[同历史结果](results/native_feedback_intervention_paired.csv) · [调用核验](results/native_feedback_intervention_audit.json)

```bash
source env.sh
for seed in 42 7; do python -m error_transfer.native_feedback_loss --seed "$seed"; done
python -m error_transfer.score_native_feedback_loss
python -m error_transfer.score_native_feedback_loss --external
python -m error_transfer.native_feedback_intervention
```

## 同一 Corrector 内独立输出窗均系数和有符号变化 · 2026-12-03

用当前窗口完整的合法驱动直接预测四个窗均系数。对逐物理帧积分所得系数去除其窗均，再加上直接读出的均值。补空间继续学习完整残差，训练保留各模型自主历史和全速度场监督。匹配重训包含逐点增量和空间隐状态两臂，每臂 6,231 参数、360 次更新、两个种子的实际训练去噪分别为 29,648 和 31,120 次。合成扰动改变有符号变化，窗均系数保持一致。两窗梯度从后窗损失到达前窗发布和增量提案权重。[模型](centered_patch_rate_state.py) · [预算与梯度](results/centered_patch_rate_state_42_audit.json)

开发第 21–200 帧，相对同容量 Simple 降 **0.430%** [0.032%, 0.913%]，相对原增量版升 **3.935%** [2.260%, 8.071%]，相对同结构逐点重训升 **0.528%** [0.092%, 1.930%]。第 401–800 帧比同容量 Simple 升 **1.961%** [0.875%, 3.060%]。外部档案主区间比同容量 Simple 升 **2.416%** [1.737%, 3.115%]，比原增量版升 0.048%，区间跨零。外部相对 Simple 的四帧差分误差仍降 **1.461%**，相对此前增量版升 **2.023%**。分离输出的训练方式未消除先前观察到的反馈退化，保留此前两种已验证实现作为比较。[开发及留出源](results/centered_patch_rate_state_42_7_paired.csv) · [外部跨 Re 配对](results/centered_patch_rate_state_external_42_7_across_re_paired.csv)

```bash
source env.sh
for seed in 42 7; do python -m error_transfer.centered_patch_rate_state --seed "$seed"; done
python -m error_transfer.score_centered_patch_rate_state
python -m error_transfer.score_centered_patch_rate_state --external
```

## 原空间版与增量版的窗均和窗内修正交换 · 2026-12-03

把两个冻结模型对同一原生窗的修正分为窗均和去均值两项。完整四臂包含两个原模型和两个交叉组合。每个交叉组合都只调用一次 DiPred，同时读取两个冻结 Corrector，本实验用于诊断。除四臂各自闭环 200 帧，还在已发布 20 或 140 帧时使用共同历史替换一次修正，接下来 40 帧使用同一个原空间模型。整个诊断用 23,040 次样本级去噪，纯版本逐窗 MSE 与此前记录相差至多 3.4×10⁻²¹。[逐窗及调用核验](results/patch_rate_exchange_audit.json)

外部复测主区间，以原空间版为基准，仅交换窗均、仅交换窗内变化、完整增量版分别使 MSE 升 **3.524%、1.296%、4.772%**。闭环交互为 +0.048 个改善百分点，区间跨零。完整增量版相对原空间版的四帧差分改善 1.147%，只换窗均已改善 1.201%，只换窗内变化为 0.067%，区间跨零。开发集两种交换单独分别贡献 +0.763、−0.341 个百分点，组合得到 +1.455%，交互为 +1.033 个百分点 [0.695, 2.023]。共同历史下当窗 MSE 两项正交可加，后续发布则同时受原生预测和闭环历史影响。[因子配对结果](results/patch_rate_exchange_paired.csv)

```bash
source env.sh
python -m error_transfer.patch_rate_exchange
```

## 显式系数增量 · 开发训练 · 2026-12-03

保留 4 个无幅值上限的残差系数和 4 个逐物理帧增量。先由旧状态与当前驱动更新增量，再将其加到旧系数，最后用当前提案修正系数水平。逐点重训只允许本 Patch 读取旧状态，保留当前驱动的邻域感受野。等容量隐状态对照从相同张量初始化，保留隐通道更新和门控，系数转移中省去增量加法。三臂各 6,231 参数、360 次更新、两种子分别 29,648 和 31,120 次训练去噪。合成脉冲验证了增量实际进入系数，并且逐点版的旧状态影响停留在本 Patch。[训练和结构](patch_rate_state.py) · [预算及梯度核验](results/patch_rate_state_42_audit.json)

开发第 21–200 帧，相对原始 Simple 和同容量 Simple 分别降低 MSE **4.219%、4.200%**，比原无限幅空间模型额外降 **1.455%** [0.989%, 2.679%]，比等权重初始化的隐状态重训降 **1.297%** [0.696%, 2.116%]，比增量逐点重训降 **0.769%** [0.542%, 1.440%]。同权重改成隐状态更新或逐点更新，完整模型的 MSE 优势分别为 4.189%、3.032%。留出源相对同容量 Simple 仅降 0.374%，相对旧空间模型升 0.762%，两区间均跨零。开发第 401–800 帧相对匹配 Simple 降 0.488%，区间跨零。开发四帧整场差分相对逐点重训降 0.100%，相对隐状态重训及旧空间模型的区间跨零。[开发和留出源](results/patch_rate_state_42_7_paired.csv)

冻结两种子权重，与源内匹配对照一起登记用于历史测试及外部档案重放。[冻结清单](results/frozen_patch_rate_state_registration.json)

冻结历史第 21–200 帧，相对原始 Simple 降 **3.373%** [2.656%, 4.238%]，相对同容量 Simple 降 **3.047%** [2.245%, 4.103%]。相对原空间模型升 0.114%，相对等容量隐状态重训升 0.760%，相对逐点重训降 0.550%，三个区间均跨零。第 401–800 帧相对同容量 Simple 降 **2.800%** [1.447%, 4.001%]，相对逐点降 **1.693%** [0.096%, 3.176%]，相对原空间模型降 1.302%，区间跨零。三个新臂在冻结历史组共用 23,040 次样本级去噪。[冻结历史结果](results/frozen_patch_rate_state_historical_42_7_paired.csv)

外部档案诊断复测，相对同容量 Simple 的主区间 MSE 升 **2.367%** [1.807%, 2.917%]，四帧差分 MSE 降 **3.415%** [2.172%, 4.689%]。相对原空间模型完整 MSE 升 4.772%，其中 −4.860 个改善百分点来自窗均误差，窗内波动贡献 +0.088 个百分点。开发集对应的总改善 1.455 个百分点中，窗均贡献 1.440 个百分点。复测每个 Re 一个文件，配对区间跨 Re 重采样，三个新臂共用 3,840 次样本级去噪。[外部跨 Re 配对](results/frozen_patch_rate_state_external_42_7_across_re_paired.csv)

增量版 200 帧的 A100 单样本中位耗时为 103.24 和 104.64 ms，原空间版为 94.04 和 94.71 ms，同容量 Simple 为 63.79 和 64.45 ms。部署入口的两个种子从实测前缀各滚动 480 个窗，每窗严格执行 99、66、33、0 四步，逐窗 MSE 与评分最大绝对差为约 2.33×10⁻¹⁰。[耗时](results/gated_patch_state_interleaved_runtime_plus_rate.csv) · [部署核验](results/patch_rate_state_forecast_verification.json)

```bash
source env.sh
for seed in 42 7; do python -m error_transfer.patch_rate_state --seed "$seed"; done
python -m error_transfer.score_patch_rate_state
python -m error_transfer.frozen_patch_rate_state freeze
python -m error_transfer.frozen_patch_rate_state historical
python -m error_transfer.frozen_patch_rate_state external
python -m error_transfer.summarize_external_moving_patch --rate
python -m error_transfer.verify_patch_forecast --rate
python -m error_transfer.benchmark_gated_patch --rate
python -m error_transfer.gated_patch_forecast prefix.npy prediction.npy --rate --horizon 200
```

## 晚窗残差变化的基底覆盖与合法读出 · 2026-12-03

在冻结空间模型实际到达的历史上，采集已滚动 20、180、380、580 帧后的单轨迹原生预测。以实测速度减该次原生预测，比较现有秩四物理残差基底和既有源内相邻帧差分基底。四个主角度余弦都大于 0.997。开发第 381–400 和 581–600 帧合计，换用差分基底使四帧残差变化能量覆盖率改变 **−0.061 个百分点** [−0.225, 0.748]。两基底在开发每个晚窗覆盖约 84.5%–84.8%，逐帧真值最优秩四覆盖约 86.6%–86.8%。[基底覆盖](results/late_patch_dynamics_probe_coverage.csv)

只用 31 个拟合源文件训练三个同容量读出。有序版使用历史和原生速度的物理帧增量，排序版用历史能量排序后的对应输入，只用原生版以完整原生窗的局部均值和标准差替代历史。开发晚窗物理坐标的有序版、只用原生版相对零变化分别降低四帧变化 MSE **3.056%、3.094%**，有序版相对排序版多降 0.153 个百分点，区间跨零。在 13 个留出源文件，相对零变化分别降 **0.639%、0.759%**，区间均跨零。原发布在同一坐标已有的改善约 0.147 个百分点，读出结果属于共享历史上的离线诊断。最终带全部对照的采集与初次采集各执行 10,440 次样本级去噪。[配对区间](results/late_patch_dynamics_probe_paired.csv) · [起点与成本](results/late_patch_dynamics_probe_verification.json)

```bash
source env.sh
python -m error_transfer.late_patch_dynamics_probe
python -m error_transfer.summarize_late_patch_dynamics_probe
```

## 同预算重分配自主滚动深度 · 2026-12-03

比较同一空间递推模型的短预热和晚预热训练，预热时使用模型发布历史。保留每次更新的监督反传深度、源文件和起点、360 次更新及总预热步数。短组最晚在已发布 160 帧后开始监督，晚组的两个种子分别有 24、25 次更新在已发布至少 400 帧后开始，最晚到 640 帧。晚组同时训练等容量逐点递推和宽 Simple。各臂每种子实际训练去噪数为 29,648 和 31,120，部署协议相同。[预算核验 42](results/unbounded_patch_rollout_curriculum_42_audit.json) · [预算核验 7](results/unbounded_patch_rollout_curriculum_7_audit.json)

匹配短组后，晚窗空间组在开发第 21–200 帧 MSE 升 **1.192%** [0.480%, 2.911%]，留出源升 **1.194%** [0.194%, 2.148%]。开发第 401–800 帧两种子分别升 4.446% 和降 4.265%，合并只降 **0.046%** [−2.514%, 1.726%]。晚训空间相对同晚训 Simple 在第 21–200 帧降低 **1.934%**，第 401–800 帧降低 1.480%，后段区间跨零。相对同晚训逐点重训，后段降低 2.985% [1.313%, 4.367%]，相对已有正常训练的公平宽 Simple 则升 0.433%，区间跨零。继续保留原空间模型用于主比较。[双种子闭环结果](results/unbounded_patch_rollout_curriculum_42_7_paired.csv)

```bash
source env.sh
for seed in 42 7; do python -m error_transfer.unbounded_patch_rollout_curriculum --seed "$seed"; done
python -m error_transfer.score_unbounded_patch_curriculum --seeds 42 7
```

## 共同历史上的单窗替换 · 2026-12-03

从各自自主滚动的空间模型和同容量 Simple 历史出发，在已发布 20、180、380、580 帧时共用当前原生预测，只替换接下来的一次修正，然后每组均用同一空间模型继续预测 60 帧。包含逐点重训、同权重逐点更新，以及在逐点模型上取空间与逐点的修正差，只施加窗均或窗内变化的两个诊断分支。两个种子在开发 12 个文件和留出源 13 个可达 800 帧的文件共用 40,800 次样本级诊断去噪。[配对结果](results/unbounded_patch_intervention_paired.csv) · [权重、起点和调用核验](results/unbounded_patch_intervention_verification.json)

开发集在空间模型的自主历史上，第 381–400 帧用空间修正代替逐点重训，当窗 MSE 改善 0.099%，后续 60 帧升高 0.095% [0.052%, 0.140%]。第 581–600 帧把空间修正换成同容量 Simple 后，统一尾段的 MSE 更低，原空间修正相对 Simple 的尾段 MSE 升高 0.365% [0.187%, 0.494%]。同一时段，只在逐点上加空间差值的窗均部分，开发集的两种历史分别降低后 60 帧 MSE 0.105%、0.092%，窗内变化部分分别升高 0.228%、0.170%。留出源的窗均收益方向一致，变化部分的区间跨零。晚期修正存在当窗损失与随后主干误差分离的情况，且作用随进入该窗的历史而变化。[干预全表](results/unbounded_patch_intervention_paired.csv)

```bash
source env.sh
python -m error_transfer.unbounded_patch_intervention
```

## 无幅值限制的逐点递推重训 · 2026-12-03

将旧状态卷积限制在原 Patch，旧状态对应的非中心权重读取当前帧邻域特征，保留参数量与当前帧感受野。两臂从相同权重开始，每臂 6,231 参数、360 次更新，两个种子的样本级训练去噪分别为 29,648 和 31,120。固定输入时，旧状态脉冲经空间递推改变邻 Patch，经逐点递推只改变本 Patch。两个种子合计为新增重训与同权重逐点干预重放 39,680 次样本级去噪。[冻结清单](results/unbounded_patch_point_registration.json) · [预算与脉冲核验](results/unbounded_patch_point_verification.json)

第 21–200 帧，空间模型相对同结构逐帧重训降低开发与冻结历史 MSE **1.208%、1.137%**。相对逐点重训，边际降幅为 **0.225%** [−0.089%, 0.811%] 和 **0.724%** [0.301%, 1.446%]。同权重改成逐点更新造成 **1.742%、2.668%** 损失。逐点重新训练仍保留相对同容量 Simple 的 **2.566%、2.451%** 降幅。历史集空间相对逐点的窗均误差降 1.452%，窗内波动误差升 0.034%，四帧差分区间跨零。第 401–800 帧，空间相对逐点降低开发 MSE 1.191% [0.203%, 2.476%]，历史为 4.071% [−0.546%, 8.595%]，相对同容量 Simple 分别为 −0.965% 与 +1.517%，两区间都跨零。[匹配配对评分](results/unbounded_patch_point_42_7_paired.csv)

对开发 800 帧轨迹重放并还原每窗主干误差。第 21–200 帧，相对同容量 Simple 的 3.321 个 MSE 改善百分点，由实际闭环历史上的主干差异贡献 3.182 个百分点，当窗修正的直接收益差贡献 0.139 个百分点。第 401–800 帧这两项是 −1.008 和 +0.043，均以同容量 Simple 的已修正 MSE 为分母。该配对是各模型自主历史上的代数分解。同一历史下换用其他修正器的效果仍需干预复核。[闭环差值分解](results/unbounded_patch_feedback_42_7_paired.csv)

```bash
source env.sh
for seed in 42 7; do python -m error_transfer.unbounded_patch_point --seed "$seed"; done
python -m error_transfer.score_unbounded_patch_point freeze
python -m error_transfer.score_unbounded_patch_point score
python -m error_transfer.unbounded_patch_feedback
```

## 将有符号系数与有界隐状态分开更新 · 2026-12-03

从相同初始权重重新训练。前四个显式系数直接读取线性提案，后四个隐通道继续采用 tanh。状态保留门仍混合上一物理帧与当前提案。其余网络、参数、损失、采样与训练预算均与有界门控模型匹配。两个种子每臂各执行 29,648 和 31,120 次样本级训练去噪。重新限制同一权重的显式系数可运行相同的前向运算，初始化一致性和回夹等价经合成数据验证。[实现和匹配训练](unbounded_patch_state.py)

开发第 21–200 帧，解除限幅的空间模型比原始 Simple 降低 **2.805%** [1.577%, 5.360%]，比等容量 Simple 降低 **2.786%**，比同结构无限幅逐帧重训降低 **1.208%** [0.293%, 2.811%]，比有界空间模型降低 **0.517%** [0.154%, 1.777%]。相同权重恢复限幅后，原版优势为 0.288% [0.230%, 0.331%]。三个留出源 Re 相对原始 Simple 为 +1.317%，相对有界空间为 −0.036%，两区间均跨零。开发长时第 401–800 帧相对原移动系数模型 MSE 升高 2.341% [0.114%, 4.184%]。[开发与留出源](results/unbounded_patch_state_42_7_paired.csv)

历史原测试组在冻结后单独评分。第 21–200 帧相对原始 Simple、等容量 Simple、无限幅逐帧重训的 MSE 降幅分别为 **3.483%、3.158%、1.137%**。比有界空间模型降低 0.172%，比旧移动系数模型降低 1.756%。第 401–800 帧相对旧移动系数模型升高 3.270%，区间跨零。这批文件没有参与本模型拟合或选模，仍保留旧项目使用史。沿用同批次、同起点冻结对照的既有逐窗误差，单独回放新模型、新逐帧对照和同权重回夹，2026-12-03 的新历史评价另执行 23,040 次样本级去噪。[冻结清单](results/frozen_unbounded_patch_registration.json) · [历史验证](results/frozen_unbounded_patch_42_7_paired.csv)

用于发现范围限制的外部档案上，第 21–200 帧相对原始 Simple 为 **+1.841%** [0.984%, 2.693%]，相对有界空间模型 **+1.808%** [1.135%, 2.512%]，相对同权重回夹 **+1.182%**。与同结构无限幅逐帧重训相比降低 8.441%，与既有移动系数模型近乎持平。相对有界空间模型的 1.808 个 MSE 百分点中，1.701 来自窗均值，0.107 来自窗内波动；物理四帧差分的整场 MSE 降低 0.971%。该档案结果属于范围诊断后的复测。[外部诊断复测](results/unbounded_patch_transfer_probe_42_7_paired.csv)

在相同交错计时中，解除限幅版 200 帧单样本的 A100 中位耗时为 103.8、112.8 ms，移动系数版为 157.5、166.6 ms。推理入口从一次 20 帧观测重放两种子的 960 个 20 帧窗，核对每窗去噪序列 99、66、33、0，逐窗 MSE 与评分的最大绝对差约 2.33×10⁻¹⁰。[计时](results/gated_patch_state_interleaved_runtime_plus_unbounded.csv) · [推理核验](results/unbounded_patch_state_forecast_verification.json)

```bash
source env.sh
for seed in 42 7; do
  python -m error_transfer.unbounded_patch_state fit --seed "$seed"
  python -m error_transfer.unbounded_patch_state score --seed "$seed"
  python -m error_transfer.unbounded_patch_transfer_probe --seed "$seed"
done
python -m error_transfer.unbounded_patch_transfer_probe --summary 42 7
python -m error_transfer.frozen_unbounded_patch score
python -m error_transfer.benchmark_gated_patch --unbounded
python -m error_transfer.verify_patch_forecast --unbounded
python -m error_transfer.gated_patch_forecast prefix.npy prediction.npy --unbounded --horizon 200
```

## 门控状态的外部复核与表示范围 · 2026-12-03

在已登记的 16 个外部翼型文件上，以旧档案的单文件批次从 20 帧观测各自主滚动 800 帧。裸 DiPred 误差与原档案在重放容差内一致。按每个名义 Re 的文件配对，第 21–200 帧的门控空间版相对等容量 Simple 改善 **0.496%** [−0.103%, 1.119%]，相对原始容量 Simple 为 **+0.034%** [−0.428%, 0.545%]。相对同容量逐点与逐帧重训则分别改善 **2.873%、7.132%**，16 个文件逐一改善。空间门控版相对旧移动系数模型退化 **1.884%** [1.104%, 2.737%]；相对原始容量 Simple 的第 401–800 帧为 −2.532%，区间跨零。历史和外部档案有早期使用记录，本阶段冻结的模型与对照只在源文件拟合和选模。[评估登记](results/frozen_gated_patch_external_registration.json) · [外部配对](results/frozen_gated_patch_external_42_7_across_re_paired.csv)

原门控把显式系数和隐状态共同送进 tanh 提案，每个系数更新都是旧状态和 [-1,1] 内提案的逐元素凸组合。因而以卷积初值出发，后续每个系数的绝对值至多为 max(1, |a₀|)。沿两个种子的实际闭环历史，在每窗后五帧把实测原生残差投到同一个固定基底。外部文件系数有 **73.64%** 超出这个可达范围，把真值截到此范围后仍留下 **89.16%** 的投影能量作为平方差。开发分别为 31.97% 和 72.53%。该计算用于诊断当前表示范围，实际目标仍是可预测的闭环误差。由此将显式系数提案单独放开，保留隐通道的有界激活，匹配初始化、模型和训练预算，测试对精度的净影响。[表示范围](results/gated_patch_envelope_42_7_summary.csv) · [逐窗分解](results/gated_patch_envelope_42_7_windows.csv.gz)

复现命令为 `source env.sh && python -m error_transfer.frozen_gated_patch_external score && python -m error_transfer.gated_patch_envelope`。

## 四个显式残差系数与四个隐状态的门控递推 · 2026-12-03

保留固定能量基底与完整补空间输出。每个 4×4 Patch 的空间状态包含 4 个有符号残差系数和 4 个隐状态通道。把上一帧状态与当帧编码拼接，用带重置门和保留门的两次 3×3 空间卷积得到提案，再混合到下一帧。每窗从当次主干和已发布历史生成的种子初始化。逐点重训保留旧状态在原位置上的输入，把旧状态的非中心卷积权重改用于当帧特征，因而仍有同参数量和相同当帧空间感受野。逐帧重训用当帧估计替代旧状态。三臂均有 6,231 参数，三层宽 Simple 有 6,291 参数。全部从头训练，用相同源文件、样本及 360 次更新。脉冲在空间版下一帧改变邻 Patch，逐点版只影响原 Patch，逐帧版不保留初态脉冲；第 2 窗梯度到达第 1 窗发布值及门和提案权重。[实现](gated_patch_state.py) · [种子 42 核验](results/gated_patch_state_42_audit.json) · [种子 7 核验](results/gated_patch_state_7_audit.json)

双种子开发第 21–200 帧，空间版相对等容量 Simple MSE 降低 **2.281%** [1.192%, 3.822%]，相对逐点重训降低 **0.326%** [0.110%, 0.498%]，相对逐帧重训降低 **0.374%** [−0.196%, 1.041%]。三个留出源 Re 相对以上三组分别为 **+1.163%、+0.528%、+0.694%**。开发相对上一版移动系数模型为 **−0.308%** [−2.673%, +0.825%]。相对宽 Simple 的第 161–200、201–400、401–800 帧变化分别为 +3.300%、+2.354%、−0.880%。在同一历史与主干输出上，仅用当帧特征替换带入的显式系数或隐状态，原模型分别改善 0.149%、0.153% 的整窗 MSE；留出源 Re 的四帧差分 MSE 中，两类状态的收益分别为 0.063%、0.050%，开发对应均不足 0.014%，区间跨零。[自主闭环](results/gated_patch_state_42_7_paired.csv) · [同轨迹状态干预](results/gated_patch_channel_effects_42_7_paired.csv)

冻结后的 12 个历史测试文件，第 21–200 帧相对等容量 Simple 降低 **2.991%** [2.078%, 5.041%]，相对逐点、逐帧重训分别降低 **0.948%、0.480%**，相对原移动系数模型降低 **1.586%** [0.550%, 3.250%]。在相同历史测试的 401–800 帧，相对等容量 Simple 改善 2.151%，相对移动系数模型退化 2.605%，两区间均跨零。历史档案有早期使用记录，本轮没有使用这些文件拟合或选模。[冻结清单](results/frozen_gated_patch_registration.json) · [历史结果](results/frozen_gated_patch_42_7_paired.csv)

A100 单样本交错实测，两个训练种子的 200 帧中位时间，门控版 **100.2、101.1 ms**，原移动系数版 **154.1、155.8 ms**，同容量 Simple **71.1、69.4 ms**。新推理入口以单个观测前缀在 48 个开发起点重放 400 帧，960 个窗的 MSE 与评分记录最大绝对差小于 2.33×10⁻¹⁰。每窗原生去噪标签均为 99、66、33、0。[计时](results/gated_patch_state_interleaved_runtime.csv) · [推理入口](gated_patch_forecast.py) · [重放](results/gated_patch_state_forecast_verification.json)

```bash
source env.sh
for seed in 42 7; do
  python -m error_transfer.train_gated_patch --seed "$seed"
  python -m error_transfer.score_gated_patch --seed "$seed"
done
python -m error_transfer.score_gated_patch --summary 42 7
python -m error_transfer.gated_patch_channel_effects
python -m error_transfer.frozen_gated_patch score
python -m error_transfer.benchmark_gated_patch
python -m error_transfer.verify_patch_forecast --gated
python -m error_transfer.gated_patch_forecast prefix.npy prediction.npy --horizon 200
```

## 以新预测为基准重表达跨窗残差状态 · 2026-12-03

在同一个固定秩四 Patch 基底中，保存上一窗的预测系数末值与末四帧有符号变化。设 V 是上一窗的发布速度，B 是新窗原生速度，P 是固定 Patch 投影，则从 P(V末 + Δ₄V末/4 − B₀) 开始，再减去来自上一窗的 Δ₄A末/4，以区分已发布速度趋势和旧预测修正趋势。通过原有门控与空间核，仅在新窗首帧注入，并让窗内递推继续生成完整残差。每轨迹保留两个 4×8×16 系数场，共 4,096 字节。另从零训练只用已发布历史、只用当窗重估的两个等参数对照。所有臂参数均为 3,039，与配套 Simple 的 3,042 接近。各臂分别用同源样本、360 次更新和相同展开预算。第 2 窗损失传至第 1 窗发布值、带入的残差状态和空间核，扰动带入态的单个 Patch 能改变新窗首帧的邻 Patch。[模型](rebased_patch_state.py) · [种子 42 核验](results/rebased_patch_state_42_audit.json) · [种子 7 核验](results/rebased_patch_state_7_audit.json)

双种子开发第 21–200 帧，重表达模型相对匹配 Simple 改善 **1.367%** [1.002%, 2.241%]，相对第 2 窗重估对照为 **+0.009%** [−0.067%, +0.093%]，相对只读已发布历史为 **−0.003%** [−0.009%, 0.000%]，相对已有移动系数模型退化 **1.265%**。留出源 Re 上相对重估为 **−0.066%**。同一历史与主干结果上，仅带入旧系数变化相对只读已发布历史，整窗 MSE 改善 **0.001%**；未经过门控的重表达初值相对历史初值反而高 **0.057%** 的系数 MSE。保留旧模型的逐窗初始化作为主结果，停止扩展这种四帧趋势跨窗携带。[自主闭环](results/rebased_patch_state_42_7_paired.csv) · [单次主干的配对干预](results/rebased_patch_state_42_7_same_history_paired.csv)

另外保持已有移动系数模型和实际发布轨迹，分别把上一窗末四帧系数均值、系数变化或错位的末段均值交给同容量的探针。标签为实际未来减当前发布后，在固定基底内的四帧平均剩余误差。仅从当窗输入学习的探针在第二窗前四帧开发上，两个种子相对零预测均退化。带入上一窗水平相对当窗输入为 **−1.075%、+1.683%**，相对空间错位为 **−0.627%、+0.205%**；留出源 Re 上相对当窗为 **+0.130%、+0.170%**，区间均跨零。同文件时间隔离只约束探针训练，底座历史仍依据原训练记录解释。结果支持转向改变窗内状态容量和结构，对旧系数的这两种读出缺少可迁移增量。[探针 42](results/boundary_coefficient_observability_42_paired.csv) · [探针 7](results/boundary_coefficient_observability_7_paired.csv)

```bash
source env.sh
for seed in 42 7; do
  python -m error_transfer.train_rebased_patch --seed "$seed"
  python -m error_transfer.score_rebased_patch --seed "$seed"
  python -m error_transfer.boundary_coefficient_observability --seed "$seed"
done
python -m error_transfer.score_rebased_patch --summary 42 7
```

## 外部翼型档案上的冻结复核 · 2026-12-03

在既有外部档案的 16 个名义 Re 上，从单个 20 帧前缀各滚动 800 帧。当前模型从未在这 16 个文件中拟合或选模，档案有历史使用记录。先核对输入哈希，按档案原来的单文件批次运行。预检发现合批会使裸 DiPred 同样本的最大相对 MSE 差达到 0.405%，单文件重跑后两个种子的最大绝对差为 3.71×10⁻⁹。批次修订单独登记。每种子正式评价 8 组、20,480 次样本级去噪，各自主闭环均为每窗四次原生去噪。[外部登记](results/frozen_moving_patch_external_registration.json) · [批次修订](results/frozen_moving_patch_external_batch_amendment.json) · [重放核验](results/frozen_moving_patch_external_verification.json)

同一名义 Re 只有一个文件。两个种子先按文件配对平均，区间再按全部 16 个 Re 配对重采样。第 21–200 帧，移动系数递推相对匹配 Simple 降低 **1.883%** [1.154%, 2.635%]，14/16 文件改善；相对同基底逐帧重训降低 **4.352%** [3.624%, 5.154%]，16/16 文件改善。与保持旧状态原位传递、只在当帧创新应用位移的重训模型相比，移动系数的 MSE 高 **2.063%**，16 个文件全部退化。同权重把位移置零还可改善 **0.282%**，相对原固定基底空间递推近乎持平。相对 Simple，首窗 MSE 高 3.248%；161–200 和 201–400 帧分别降低 3.489%、4.188%；401–800 帧降低 1.408%，区间跨零。[外部按 Re 配对](results/frozen_moving_patch_external_42_7_across_re_paired.csv) · [逐窗种子 42](results/frozen_moving_patch_external_42_windows.csv.gz) · [逐窗种子 7](results/frozen_moving_patch_external_7_windows.csv.gz)

跨三个评估组，空间状态递推相对逐帧估计的优势有复现。对应的位移方向和作用位置仍高度依赖工况。保留冻结模型作为后续可运行参照；下轮优先区分上一帧递推对窗内状态的贡献与跨窗发布反馈的贡献，按新 Backbone 基准重表达记忆，并使用同预算重训和同权重重置对照。

复现命令为 `source env.sh && python -m error_transfer.frozen_moving_patch_external score && python -m error_transfer.summarize_external_moving_patch`。

## 冻结权重后的历史测试与推理核验 · 2026-12-03

登记后在原 DiPred 历史测试的 12 个文件上评估，两个种子及全部对照此前只用各自的训练源与留出源选择。该历史组曾用于早期方案复核。两个可用起点各滚动 400 帧，每文件一个起点滚动 800 帧。历史第 21–200 帧相对 Simple 的 MSE 降幅为 **1.758%** [1.094%, 2.359%]，8/12 个文件改善。相对同容量逐帧重训、仅位移创新的递推、前一固定基底空间模型分别改善 **2.644%、0.415%、1.181%**。同权重关闭位移为 +0.116% [−0.058%, +0.357%]。相对 Simple 的首窗、第 161–200、201–400、401–800 帧 MSE 变化为 −0.566%、+2.505%、+3.541%、+6.021%。保留上一物理帧预测状态的模型在两个评估组都优于逐帧对照，位移本身的独立效应仍小。[冻结清单](results/frozen_moving_patch_registration.json) · [历史配对](results/frozen_moving_patch_42_7_paired.csv)

新增预测入口从最初观测的 20 帧生成完整轨迹。两种子在开发集各 24 个起点的 400 帧回放，与研究评分的 960 个发布窗相比，MSE 最大绝对差为 3.49×10⁻¹⁰。每窗核对去噪标签 99、66、33、0。开发的交错同卡 200 帧计时在种子 7 为移动模型 166.94 ms、Simple 75.99 ms。[预测入口](moving_patch_forecast.py) · [逐窗核验](results/moving_patch_state_forecast_verification.json) · [计算计时](results/moving_patch_state_7_runtime.csv)

```bash
source env.sh
python -m error_transfer.frozen_moving_patch score
python -m error_transfer.verify_patch_forecast --moving
python -m error_transfer.moving_patch_forecast prefix.npy prediction.npy --seed 42 --horizon 200
```

## 两种子位移传播的闭环复核与收益路径 · 2026-12-03

开发第 21–200 帧，位移传播相对匹配 Simple 的种子 42、7 改善分别为 1.455% 和 3.738%，按同文件合并为 **2.599%** [1.518%, 6.261%]，有 9/12 个文件改善。三组等 Re MSE 为无 Corrector 0.00037623、Simple 0.00037040、位移传播 0.00036077。相对前一固定基底空间模型改善 1.227% [0.358%, 4.033%]。第 401–800 帧改善 1.679% [−2.913%, 3.956%]。在三个源选择 Re，整体相对 Simple 改善 1.002% [−0.362%, 1.802%]。[双种子配对](results/moving_patch_state_42_7_paired.csv)

位移传播相对同预算逐帧重训改善 1.358% [0.532%, 4.172%]。相对保持空间状态、只把位移施加到本帧创新的重训模型，优势减至 **0.175%** [0.016%, 0.399%]，在三个源选择 Re 为 −0.058%。相同权重、将位移置零后的配对优势为 **0.136%** [−0.027%, 0.326%]，相对反转位移为 0.244% [0.112%, 0.380%]。源选择结果仍不能复现与最接近对照之间的独立收益。[种子 42](results/moving_patch_state_42_paired.csv) · [种子 7](results/moving_patch_state_7_paired.csv)

沿每个模型实际到达的历史保存原生预测 b、发布 v 和真值 y。用 ‖y−b‖²−‖y−v‖² 记录当前修正的直接收益，用无修正模型自主历史上的原生 MSE减去当前模型历史上的原生 MSE 记录反馈差异。对 Simple 的 2.599 个 MSE 百分点中，**0.266** 来自当前窗直接修正，**2.333** 来自反馈后的历史差异。对逐帧重训，差异折算为 Simple MSE 的 0.261 和 1.081 个百分点。每种子额外执行 8,320 次样本级去噪用于复算，以同一个原始无修正结果作代数参照。历史测试组已有使用史，本阶段所有权重与评价程序在读取当前候选的历史成绩前冻结。[直接修正与反馈分解](results/patch_feedback_split_42_7_summary.csv) · [冻结清单](results/frozen_moving_patch_registration.json)

复现第二种子及收益分解命令为 `source env.sh && python -m error_transfer.moving_patch_state fit --seed 7 && python -m error_transfer.moving_patch_state score --seed 7 && python -m error_transfer.patch_feedback_split`。

## 用条件位移传递 Patch 残差状态 · 2026-12-03

固定源能量基底与同一完整残差编码。每个 Patch 网格点的条件头输出两组模式的保留系数和两分量亚像素位移。先按位移双线性读取上一物理帧的系数，再施加空间卷积，与当前创新相加。重训对照分别在同一坐标读取本帧系数，或把位移作用在创新并在原位传播状态。另在相同空间模型的权重下关闭或反转位移。所有版本均为 3,039 参数，每窗一条冻结 DiPred 轨迹。合成脉冲确认正反位移分别作用于相反的邻 Patch；真实历史的修正对位移读出有梯度。种子 42 每臂 29,648 次样本级训练去噪。[实现](moving_patch_state.py) · [核验与预算](results/moving_patch_state_42_audit.json)

种子 42 开发第 21–200 帧，位移传播相对 Simple 改善 **1.455%** [0.995%, 2.742%]。相对训练好的逐帧、仅位移创新、同权重关闭位移、反向位移分别为 **+0.086%、−0.084%、+0.069%、+0.084%**，区间均跨零。相对既有固定基底空间版改善 0.409%。三个源选择工况上相对 Simple 为 +1.418%，相对逐帧为 +0.171%；同权重反向位移比原向更好。并行负载下的 A100 单样本计时为移动空间版 220.37 ms、Simple 117.62 ms。[配对](results/moving_patch_state_42_paired.csv) · [逐窗](results/moving_patch_state_42_windows.csv.gz) · [计时](results/moving_patch_state_42_runtime.csv)

在传播模型自身到达的历史上，固定条件位移，只将前一帧真实残差系数用于离线诊断。相对原位，真实系数对齐 MSE 的种子 42、7 变化分别为开发集 +5.391%、−8.939%，三个留出源 Re 为 +11.476%、−0.559%。将每个 Patch 的位移时序循环错开 7 帧后，原始时序在开发的相对降幅分别为 −0.075%、−0.043%。位移能改变可发布的状态，但当前证据无法将它解释成对帧间残差运动的校准估计。离线对齐额外计入每种子 2,080 次样本级去噪。[种子 42 对齐诊断](results/patch_displacement_geometry_42_paired.csv) · [种子 7 对齐诊断](results/patch_displacement_geometry_7_paired.csv)

复现命令为 `source env.sh && python -m error_transfer.moving_patch_state fit && python -m error_transfer.moving_patch_state score && python -m error_transfer.patch_displacement_geometry --seeds 42`。

## 直接监督四帧系数变化与跟踪递推 · 2026-12-03

固定源能量基底。在每个窗口内，创新头先生成当帧直接估计 dₕ。空间版把 dₕ−dₕ₋₁ 与上帧状态相对直接估计的偏差 aₕ₋₁−dₕ₋₁ 相加，用空间核与条件门更新完整系数。匹配重训对照保留有符号创新 dₕ−dₕ₋₁ 并逐帧重算。补空间和完整速度监督保持自由。辅助目标是在真实未来与当前闭环发布之间计算四帧投影差的 MSE，按全场 32 个 Patch 坐标归一，权重为 3。空间、逐帧和三层 Simple 均另训练同损失对照。共 360 次更新，每臂 29,648 次样本级去噪。后窗损失对前窗发布和转移核的梯度范数分别为 5.826 和 0.0135；相同创新下，空间状态扰动可在下一步独立改变其他 Patch。[训练](train_patch_tracking.py) · [结构与预算](results/patch_tracking_42_audit.json)

种子 42 序贯开发结果显示，带差分监督的空间版第 21–200 帧完整 MSE 相对普通 Simple 高 **1.232%**，比同损失 Simple 高 **0.773%**，比同损失逐帧重训高 **0.833%**。不加差分目标时，当前结构的空间版比普通 Simple 低 0.249%，区间跨零；加目标使其整体 MSE 高 1.485%，四帧投影误差也无可靠优势。同损失 Simple 自身将四帧投影 MSE 降低 0.269%，但完整全场 MSE 升高 0.456%。在三个源选择 Re 上，带辅助目标的空间版相对普通 Simple 的完整 MSE 也升高 0.815%。暂停加权四帧损失。[配对结果](results/patch_tracking_42_paired.csv) · [逐窗](results/patch_tracking_42_windows.csv.gz)

复现命令为 `source env.sh && python -m error_transfer.train_patch_tracking && python -m error_transfer.score_patch_tracking`。

## 用可见量定义可预测的 Patch 方向 · 2026-12-03

固定种子 42 的逐帧系数模型及其实际闭环轨迹。从当窗原生速度差、当窗实际修正差和上一窗发布速度差，计算源训练的交叉矩。用带收缩的线性预测算子先估计目标系数变化在可见状态下的预测协方差，再取其秩四能量子空间。对照为原残差能量基底、只用变化能量的基底、只用当窗和错位上一窗的输入。模型在同文件保留时段、留出源 Re 和开发 Re 上冻结。有序输入的开发四帧变化，原公共能量基底的解释率两个种子分别为 **0.8405%**、**0.8919%**，可预测基底为 **0.8418%**、**0.8918%**；原公共基底上当窗输入为 **1.0349%**、**1.2651%**。只有符号预测改善才有理由更换空间基底，现有结果支持继续使用公共基底。此离线实验每种子另计 7,040 次样本级去噪。[种子 42](results/predictable_patch_basis_42_summary.csv) · [种子 7](results/predictable_patch_basis_7_summary.csv) · [原始配对](results/predictable_patch_basis_42_windows.csv.gz)

复现命令为 `source env.sh && python -m error_transfer.predictable_patch_basis && python -m error_transfer.predictable_patch_basis --seed 7`。

## 在固定能量基底上预测有符号变化 · 2026-12-03

保持已训练的逐帧系数 Corrector 沿自己的轨迹发布。把每窗实测速度与实际发布之差投到固定秩四基底，分别监督四物理帧的系数差、相邻窗口的平均系数差。只在 31 个源文件各三个 220 帧片段上拟合；同文件最后 220 帧留作探针的时间隔离复核。三个留出源 Re 和已使用的开发 Re 单列。各臂使用同容量二维卷积，输入包括本窗单次原生预测及修正。再比较加上一窗的已发布有符号状态、按物理时间错位或按工况错配的状态，以及加入实测上一窗误差的离线诊断。每种子共 7,040 次样本级去噪，只用于生成实际到达历史。所有臂共享这些主干输出与实际未来标签。

开发四帧差，两个起点及训练种子中，有序历史相对零预测的 MSE 改善为 +0.722%、+0.460%，相对只用本窗为 −0.279%、−0.457%，相对错位历史为 −0.044%、−0.081%。有序相对只用本窗在探针训练片段为 +0.335%、+0.399%；换到同文件保留时段为 −0.177%、+0.121%，整个留出源 Re 为 −0.099%、−0.410%。相邻窗口的平均系数差在开发集相对只用本窗退化 0.798%、0.471%。离线给入实测上一窗口误差后，平均系数差相比零预测降低 34.38%、32.14%；这个差值的定义本身包含给入的上一窗误差，衡量的是可用信息差，无法单独证明上一窗误差能预测本窗。该探针保持滚动模型不变。下一轮在对应的固定基底坐标中直接监督有符号变化，检验相邻帧的当前创新和上一帧预测状态能否联合提供改善。[种子 42](results/patch_signed_change_42_paired.csv) · [种子 7](results/patch_signed_change_7_paired.csv)

复现命令为 `source env.sh && python -m error_transfer.patch_signed_change && python -m error_transfer.patch_signed_change --seed 7`。

## 相同坐标与参数预算下分开系数记忆和邻域传播 · 2026-12-03

固定相同的源秩四基底、门和全部条件特征，把 4→4 的 3×3 系数转移核替换为 4→16→4 的逐点非线性转移，两者都使用 144 个转移参数，完整头均为 3,039 个参数。从零分别按种子 42、7 的相同样本次序、更新和闭环预算训练。给首帧单个 Patch 的一个创新坐标注入单位扰动后，下一帧其他 Patch 的系数变化 L2 为空间模型 0.176、0.218，逐点模型均为零。同时用空间模型原权重屏蔽全部非中心卷积权重，仅保留本格传递；两种子该干预也消除了邻格响应。

开发第 21–200 帧，两种子空间模型比逐点重训 MSE 低 **1.228%** [0.885%, 1.786%]（9/12 文件）。在空间模型相同权重中只屏蔽邻格时，完整版本改善 **0.252%** [−0.681%, 0.656%]。逐点模型比逐帧独立重训的 MSE 高 **0.941%**，空间模型相对逐帧独立的合并优势为 **0.298%**，区间仍跨零。三个源选择工况上，空间相对逐点重训为 **−0.058%** [−1.375%, 0.835%]。真实存在邻域传递，较强的当帧估计已能恢复大部分完整预测效果。下一项判别优先针对可见历史能否预测系数变化的符号，分别测量窗均值演化与窗内变化，保持公共基底和已用工况记录。[双种子重训及同权重干预](results/point_patch_transfer_42_7_paired.csv) · [种子 42 空间脉冲](results/point_patch_transfer_42_audit.json) · [种子 7 空间脉冲](results/point_patch_transfer_7_audit.json)

复现命令为 `source env.sh && python -m error_transfer.point_patch_transfer fit && python -m error_transfer.point_patch_transfer score && python -m error_transfer.point_patch_transfer summary`。

## 固定源能量基底的双种子复核 · 2026-12-03

种子 7 保留种子 42 的公共源基底、源文件划分和选模规则。用新样本次序从零训练 Simple 及四种基底、状态组合，每臂 360 步、31,120 次样本级训练去噪。两种子先在同一文件内配对平均，再按 Re 分层重采样文件。主指标为各 Re 等权平均的物理 MSE 的相对变化。第 21–200 帧的两种子开发 MSE 为 No Corrector **0.00037623**、匹配 Simple **0.00037040**、能量基底加空间递推 **0.00036525**。相对 Simple 的改善为种子 42 **1.050%**、种子 7 **1.728%**、合并 **1.389%** [1.016%, 2.297%]，7/12 文件改善；Re 6306、7585、26761 的变化分别为 −0.617%、−0.824%、+1.882%。相同开发文件上，原始容量双均值模型和宽完整残差模型的历史 MSE 为 0.000329 与 0.000305，两者使用了各自完整源训练预算。新七源工况实验的收益只按本轮匹配 Simple 计算。[双种子主结果](results/source_patch_chart_replication_42_7_paired.csv) · [分工况](results/source_patch_chart_replication_42_7_per_re.csv) · [相同起点上的额外竞争者](results/source_patch_chart_replication_42_7_existing_controls.csv)

相对 Simple，首窗为 −0.076%，1–200 帧改善 1.306%，161–200 帧改善 1.905%，201–400 帧改善 0.877%；可用的 12 个起点在 401–800 帧退化 2.829%。主区间 1.317 个百分点来自窗均值，0.072 个百分点来自窗内波动。相对相同基底的逐帧重训，空间递推仅改善 **0.298%** [−0.158%, 1.002%]；相同权重替换为逐帧重算时改善 0.845% [0.583%, 1.052%]。在三个源选择 Re 上，空间递推相对 Simple 为 +0.554% [−0.662%, 1.417%]，相对逐帧重训为 −0.067%。当前证据支持开发主区间的模型整体改善。闭环长期稳定性与递推的独立贡献仍待证实。

部署入口仅接收最初 20 帧。两个种子各从 24 个开发起点连续预测 400 帧，单次发布实际依次执行 99、66、33、0 四步，每种子共 1,920 次样本级调用。960 个发布窗的 MSE 与研究记录最大绝对差低于 2.4×10⁻¹⁰。[推理入口](patch_coefficient_forecast.py) · [重放核验](results/source_patch_chart_forecast_verification.json)

```bash
source env.sh
python -m error_transfer.train_signed_field --seed 7 --arms simple
python -m error_transfer.train_source_patch_chart --seed 7
python -m error_transfer.score_patch_coefficients --source-chart --seed 7
python -m error_transfer.patch_coefficient_replication
python -m error_transfer.verify_patch_forecast
python -m error_transfer.patch_coefficient_forecast prefix.npy prediction.npy --seed 42 --horizon 200
```

## 将系数状态放在源残差的公共能量子空间 · 2026-12-03

固定 31 个训练文件上拟合的秩四基底，直接在该坐标中预测每个 4×4 Patch 的有符号系数。每个物理窗从合法输入重新初始化。独立对照冻结同尺寸的随机基底；两种基底分别训练空间传递及当帧重算。把固定基底省下的 128 个参数分配给同一当前条件的创新读出，四臂均为 3,039 个可训练参数。两种基底使用同一源文件，源能量基底额外消耗 2,480 次样本级离线去噪来获得监督用真实残差的协方差；这些调用单独计费。每臂在线仍使用一条原 DiPred 轨迹，每个窗口四次去噪。公共基底和其估计输入的文件、核对值均随权重可恢复。[模型](source_patch_chart.py) · [训练](train_source_patch_chart.py) · [训练来源及额外费用](results/patch_basis_capacity_42_basis.json)

种子 42，第 21–200 帧，能量基底加系数空间递推相对 Simple 在开发集改善 **1.050%** [0.742%, 1.618%]，8/12 个文件改善；161–200 帧改善 1.757%，201–400 帧改善 0.592%，401–800 帧的可用起点退化 1.646%。同基底的逐帧重训相对 Simple 改善 0.618%。空间递推相对逐帧重训改善 **0.434%** [0.115%, 0.735%]，但在三个源选择工况上为 **−0.603%** [−1.760%, +0.172%]。开发同权重把空间递推改成逐帧重算时，正常递推的优势为 0.738% [−0.297%, +1.347%]。面积和采样相同的随机基底加递推相对 Simple 为 −0.821%。开发能量基底覆盖其自身历史下原生残差能量的 88.02%，低秩预测占完整修正能量 90.32%，相邻系数变化的解释率仅为 0.030%。A100 单起点 200 帧中位耗时为 85.22 ms 对 Simple 67.79 ms。这个单种子结果达到 1% 探索门槛，启动种子 7 按相同源划分复训，复用相同的源基底；跨工况确认仍待机制结果。[逐文件](results/source_patch_chart_42_windows.csv.gz) · [效应](results/source_patch_chart_42_paired.csv) · [基底及系数](results/source_patch_chart_42_geometry.csv.gz) · [预算与梯度](results/source_patch_chart_42_audit.json) · [计时](results/source_patch_chart_42_runtime.csv)

复现命令为 `source env.sh && python -m error_transfer.train_source_patch_chart && python -m error_transfer.score_patch_coefficients --source-chart`。依赖的源基底由 `python -m error_transfer.patch_basis_capacity` 生成。

## 在前向计算中用固定 Patch 基底和二维系数场生成完整残差 · 2026-12-03

采用不重叠 4×4 Patch，矩阵为 32×128。每个物理窗中 Q 固定，采用端到端学习的公共 Q 或由当前合法历史及原生输出条件化的 Q，每个正交基底包含四列。模型在正交化完成的坐标中直接生成 4×8×16 系数场。系数的空间递推为 aₕ = jₕ + gₕ ⊙ [aₕ₋₁ + K tanh(aₕ₋₁)]，当帧创新来自历史与原生速度的同一 3D 编码。用 Q aₕ 及独立输出在 Q 补空间的投影重建完整修正，跨窗重新估计。各组均为 3,039 参数，Simple 为 3,042。源划分、样本、优化器、360 次更新、1–3 窗展开及 29,648 次训练去噪与双通道实验相同。基底与系数同时旋转时，双精度重建差低于 2×10⁻¹⁶；实际单精度补空间投影的相对泄漏为 3.48×10⁻⁴。后窗损失对前窗发布、系数转移核与条件基底均有梯度。[实现](patch_coefficient_state.py) · [验证与预算](results/patch_coefficients_42_audit.json)

种子 42，开发第 21–200 帧，条件基底加系数递推相对 Simple 改善 **0.102%** [−2.024%, +1.005%]，相对重训的逐帧系数估计改善 **0.416%** [−1.359%, +1.280%]，相对同权重替换为逐帧估计改善 **1.211%** [0.394%, 2.005%]。公共基底加递推相对 Simple 为 −0.062%，相对重训逐帧为 +0.083%。条件递推在三个源选择工况相对 Simple 为 +0.070%，第 21–200 帧的开发收益尚无稳定方向。开发条件递推读出的修正能量中，低秩部分占 60.79%；其基底覆盖真实残差能量 49.82%。预测的相邻系数变化相对零变化的解释率为 −0.01%。[逐窗](results/patch_coefficients_42_windows.csv.gz) · [配对](results/patch_coefficients_42_paired.csv) · [坐标与完整误差分解](results/patch_coefficients_42_geometry.csv.gz)

再固定到 Simple 自身的实际轨迹，仅用 31 个训练文件的真值减同历史实际原生速度，按 Re 与文件等权拟合公共基底。在开发集第二窗起，去掉每窗第一帧，公共秩四基底和逐帧真值最优基底分别覆盖完整误差能量 88.10%、89.67%；对相邻帧残差变化，两种覆盖率为 77.43%、80.46%。源选择的三组 Re 上对应为 83.43%、85.35% 和 67.23%、71.40%。公共基底已有较高的表示能力，下面优先用它约束前向生成的系数坐标，检验有符号变化的可预测性。真值投影系数仅用于离线分解。[源基底及调用](results/patch_basis_capacity_42_basis.json) · [覆盖率](results/patch_basis_capacity_42_capture.csv)

复现命令为 `source env.sh && python -m error_transfer.train_patch_coefficients && python -m error_transfer.score_patch_coefficients && python -m error_transfer.patch_basis_capacity`。

## 上一物理帧的双通道残差直接作空间递推状态 · 2026-12-03

原提案 A 通过相邻 Patch 主模态或投影损失约束修正，B 把前一帧预测残差输入下一帧的生成算子，A+B 同时使用两者。显式在前向计算中传递正交基底坐标属于另一种结构。此轮检验 B。原有复数阻尼递推在固定当前驱动时，对旧状态逐点相乘；其 3×3 卷积读取当前条件。新模型将完整的双通道预测残差作为状态，每窗重新初始化。首帧取创新场 d₁，随后 cₕ = dₕ + gₕ ⊙ [cₕ₋₁ + K₃ₓ₃ tanh(cₕ₋₁)]。三层 3D 卷积提供有符号创新和条件门。逐点对照把邻域卷积移至当帧创新，保留中心的旧状态；逐帧重算对照把全部状态输入替换为当帧创新。三组及原结构 Simple 均为 3,042 个可训练参数，初始残差为零，使用同一正常化历史、同次 DiPred 输出和共同输出单位 0.02。只在七个源 Re 的 31 个文件拟合，三个源 Re 的 15 个文件选择检查点。各臂从头训练 360 步，实际历史展开 1–3 窗，共 29,648 次样本级训练去噪。该分割与上述全源训练的约 77k 参数比较不同。

固定当帧驱动，给上一帧状态的单格点加脉冲，下一帧邻点变化 L2 为 0.0903，逐点与逐帧重算均为零。第二窗损失对第一窗发布与核心核权重的梯度范数分别为 2.430 与 0.0120。源选择文件上空间递推比 Simple 的第 21–200 帧 MSE 高 0.580%。历史已使用的开发集上高 0.789%（按 Re 分层配对的 95% 区间，增幅 0.149%–2.275%）；首窗降低 0.237%，第 161–200、201–400 和可用起点的 401–800 帧分别升高 1.415%、1.466%、2.162%。同权重逐帧重算使主区间变差，正常递推有 0.699% 优势，但重新训练逐帧模型后正常递推反而高 0.607%。A100 单起点 200 帧中位耗时为空间递推 84.22 ms、Simple 71.93 ms。当前保留 Simple；停止调这个双通道局部转移核，转入按局部形状与空间系数分解的残差状态。保留既有历史测试和外部档案使用史。[逐起点结果](results/signed_field_42_windows.csv.gz) · [配对](results/signed_field_42_paired.csv) · [空间干预与梯度](results/signed_field_42_audit.json) · [计时](results/signed_field_42_runtime.csv)

复现命令为 `source env.sh && python -m error_transfer.train_signed_field && python -m error_transfer.score_signed_field`。

## 完整发布轨迹上跨空间尺度的有限扰动 · 2026-12-03

在开发集 12 个文件、每文件两个起点的第 2、5、9 窗，保持相同历史，将父窗后十帧的零时间均值扰动加到实际发布，重新计算完整子窗。每个单频带的扰动 RMS 是初始实测波动 RMS 的 4%。使用父窗实测剩余误差时，波长至少 16 格、8–16 格、4–8 格、小于 4 格的正向扰动分别使子窗全场 MSE 降低 2.750%、1.666%、0.387%、0.092%。用部署可见的已发布修正估计方向，前两个频带分别改善 0.438% 与 −0.097%。前两个实测方向共同扰动时，实际响应偏离两个单独响应之和的 RMS 约为联合响应的 3.41%。上述数字均为同历史的一次扰动效应，主模型及其自主滚动成绩并未改变。保留源与开发原始配对，合计额外 17,080 次样本级去噪。[开发及源分层结果](results/finite_scale_response_42_paired.csv) · [跨频带响应](results/finite_scale_response_42_transfer.csv) · [相互作用](results/finite_scale_response_42_nonlinear.csv)

复现命令为 `source env.sh && python -m error_transfer.finite_scale_response`。

## 在完整 Corrector 的时空残差读出中实现物理反射等变 · 2026-12-03

保持冻结 DiPred、历史和实际发布始终在原坐标。完整残差分支继续端到端更新，另外从初始观测、最近发布历史、同次原生速度和基础修正读取完整速度增量。物理等变组使用同一份权重读取原坐标与横向反射后的特征，再把反射读出按向量反射变回原坐标，与原读出取均值。对照包括仅翻转网格、两个速度分量都按标量变换的版本，原坐标单读出版本，以及分别关闭物理反射读出和原坐标读出中未来帧交互的同容量版本。完整输出可修改窗均值及各个物理帧。额外读出在训练开始时为零，核验确认五个版本初始发布相同。物理读出在合成数据上的等变误差小于 2×10⁻⁶，扰动一个未来帧只在有序版本改变其他帧的新增修正。实测后窗损失对前窗发布及新增读出参数有非零梯度。[实现](reflection_residual_readout.py) · [结构、调用及梯度核验](results/reflection_residual_readout_42_audit.json)

用同一源起点、240 次更新、六窗反传与每臂 30,656 次样本级训练去噪。折叠了原逐帧底座中完全等效的通道循环映射，新读出各臂共 77,339 个参数，匹配 Simple 有 77,496 个参数。种子 42 各自自主预测的第 21–200 帧，物理反射有序组相对匹配 Simple 的 MSE 降幅是 **2.212%** [1.841%, 3.016%]，相对同结构原坐标单读出为 **+0.055%** [−0.017%, +0.107%]，相对只翻转网格为 **+0.073%** [−0.021%, +0.147%]，相对物理反射逐帧组为 **+0.005%** [−0.015%, +0.028%]。物理反射使有序相对逐帧的优势增加 0.001 个匹配 Simple MSE 百分点，区间跨零。相对 Simple 的首窗、第二窗、第 161–200、201–400 帧改善分别为 0.221%、2.358%、3.261%、6.156%，三个开发 Re 的主区间降幅依次为 14.399%、1.748%、0.974%。[自主闭环](results/reflection_residual_readout_42_paired.csv) · [分工况](results/reflection_residual_readout_42_per_re.csv) · [权重预算](results/reflection_residual_readout_42_budget.json)

在实际第 2、5、9 窗的同一历史上，仅更换已训练物理读出，保留当窗全部底座和同一次原生预测。等幅单视图、标量反射和时间反序的发布增量均与实际读出匹配。物理读出相对等幅单视图与标量反射，实算下一窗 MSE 的改善分别为 −0.0048%、−0.0040%，相对关闭为 +0.0096% [−0.0141%, +0.0514%]。原始读出相对时间反序下一窗 MSE 降低 0.0305%，四帧差分 MSE 的区间跨零。本地同历史重放另计 2,400 次样本级去噪。A100 单样本 200 帧中位耗时为物理有序 86.73 ms、原坐标有序 83.67 ms、匹配 Simple 70.30 ms。物理组增量峰值显存 20.35 MiB，发布文件 324,470 字节。原生轨迹和四次去噪协议保持一致。[同幅重放](results/reflection_residual_readout_42_probe_paired.csv) · [运行成本](results/reflection_residual_readout_42_runtime.csv)

进一步对已有只读最终速度的完整有序 Corrector 做同历史干预，直接对全部修正求物理反射投影。投影移除的分量 RMS 为原修正的约 28.4%，窗内部分为 25.3%。把完整投影恢复到原修正的全场 RMS 后，下一窗 MSE 增加 0.101%。固定原修正的窗均值，仅用同 RMS 的物理反射投影替代窗内波动时，当窗全场及四帧差分 MSE 分别降低 **0.101%、0.146%**，实际下一窗全场降低 **0.067%** [−0.076%, +0.263%]，对应四帧差分降低 +0.019%，区间跨零。等幅标量反射的下一窗全场改善是 +0.075%。该诊断另用 2,400 次样本级去噪；它把结构强加在整个校正上，测得略明显的当窗信号，仍未发现依赖物理向量反射的后窗收益。[完整校正干预](reflection_residual_projection.py) · [逐轨迹配对](results/reflection_residual_projection_42_paired.csv) · [修正分量](results/reflection_residual_projection_42_geometry.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.reflection_residual_readout
python -m error_transfer.reflection_residual_readout_score
python -m error_transfer.reflection_residual_projection
```

## 横向反射下的原生预测和实测残差 · 2026-12-03

反转空间网格的横向坐标，同时对横向速度分量取负。源使用 46 个文件各一个起点，开发使用 12 个文件各两个起点。由已有完整残差模型从前 20 帧实测速度自主滚动。在首窗、第 2、5、9 窗，将同一到达历史及初始观测变换后交给冻结 DiPred 实算，把预测变回原坐标后与同一实测后续速度比较。核验确认反射两次逐元素恢复原场，离散散度及相邻物理帧差分按各自的反射规则变换。源与开发合计 3,640 次样本级去噪，调用标签均为 99、66、33、0。[实现](transverse_reflection.py) · [采样预算](results/transverse_reflection_42_budget.json)

反射后的原生预测 MSE 在源增加 **24.946%**、开发增加 **16.853%**，原坐标和反射坐标各自使用原完整修正器后，差距分别为 **17.246%** 和 **12.109%**。开发原生误差的两种反射表示，全场余弦为 0.881，去窗均值后的误差余弦为 0.921，相邻物理帧误差差分余弦为 0.945。开发原生误差增加量的 41.1% 来自窗内变化，其余来自窗均值。离线把两种原生预测平均时，开发误差仍增加 2.560%。这些结果用来区分学习新训练样本与直接合并预测的效果。[源域和开发配对](results/transverse_reflection_42_summary.csv) · [逐轨迹与物理窗](results/transverse_reflection_42_windows.csv.gz)

## 物理反射增强的完整残差闭环训练 · 2026-12-03

有序完整残差、逐帧完整残差、同信息与近似容量的 Simple 各自从同架构的已匹配权重开始，采用相同 160 步日程、源样本、六窗反传和每臂 20,544 次样本级训练去噪。增强组每批四个样本中恰有两个反射，其初始观测与整个实测序列都应用相同的物理变换。后续输入由该支当时的实际发布生成，每个监督目标与对应的当前输入匹配。原坐标评分始终使用原始实测前缀和模型自身的后续发布。单轨迹原生与正式发布模型另作竞争参照。[训练实现](reflected_residual_training.py) · [样本日程、权重与调用](results/reflected_residual_training_42_budget.json)

原坐标开发集第 21–200 帧的三个架构均在原样和反射续训中选中第零步，各架构的两臂逐窗口完全一致。比较同为第 160 步的版本，反射续训使有序、逐帧与匹配 Simple 的主指标分别增加 **1.098%、2.183%、3.456%**。有序相对同政策 Simple 的优势从普通组的 **2.393%** 变为增强组的 **4.618%**，这一差距的扩大伴随两种模型绝对误差上升。从选模权重出发，有序模型相对同信息 Simple 低 **2.207%** [0.840%, 3.980%]，相对同容量逐帧组高 0.064%，文件配对区间跨零。[逐工况自主轨迹](results/reflected_residual_training_42_per_re.csv) · [选模权重配对](results/reflected_residual_training_42_paired.csv) · [固定末步](results/reflected_residual_training_42_fixed_paired.csv)

固定末步后，三个架构在反射坐标自主开发中的 MSE 分别降低 **31.600%、29.594%、32.604%**，每组 12 个文件都改善。有序组在原坐标的首窗、第 21–40、161–200、201–400 帧的 MSE 降幅依次为 −1.692%、+0.208%、−0.640%、−0.331%。主区间窗内残差能量降低 0.125%，但一帧和四帧差分的残差分别增加 0.092% 和 0.088%，区间均跨零。额外在 20 个源文件以相同物理起点对比两窗反传梯度。原样与反射的总梯度余弦为 0.191，窗均值和窗内分别为 0.217、0.184。同文件另一原坐标起点分别为 0.204、0.046、0.312。这说明反射会改变两类监督的相对梯度关系，单种子下观察到的主要泛化收益局限于反射坐标。[固定末步两种坐标](results/reflected_residual_training_42_fixed_paired.csv) · [源两窗梯度](results/reflected_residual_training_42_source_alignment.csv)

部署 A100 单样本 200 帧实测，有序原样和增强组的中位耗时为 80.69、80.63 ms，增量峰值显存均约 19.41 MiB，均为 77,588 参数。增强组发布文件 320,411 字节。每次实际滚动验证仅从初始实测场开始，每窗四次去噪。用混合初始条件实测第二窗损失对两种坐标中第一窗发布的梯度均非零。源梯度配对另用 480 次样本级去噪，梯度通路审计另用 48 次。[训练和部署核验](reflected_residual_audit.py) · [耗时和显存](results/reflected_residual_training_42_runtime.csv) · [梯度通路](results/reflected_residual_training_42_gradient.json)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.transverse_reflection
python -m error_transfer.reflected_residual_training
python -m error_transfer.reflected_residual_audit
```

## 单轨迹解码特征能否辨认后窗收益的方向 · 2026-12-03

固定上一轮三个学习型方向读出和正负同剂量候选，按实测后窗收益监督两个同容量模型。每对正负发布的实际 MSE 相对清零分为两部分：换号时反转的收益与不随换号变化的代价。读出通过同一评分网络构造两个分量，合成核验确认换号反转前者并保留后者。两组共同输入初始观测、已发布历史、当前原生预测、修正场和候选方向。一个模型另外读入同次采样标签 0 的输出层前特征，以及标签 33 到 0 的特征变化。另一个用通道数相同的最终速度和相邻物理帧变化填充相同位置。各组 10,993 参数、两个训练种子各 400 步。所有臂复用上一轮的实际后窗结果。重走源和开发原生历史分别用了 1,656 和 864 次样本级去噪，候选当窗 MSE 与已发布结果逐项一致，单窗仍实测零起点和 99、66、33、0 四次原生去噪。[实现](phase_decoder_sign.py) · [预算与复现核验](results/phase_decoder_sign_budget.json)

后窗留出点有符号收益按绝对幅度加权，解码特征的同向率在源拟合 Re 为 **91.89%**、留出源 Re 为 **44.41%**、开发为 **53.48%**。最终速度组分别为 **91.86%、47.30%、53.97%**。把解码特征替换成同一开发文件相对时间相同的另一起点后，开发同向率为 **51.83%**，当前轨迹信息在这个读出中的作用有限。[跨 Re 符号技能](results/phase_decoder_sign_skills_summary.csv)

在 72 个开发同历史干预上固定原排序器选择的方向读出，只换符号，解码组后窗留出点 MSE 相对清零 **增加 0.071%** [−0.095%, +0.200%]，最终速度组增加 **0.060%**。解码特征读出相对最终速度读出的增益为 −0.012%，相对错起点解码特征为 +0.014%。等 Re 计算，开发同幅正负发布的共同代价为 **0.141 个清零 MSE 百分点**，解码特征选符号抵消 **0.070 个百分点**，最终速度抵消 **0.081 个百分点**，用部分后窗真值选符号可抵消 **1.052 个百分点**。允许同时选择读出和撤销也未见稳定正收益。结果只覆盖本次学习型候选和实际后窗干预，当前方法未进入自主闭环选模。[配对结果](results/phase_decoder_sign_pooled.csv) · [符号收益和共同代价](results/phase_decoder_sign_even_odd.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.phase_decoder_sign
python -m error_transfer.phase_decoder_sign_analysis
```

## 按实测后窗收益选择学习型相位方向 · 2026-12-03

固定完整数值残差与当前相位基底，在源数据训练三个全窗方向读出。方向的训练标签分别来自当窗实测残差投影、下一窗前十帧的实测误差梯度和下一窗后十帧的实测误差梯度。每个方向配正负同幅值两种发布，另保留零方向。非零发布增量的速度 RMS 为初始观测波动尺度的 2.5%。在每个自主到达的第 2、5、9 窗，根据七种发布分别实算下一窗。两个同结构选择器分别用当窗或实际下一窗各候选 MSE 的相对收益训练。三个方向读出使用 31 个源文件的早起点，选择器使用相同文件间隔超过 220 帧的另一组起点。三个完整源 Re 和全部原开发文件均未参与这两类训练。每组用实测偶数帧的一个棋盘色构造收益，奇数帧的另一色用于诊断评分。[实现](phase_candidate_ranking.py) · [调用和起点](results/phase_candidate_ranking_42_budget.json)

在开发集相同到达历史，将由下一窗部分真值选中的候选实际发布，可以让后窗留出测点 MSE 降低 **1.293%** [0.738%, 2.030%]，12 个开发文件均改善。按当窗真值选候选的下一窗收益为 −0.145%。合法输入的下一窗排序器，相对零方向在源拟合 Re 的留出测点降低 **0.834%** [0.574%, 1.096%]，在源留出 Re 为 **+0.036%** [−0.308%, +0.344%]，开发为 **−0.109%** [−0.264%, +0.118%]。相对当窗排序的开发结果为 +0.110%，区间跨零。只用源平均收益固定选法选择了零方向。方向标签、源候选响应和开发重放各用了 1,488、5,520 和 2,880 次样本级去噪。[候选响应](results/phase_candidate_ranking_42_actions.csv.gz) · [按文件配对](results/phase_candidate_ranking_42_paired.csv)

用下一窗同一部分真值逐项更换排序器的决定，保留其读出、只更换正负号时，下一窗留出测点相对零方向降低 **0.911%**。保留其符号、只更换方向读出时降低 **0.740%**。只撤销有害发布时降低 **0.473%**。默认选择的 72 次非零发布中，留出点上有 34 次换号后误差更低、37 次清零后误差更低。诊断复用原七种后窗实算结果。各项只改变一种选择因素，改善量分别以同一零方向为参照。这组候选确实包含有效的后窗修正，跨 Re 的方向符号和候选识别仍限制其可用收益，当前实现未进入自主闭环选模。[分因素结果](results/phase_candidate_ranking_42_factorial_paired.csv) · [各次选择](results/phase_candidate_ranking_42_decision_audit.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.phase_candidate_ranking
python -m error_transfer.phase_candidate_ranking_analysis
```

## 直接监督实测残差的时间方向与数值补偿 · 2026-12-03

在每个连续五帧、8×8 空间块上，取完整底座发布的中心时间差分，去除该段逐格均值及与本段速度波动同向的分量。实际实测速度减底座发布得到完整残差，用块内积对有符号方向作带小正则的最小二乘投影，得到范围为 ±2 的系数标签。其余场单独监督数值分支。训练保留发布场的完整 MSE，数值分支仍可改动所有物理帧及时间均值。对照分别使用同一结构的普通场监督、保持块能量但沿速度波动的幅值方向监督，以及反转每五帧的斜率并重新去除幅值方向后的监督。标签由源实测速度直接得到，推理只计算可见场的方向、系数与完整数值输出。核验证实幅值与时间方向在块内正交、对照的块能量相同、零波动区域的梯度有限，且两个方向分量与数值残差精确重建。后窗真实损失可回到前窗实际发布和两个读出头。[实现](phase_residual_supervision.py) · [分解与采样核验](results/phase_residual_supervision_42_audit.json)

种子 42 各臂使用同一源日程、240 步、六窗反传及 30,656 次样本级训练去噪。主模型有 77,581 个参数，匹配 Simple 有 77,496 个。在同为末步的第 21–200 帧自主闭环上，直接时间方向监督组相对匹配 Simple 的 MSE 降幅为 **2.228%** [1.839%, 3.066%]。相对普通场监督、帧序打乱的降幅为 **−0.0063%** [−0.0191%, +0.0007%] 和 **+0.0089%** [−0.0024%, +0.0305%]。相对末步幅值组为 +0.181%，幅值组按开发指标选择时保留初始检查点。相对 Simple 首窗、第 21–40、161–200、201–400 帧改善为 0.340%、2.425%、3.245%、6.133%，三个开发 Re 的主区间改善为 14.556%、1.733%、0.979%。[固定步数](results/phase_residual_supervision_fixed_paired.csv) · [分时段及工况](results/phase_residual_supervision_primary.csv) · [选模与调用](results/phase_residual_supervision_budget.csv)

额外在源文件与开发集实际自主轨迹上计算系数标签。对真实标签作加权预测，直接监督组的 MSE 相对零系数在源重放增加 0.016%，在开发增加 0.179%。物理方向余弦分别为 +0.0029、−0.0167。独立方向读出在开发的归一化速度 RMS 为 0.00142，对应当窗实测标签为 0.05097。两组共用 5,600 次样本级去噪测量上述技能。在开发第 2、5、9 窗相同历史上，把当窗真实残差的投影按学习组同幅值发布，当窗 MSE 下降 0.0203%，实际下一窗 MSE 增加 0.0193%。用完整投影时当窗降低 **0.796%**，实际下一窗反而增加 **1.055%** [0.619%, 1.875%]。学习到的小方向相对清零的实际下一窗改善为 +0.0114%，区间跨零。干预另用 2,400 次样本级去噪。A100 单样本 200 帧的中位耗时为有序组 95.41 ms、Simple 75.22 ms，有序组增量峰值显存 20.35 MiB、发布检查点 323,023 字节。[源和开发的方向技能](results/phase_residual_supervision_42_skills_equal_re.csv) · [当前与下一窗实际重放](results/phase_residual_supervision_42_probe_paired.csv) · [实际运行成本](results/phase_residual_supervision_42_runtime.csv)

在同一相位基底上，由实际下一窗部分测点的损失取方向梯度，按各块速度能量调整，并将发布幅度匹配到当窗真实投影。梯度只访问下一窗偶数帧的一个棋盘颜色。重新运行同一个冻结主干后，下一窗其余奇数帧的对侧测点 MSE 相对清零方向降低 **7.905%** [6.604%, 9.613%]，当窗真值拟合方向使这一留出指标增加 **1.021%**。使用学习组的小幅度时，按下一窗损失选向仍使留出指标降低 **0.498%** [0.354%, 0.697%]。这组定位差异来自实际反馈到下一窗的方向，诊断额外使用 2,976 次样本级原生去噪，真值只用于离线选向和评分。[同基底、同幅值后窗验证](results/phase_child_direction_42_paired.csv) · [逐窗结果](results/phase_child_direction_42_windows.csv.gz)

为检验能否估计下一窗有利方向，在固定底座的真实源轨迹上学习两个同结构轻量读出。输入为初始观测、已发布历史、当前原生和底座修正场以及相位基底。两组分别监督下一窗损失导出的方向及当窗实测投影。每个源文件取两个起点，留出三个完整源 Re，两个模型用相同步数及样本索引，只在七个源 Re 上训练 400 步。下一窗监督读出预测自身标签的加权误差相对零预测，在拟合源降低 **5.071%**，在留出源 Re 增加 **2.996%**，在原开发 Re 增加 **5.610%**。与标签的物理方向余弦从拟合源的 0.269 降至留出源的 0.017，开发为 0.039。开发同历史实际下一窗，下一窗监督相对当窗监督降低 **0.357%** [0.033%, 0.751%]，相对清零仅为 **0.169%** [−0.041%, +0.409%]。这些比较在固定参考历史下完成。源采样、开发采样和开发重放分别计 4,784、1,248 和 864 次冻结主干去噪。[两个源读出](phase_child_observer.py) · [方向跨 Re 结果](results/phase_child_observer_42_skills_summary.csv) · [实际重放](results/phase_child_observer_42_paired.csv) · [调用和划分](results/phase_child_observer_42_budget.json)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.phase_residual_supervision all
python -m error_transfer.phase_residual_supervision_score all
python -m error_transfer.phase_child_direction
python -m error_transfer.phase_child_observer
```

## 对最终发布速度做保序时间重采样 · 2026-12-03

用已双种子复核的完整残差权重自主到达第 2、5、9 窗，在实际发布速度上改变读取的物理时刻。每个 4×8 粗空间网格设三个内时间结点共享给两分量，首末帧固定，内结点各有不超过两帧的位移，保证时间严格递增。在物理场上用线性插值取值。离线每个样本用偶数帧的一半棋盘格拟合 48 步，奇数帧的另一半棋盘格用于评估，下一窗真值只用于实际重放后的评分。对照包括保留逐格时间均值与能量的重采样、同等空间和时间结点数的对称重采样、波动幅值调整及一阶时间差分。改变全部留出标签，在双精度舍入容差内保持拟合结果一致。[离线拟合](monotone_time_warp.py) · [数值与留出核验](results/monotone_time_warp_audit.json)

两个底座合并，在留出的时空点，保序重采样相对原发布的 MSE 降低 **2.052%** [1.898%, 2.171%]，保留窗均值与波动能量后降低 **1.474%** [1.074%, 1.601%]。对称重采样、幅值和一阶差分分别降低 0.650%、1.167%、1.949%。保序相对对称重采样改善 1.412%，相对一阶差分改善 0.105%。对拟合位移换号后 MSE 增加 1.836%。实际重算下一窗，保序重采样改善 **0.083%** [−0.177%, +0.229%]，保留矩后为 +0.020% [−0.118%, +0.112%]。两种子均另用 2,976 次样本级原生去噪。留出时空点的可表达性足以检验模型能否学习位移，后窗分数仍显示局部拟合与反馈改善之间有差距。[两种子留出点和下一窗](results/monotone_time_warp_paired.csv) · [幅度与初始能量](results/monotone_time_warp_geometry.csv)

学习版与三个等容量对照共同保留完整残差和新增数值估计。各头只从合法初始观测、已发布历史及当前原生速度和基础修正预测时间结点。对照把同样的结点读出用于中心时间差分、对称平滑强度或窗内波动调幅。各组使用相同的源起点、240 步、六窗反传及每臂 30,656 次样本级训练去噪，均选中末步。种子 42 的保序模型参数 77,581，匹配 Simple 77,496。自主第 21–200 帧相对匹配 Simple 的 MSE 降幅为 **2.208%** [1.830%, 3.007%]，相对同容量差分、平滑及调幅读出的降幅分别为 −0.0085%、−0.0115% 和 −0.0110%，三个区间均跨零。相对 Simple 的首窗、第 21–40、161–200、201–400 帧改善为 +0.353%、+2.419%、+3.220%、+6.115%，三个开发 Re 主区间分别改善 +14.501%、+1.598%、+0.976%。首次启动在第一批反传后的统计项退出，完整复跑从共同起始状态开始。[闭环配对](results/output_time_registration_fixed_paired.csv) · [逐 Re 与时段](results/output_time_registration_primary.csv) · [同预算训练](results/output_time_registration_budget.csv) · [实际闭环梯度](results/output_time_registration_42_audit.json)

在学习版第 2、5、9 窗的共同到达历史固定数值读出，估计位移的 RMS 为 **0.047 帧**，同次输出上以部分真值拟合的位移为 **1.016 帧**，两个位移的平均方向余弦为 **0.027**。将拟合位移缩至与学习位移同样的 RMS 幅度，当窗全场 MSE 比学习位移低约 0.106%，实际下一窗低约 0.010%，后者区间跨零。学习位移相对关闭位移的下一窗变化为 −0.0021%。干预另用 2,976 次样本级去噪。A100 单样本 200 帧中位耗时约为保序模型 81.16 ms、匹配 Simple 68.71 ms，保序模型增量峰值显存 20.35 MiB、发布权重 323,213 字节。该轮分辨了直接可拟合的相位误差与实际学到的方向，暂停继续调整这组保序位移。[同幅方向及位移统计](results/output_time_registration_42_probe_geometry.csv) · [下一窗干预](results/output_time_registration_42_probe_paired.csv) · [运行成本](results/output_time_registration_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.monotone_time_warp all
python -m error_transfer.output_time_registration all
python -m error_transfer.output_time_registration_score all
```

## 把轻量提前预报与次窗原生场按物理时间对齐 · 2026-12-03

在当前窗用初始观测、最近发布速度、单次原生预测和完整修正估计次窗速度。提前头输出次窗四个连续五帧的两分量均值，空间分辨率为 16×32。它以当前末五帧的修正速度均值为起始参考，并监督于下个窗口的实测速度。在线将该预测跨窗保存。下一窗在同一物理时间上用保存的预测减当前原生速度，联合完整残差网络估计全部 20 帧的修正。整窗均值对照保留提前预测的平均值，倒序对照保留四段的取值及相同训练目标，只改变时序对应。当前窗对照用该窗刚生成的提前头输出替代上一窗的预测。四组采用相同的辅助目标，首窗没有已经保存的预报。两窗核验确认后窗梯度可以回到前窗的实际发布、保存的提前预测及其读出权重。每窗仍用零起点及 99、66、33、0 四步原生去噪。[实现](learned_forecast_revision.py) · [按帧与调用核验](results/learned_forecast_revision_42_audit.json)

各组使用同一源起点、同样的 240 步、六窗反传及每组 30,656 次样本级训练去噪。带提前头的模型均有 77,702 个参数，匹配 Simple 为 77,496 个，全部选中末步。种子 42 的自主第 21–200 帧，正确对齐组相对匹配 Simple 降低 **2.190%** [1.784%, 3.118%]，相对整窗均值、倒序和当前窗对照的降幅分别为 **−0.00019%**、**−0.00058%**、**−0.00343%**，三个区间均跨零。相对原完整残差组为 +0.076% [−0.951%, +0.835%]。相对 Simple 首窗、第 21–40、161–200、201–400 帧的降幅为 0.329%、2.298%、3.317%、6.250%，三个开发 Re 分别为 14.603%、1.510%、0.954%。[自主闭环配对](results/learned_forecast_revision_paired.csv) · [分时段与工况](results/learned_forecast_revision_primary.csv) · [同预算检查点](results/learned_forecast_revision_budget.csv)

在 24 条实际自主轨迹的第 2–10 窗，提前头相对延续上窗底座末五帧速度均值，降低 0.077% 的粗尺度速度 MSE 和 0.022% 的窗内变化 MSE。四个提前分块的相对速度 MSE 降幅依次为 −0.031%、−0.005%、+0.143%、+0.201%。相对实测原生误差的窗内变化，提前头自身的波动余弦为 **0.0240**，完整预报差为 **0.1577**，移除提前头波动后为 **0.1572**。提前头波动 RMS 约为 0.000044，当前原生波动 RMS 为 0.00152。预报差信号中的较高余弦主要来自当前原生场的波动项。[提前预测技能及符号分解](results/learned_forecast_revision_42_preview_summary.csv) · [逐轨迹预报差](results/learned_forecast_revision_42_preview_skill.csv.gz)

在第 2、5、9 窗固定从有序组实际到达的历史和原生预测，再把各版本的当窗发布反馈到相同有序模型中实算后窗。相对整窗均值、倒序、当前窗读出的后窗 MSE 降幅分别为 −0.000007%、−0.000176%、−0.009467%，区间均跨零。相对移除新增读出的当窗 MSE 降低 0.029% [0.007%, 0.116%]，下一窗的区间跨零。本诊断另消耗 2,400 次样本级原生去噪。A100 单样本的 200 帧中位耗时为正确对齐组 87.99 ms、匹配 Simple 74.86 ms。正确对齐组增量峰值显存为 19.20 MiB，发布权重 323,630 字节。提前预测每条轨迹占 16 KiB，保留的诊断参照占 4 KiB。本轮只用种子 42，暂停继续调整这个提前头和对齐读出。[实际下一窗干预](results/learned_forecast_revision_42_probe_paired.csv) · [附加调用预算](results/learned_forecast_revision_42_probe_budget.json) · [运行成本](results/learned_forecast_revision_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.learned_forecast_revision all
python -m error_transfer.learned_forecast_revision_score all
```

## 按源 Re 对齐窗内残差梯度 · 2026-12-03

检查同类翼型档案的角色元数据时发现，官方训练索引涉及的 78 个文件标识都出现在验证和测试索引中，历史及剩余确认文件继续按原角色保存。这里仅使用已指定的 46 个原翼型训练文件。每步随机抽两个源 Re，各采两个不同文件的起点。每个模型沿自己的真实已发布历史预滚，连续三窗用对应实测速度监督。将全场平方损失分为窗口平均误差和窗内变化，分别计算窗口均值梯度以及两个 Re 的窗内梯度。两个窗内梯度内积为负时，彼此移除冲突分量。非零投影按普通窗内梯度范数缩放，投影为零时窗内更新为零。窗口均值梯度按原监督相加，再与对照共用整体裁剪。打散组把两个 Re 的文件交叉分组，保留相同的样本、损失和运算。普通组也计算三次梯度，再直接求和。梯度处理只用于训练，推理仍使用同一个冻结 DiPred 及普通残差发布。合成核验确认平方误差梯度的分解、无冲突时更新一致及投影前后的窗内梯度范数。[实现](regime_temporal_gradients.py) · [梯度核验](results/regime_temporal_gradients_42_audit.json) · [源样本清单](results/regime_temporal_gradients_42_source.csv)

种子 42 的五臂均继续训练 160 步，使用 12,912 次样本级训练去噪及 480 次参数梯度计算。每个架构共享同一起始权重。真实和打散分组的有序组，按两段训练均值计算，窗内梯度冲突频率分别为 39.38% 与 40.63%，窗内梯度向量相对普通更新的改变量分别为 7.36% 与 7.66%。Simple 采用真实分组的改变量为 3.10%。[训练曲线](results/regime_temporal_gradients_42_ordered_grouped_curve.csv) · [打散训练](results/regime_temporal_gradients_42_ordered_mixed_curve.csv) · [原生预算](results/regime_temporal_gradients_42_budget.csv)

末步自主第 21–200 帧，真实分组有序组相对同监督、同数据 Simple 降低 **3.090%** [2.350%, 5.021%]，同起点普通训练的有序与 Simple 降幅为 3.150%。真实分组有序组的 MSE 相对普通有序训练增加 **0.035%** [0.010%, 0.064%]，相对打散分组的降幅为 −0.016% [−0.038%, +0.022%]。真实分组 Simple 相对普通训练下降 +0.027%。相对普通训练，分组使有序相对 Simple 的优势减少 0.061 个百分点。真实分组有序的窗内波动 MSE 相对普通有序的降幅为 −0.005% [−0.025%, +0.012%]。相对同监督 Simple 的首窗、第 21–40、161–200、201–400 帧改善为 −0.710%、+3.465%、+3.848%、+7.521%，各开发 Re 主区间降幅为 +17.817%、+7.031%、+0.958%。[配对及双差](results/regime_temporal_gradients_42_paired.csv) · [分时段、逐工况](results/regime_temporal_gradients_42_primary.csv)

A100 单样本 200 帧，有序真实分组与同监督 Simple 的中位耗时为 82.67、68.93 ms，参数 77,716、77,496，增量峰值显存 21.29、20.20 MiB，发布检查点大小 320,414、313,832 字节。各模型用自主轨迹测量，每窗仍执行一次零起点、99、66、33、0 的原生去噪。当前处理能改变窗内梯度方向，观察到的冲突频率随真实或打散分组没有明显分离。保持开发结果的单种子解释，暂不继续按源 Re 调整该投影。[运行成本](results/regime_temporal_gradients_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.regime_temporal_gradients
python -m error_transfer.regime_temporal_gradient_score all
```

## 实测圆柱尾流补充训练工况 · 2026-12-03

原翼型训练 Re 范围为 8,863–25,482，三个翼型开发 Re 处于该范围之外。从既有的实测静止圆柱训练角色取速度，每隔四个 0.005 秒的观测取一帧，与翼型试验统一为 0.02 秒及 32×64 网格。原始场来自既有空间平均缓存，保留数据的原速度单位。圆柱训练片段全部结束于原始索引 2,720 之前，同文件后段诊断从 2,880 起。每步四个翼型源起点中替换一个，另外三个起点和物理展开相同。160 步共抽到 33 个圆柱文件，Re 覆盖 2,062–11,437。三种架构分别从上一轮各自同一检查点继续训练，单个架构的对照只更换训练数据。各臂 20,544 次样本级训练去噪，混合臂其中 5,136 次来自圆柱，均为六窗反传。圆柱后段仅用于分辨跨数据集影响，主评分继续使用原翼型开发集。[训练与源样本](mixed_wake_supervision.py) · [逐步起点清单](results/mixed_wake_supervision_42_source_manifest.csv)

对两个数据来源均监督完整速度时，圆柱留出时间段的第 21–200 帧 MSE，相对各自纯翼型续训在有序、逐帧、Simple 三组分别降低 34.64%、32.33%、32.38%。其中窗平均误差项占总降幅的 96.79%、95.10%、97.32%。原翼型开发集自主主区间的变化分别为 −1.571%、−0.609%、−0.858%。有序相对逐帧从纯翼型组的 +0.941% 变为全速度混合组的 −0.006%。将两个数据方案的逐帧减有序 MSE 差与纯翼型 Simple 归一化，混合使有序的相对优势减少 **0.922 个百分点** [−1.517, −0.177]；窗内波动项也出现负向变化。全速度混合有序相对同数据 Simple 仍改善 +2.839%。[自主配对与双差](results/mixed_wake_supervision_42_paired.csv) · [圆柱诊断曲线](results/mixed_wake_supervision_42_ordered_mixed_curve.csv)

另用相同混合样本与起始权重，只对圆柱样本的训练误差去除 20 帧时间均值。用停止梯度的缩放保持相对归一化输出的梯度范数与全场监督一致。翼型样本仍以完整速度误差监督，各模型以实际完整发布场自主滚动。独立数值核验确认，翼型梯度逐元素一致，圆柱输出梯度时间均值为零且范数匹配。[只转移时变监督](mixed_wake_dynamics.py) · [分域梯度核验](results/mixed_wake_dynamics_42_audit.json)

只监督圆柱时变误差时，有序组相对同训练数据及损失的 Simple，翼型开发第 21–200 帧 MSE 降低 **2.955%** [1.863%, 4.390%]，相对匹配逐帧组降低 **1.098%** [−0.418%, +2.165%]。相对纯翼型有序组，误差仍高 **0.763%** [0.091%, 2.068%]。相对全速度混合有序组改善 +0.795% [−1.089%, +1.659%]。有序相对逐帧的优势比全速度混合方案恢复 1.084 个纯翼型 Simple MSE 百分点 [0.051, 1.937]，相对纯翼型训练仅增加 +0.163 个百分点 [−0.390, +0.629]。相对同监督 Simple 的首窗、第 21–40、161–200、201–400 帧改善为 −1.639%、+4.092%、+4.686%、+5.808%，三个开发 Re 的主区间改善为 +15.026%、+0.245%、+1.988%。圆柱后段窗内波动 MSE 相对纯翼型续训分别下降 2.75%、3.84%、3.90%（有序、逐帧、Simple）。这组分域监督恢复了混合训练损害的部分架构差异，未使有序组超过同预算纯翼型续训。[主指标及双差](results/mixed_wake_dynamics_42_paired.csv) · [逐工况和时段](results/mixed_wake_dynamics_42_primary.csv) · [圆柱后段曲线](results/mixed_wake_dynamics_42_ordered_curve.csv)

两种混合方案均只完成种子 42。只监督圆柱时变误差的有序组和同监督 Simple，A100 单样本 200 帧中位耗时为 89.27 和 74.93 ms，增量峰值显存为 21.29 和 20.20 MiB，可部署检查点为 320,000 和 313,706 字节。开发评估检查每窗冻结 DiPred 从零起点依次调用 99、66、33、0。两类混合试验仅改变了这批圆柱源的监督与占比，对更接近目标几何和流动状态的额外有标签源仍缺乏验证。[实际运行成本](results/mixed_wake_dynamics_42_runtime.csv) · [三类分域预算](results/mixed_wake_supervision_42_budget.csv) · [时变监督预算](results/mixed_wake_dynamics_42_budget.csv)

从 `Corrector-no-gt` 运行。圆柱缓存缺失时先运行 `python -m complement.data station_fit`。

```bash
source env.sh
python -m error_transfer.mixed_wake_supervision
python -m error_transfer.mixed_wake_score all
python -m error_transfer.mixed_wake_dynamics
python -m error_transfer.mixed_wake_score all --dynamics
```

## 从头训练全窗有符号帧差读出 · 2026-12-03

保留完整残差模型的初始观测编码、最近发布历史编码、当前原生速度与同次最后去噪解码特征，替换两个主空间块中的直接时间读出。每格四头计算全窗 20 帧之间的内容权重，将各帧映射值相对本帧的差按权重聚合，并与本帧空间特征共同交给全场残差解码。相对帧距通过查询、键的相对旋转进入权重。对照分别在相同参数量下以同帧查询、键调制本帧值，以及保留全窗内容聚合、移除相对旋转。两个全窗版本均保留共同输入中的绝对物理提前量。三组从同一随机初始化直接用实测未来学习全部残差。合成核验中单帧扰动可改变有序组其他帧读出，逐帧读出的其他帧保持原值；恒定序列的聚合时间差为零。实算第二窗损失对第一窗实际发布和注意力读出的梯度非零，主干每窗沿用冻结的 99、66、33、0 四次去噪。[实现](temporal_difference_attention.py) · [调用、梯度和传播核验](results/temporal_difference_attention_42_audit.json)

三组各 77,716 参数，匹配三层 Simple 为 77,496 参数。沿用相同的 640 步从头训练日程、源样本、闭环展开长度和四次开发检查。种子 42、7 各臂分别使用 65,900、65,820 次样本级训练去噪，均选末步。各自自主滚动时，有序组第 21–200 帧相对 Simple 的降幅分别为 **2.976%、2.431%**，合并为 **2.703%** [1.853%, 4.279%]，两个种子各有 11/12 个文件改善。合并相对逐帧、无相对帧序的全窗读出和此前独立完整模型的降幅分别为 **+0.328%** [−0.580%, +0.854%]、**+0.032%** [−1.585%, +0.396%]、**+0.340%** [−0.514%, +0.775%]。有序组相对 Simple 的首窗为 −1.707%、−0.007%，第 21–40 帧为 +4.910%、+3.199%，第 161–200 帧为 +4.569%、+2.431%，第 201–400 帧为 +6.177%、+4.134%。逐 Re 的主区间改善为 12.445% / 11.488%、4.103% / 0.009%、1.865% / 1.775%。[双种子闭环](results/temporal_difference_attention_paired.csv) · [种子 42 时段及工况](results/temporal_difference_attention_42_primary.csv) · [种子 7](results/temporal_difference_attention_7_primary.csv) · [训练预算](results/temporal_difference_attention_budget.csv)

在各自实际第 2、5、9 窗的共同历史上，用训练完成的有序模型切换时间读出。当窗相对逐帧替换改善 1.150%、1.522%，下一窗实际重算改善 0.174% [−0.324%, +0.855%]、0.340% [+0.045%, +0.830%]。把全窗权重设为均匀时，其他读出权重照旧，原模型的下一窗优势分别为 **0.106%** [−0.006%, +0.209%]、**0.047%** [−0.031%, +0.103%]。末块分配到相隔超过四帧的权重比例两种子均为约 58.3%，和均匀权重的平均总变差距离为 0.042、0.044。正式四臂单窗复算每种子另计 2,112 次样本级去噪，种子 42 先行三臂干预另耗 1,824 次。单样本 A100 200 帧中位耗时，有序组为 84.09 / 90.31 ms，Simple 为 71.66 / 75.40 ms，有序组增量峰值显存 21.29 MiB，检查点为 321,402 / 321,377 字节。两种子支持全窗读出相对 Simple 的整体收益，现有复算未确认学习选帧或显式帧序的独立闭环优势。[种子 42 复算](results/temporal_difference_attention_42_probe_paired.csv) · [种子 7 复算](results/temporal_difference_attention_7_probe_paired.csv) · [注意力分布](results/temporal_difference_attention_42_probe_attention.csv) · [运行成本](results/temporal_difference_attention_7_runtime.csv)

从 `Corrector-no-gt` 运行。该顺序直接生成两种子合并结果。

```bash
source env.sh
python -m error_transfer.temporal_difference_attention all --seeds 42 7
python -m error_transfer.temporal_difference_attention_score all --seeds 42 7
```

## 在局部速度增量坐标中学习全场残差 · 2026-12-03

对每个物理提前量，在最近八个一帧速度增量及 4×4 空间块上计算两分量的局部二阶矩。增量来自当前单次 DiPred 预报及实际已发布历史，按初始观测的速度尺度归一化。矩阵加单位阵后取正平方根。残差读出先逆变换共享的速度输入，在局部向量坐标中估计两分量残差，再还原到原速度单位。原完整残差及新增读出一起训练，输出保留各时刻及窗均值。等容量对照用左右错配的局部矩阵、保留逐帧迹的各向同性矩阵、以及每格整窗平均矩阵。合成核验验证两个变换互逆、逐帧矩阵不读更晚的物理帧。实算第二窗损失对第一窗实际发布场与新增读出的梯度非零，冻结 DiPred 每窗仍只调用 99、66、33、0。[实现](temporal_covariance_coordinates.py) · [坐标、梯度与调用核验](results/temporal_covariance_coordinates_42_audit.json)

四个模型均为 77,565 参数，匹配 Simple 为 77,496。使用同一源抽样、240 步、六窗反传及每组 30,656 次样本级训练去噪，均选中末步。种子 42 在开发集各自滚动，第 21–200 帧等 Re MSE 为 No Corrector 0.00037623、Simple 0.00031175、逐帧坐标组 0.00030484。逐帧组相对 Simple 降低 **2.215%** [1.829%, 3.038%]，相对原完整模型为 +0.102% [−0.893%, +0.854%]。相对空间错配、各向同性、整窗平均对照的改善分别为 **−0.0027%**、**−0.0068%**、**−0.0083%**。相对 Simple 的首窗、第 21–40、161–200、201–400 帧降幅为 0.289%、2.376%、3.224%、6.114%，三个开发 Re 的主区间改善为 14.497%、1.595%、0.986%。[主指标与配对](results/temporal_covariance_coordinates_paired.csv) · [逐工况与时段](results/temporal_covariance_coordinates_primary.csv) · [训练预算](results/temporal_covariance_coordinates_budget.csv)

在逐帧组自身到达的第 2、5、9 窗冻结历史及当前原生场，只替换坐标后实际重跑下一窗。局部矩阵的最大与最小特征值比在三个开发 Re 上平均为 1.36、1.23、1.20，相对整窗矩阵的逐项 RMS 偏差为 0.20、0.13、0.13。逐帧矩阵相对整窗平均的下一窗 MSE 降幅为 **+0.0049%** [−0.0002%, +0.0125%]，相对各向同性为 **−0.0016%** [−0.0041%, +0.0005%]。干预额外消耗 2,400 次样本级去噪。A100 单样本 200 帧中位耗时为逐帧组 91.17 ms、原完整模型 84.07 ms、匹配 Simple 75.25 ms。逐帧组的增量峰值显存为 20.35 MiB，检查点 322,594 字节。矩阵在时间和方向上有实际变化，闭环对照未显示新增收益，暂停该坐标变换。[同历史干预](results/temporal_covariance_coordinates_42_probe_paired.csv) · [矩阵变化](results/temporal_covariance_coordinates_42_probe_geometry.csv) · [实际运行成本](results/temporal_covariance_coordinates_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.temporal_covariance_coordinates all
python -m error_transfer.temporal_covariance_score all
```

## 缺帧速度重建能否暴露真实剩余误差 · 2026-12-03

在源实测速度的 2×2 平均网格上，用六个实际物理邻帧重建被遮住的两分量速度。两种可用上下文均参与训练，分别取相对目标帧的 −6、−4、−2、+2、+4、+6 帧，以及 −12、−10、−8、−6、−4、−2 帧。在单条原生预测及已有发布历史上，窗口末六帧使用后一种上下文。参考值分别为最近的前后两帧均值与最近的已知帧。两个网络各 6,022 个参数，使用同一批源样本、480 次更新和每批 24 个物理目标。排序对照按相对参考值的逐帧能量排列同样六个空间场，两组共用相同参考值。预训练均调用 DiPred 零次。开发实测速度等 Re 缺帧 MSE，有序网络相对共享参考值在双侧与只看过去时分别降低 **68.06%** 和 **52.69%**，相对排序重训对照分别降低 **36.44%** 和 **2.92%**。合成核验检查当帧数值不进其重建输入。[实现](masked_time_innovation.py) · [逐物理样本](results/masked_time_innovation_42_physical.csv.gz) · [训练曲线](results/masked_time_innovation_42_training.csv) · [遮挡及幅值核验](results/masked_time_innovation_42_audit.json)

在种子 42 的完整残差模型实际到达的第 2、5、9 窗，以重建速度减实际发布作为候选修正方向。每种方向按同一剂量缩放，RMS 为初始观测波动的 3%。当窗有序方向相对不添加修正降低 **0.081%** [0.024%, 0.116%]，相对排序组为 +0.059% [−0.049%, +0.120%]，相对共享参考值为 **−0.153%** [−0.188%, −0.103%]。实际重算下一窗时相对上述三个对照分别为 **−0.021%** [−0.271%, +0.190%]、**+0.081%** [−0.003%, +0.196%]、**−0.091%** [−0.224%, +0.020%]。等幅的当窗真值残差方向在同批样本中降低实际下一窗 MSE **1.529%** [1.376%, 1.739%]。干预共计 2,688 次样本级原生去噪，仅用于实验评估。所有分支从相同自主到达历史重放，每次 DiPred 调用仍是零起点、四次原生去噪。[逐窗配对](results/masked_time_innovation_42_paired.csv) · [预算与权重指纹](results/masked_time_innovation_42_budget.json)

在同一已发布场上，有序重建创新与剩余误差的等 Re 平均余弦为 0.026，共享参考值为 0.077。在未加该窗修正的原生速度上分别为 0.050、0.104。按真实速度拟合的重建器提高了物理缺帧精度，该精度没有转成更准的误差方向。保留诊断代码及权重，暂停把缺帧重建直接当作残差修正。当前自主闭环精度参照仍为相对公平匹配 Simple **2.37%** 的双种子完整残差结果。[有符号方向与尺度](results/masked_time_innovation_42_geometry_summary.csv) · [同预算闭环精度参照](results/matched_full_comparison_independent_replication_paired.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.masked_time_innovation all
```

## 预训练物理帧序与闭环误差 · 2026-12-03

用源文件实测速度中的两个互不重叠的 8 帧块预训练共享空间编码器。任务为同时识别两个块的先后与起点间隔，间隔为 8、16、32 个物理帧。每组 480 步，每步 18 对，预训练调用 DiPred 零次。两个对照分别按逐帧能量重排块内原场、在每批内置换时间标签。前者完整保留每一帧的二维速度场和两个块之间的时间标签。预训练后冻结编码器、去掉分类头。完整残差模型对每个预测帧读取该帧及之前的相邻两组 8 帧，输入来自已经发布的历史及同次原生预测。模型用编码之差和乘积学习全场残差。两窗核验确认关系特征无后续原生帧输入、后窗损失传到前窗发布和关系读出，冻结 DiPred 每窗从零起点调用 99、66、33、0 四次。[实现](phase_relation_encoder.py) · [调用及梯度](results/phase_relation_encoder_42_audit.json)

开发实测速度上，有序、块内重排、随机标签的帧序准确率分别为 79.63%、69.91%、44.44%，六分类准确率分别为 64.35%、54.40%、17.82%。在原完整残差模型实际到达的 24 条自主轨迹上，先后识别正确率在历史–预报交界处分别为 96.46%、63.13%、27.50%，在原生窗内分别为 100.00%、90.42%、46.67%。这组评分同时使用正向及交换输入顺序，块间隔固定为 8 帧，另计 960 次样本级去噪。两种不同来源的帧及原生窗内的生成特征均可能帮助分类，帧序准确率只度量对所读速度时序的辨识。[实测开发样本](results/phase_relation_encoder_42_ordered_phase_dev.csv.gz) · [原生轨迹分类](results/phase_relation_encoder_42_phase_native.csv.gz) · [诊断预算](results/phase_relation_encoder_42_phase_native_budget.json)

种子 42 各组使用同一源起点、240 步、六窗反传和 30,656 次样本级训练去噪。候选各有 77,434 个可训练参数，另有 1,818 个冻结编码参数。匹配 Simple 有 77,496 个参数。固定第 240 步比较，第 21–200 帧等 Re 自主 MSE 为 No Corrector 0.00037623、Simple 0.00031175、原序组 0.00030526。原序组改善 **2.080%** [1.644%, 3.028%]，相对块内重排和随机标签分别为 **−0.101%** [−0.296%, +0.114%]、**−0.103%** [−0.334%, +0.071%]。相对 Simple 的首窗、第 21–40、161–200、201–400 帧降幅分别为 0.398%、1.846%、3.214%、6.304%，三个开发 Re 的主区间分别为 14.515%、1.651%、0.812%。按开发主指标择优时，原序组选择第零步，闭环与原完整模型逐窗一致至数值舍入误差。块内重排和随机标签均选择末步。[末步配对](results/phase_relation_encoder_fixed_paired.csv) · [逐时段与工况](results/phase_relation_encoder_summary.csv) · [选模及预算](results/phase_relation_encoder_budget.csv)

在末步原序模型自身到达的第 2、5、9 窗，只改当前窗关系读出并实际重算下一窗。相对翻转编码差的符号、置零关系特征、移除整个新增读出，真实下一窗 MSE 分别改善 **0.090%** [0.014%, 0.204%]、**0.108%** [0.011%, 0.254%]、**0.090%** [0.002%, 0.208%]。下一窗四帧速度变化的三个区间均跨零。干预消耗 2,112 次样本级去噪。单样本 A100 上，第零步原序组、原完整模型及匹配 Simple 的 200 帧中位耗时分别为 89.24、83.43 和 74.54 ms，原序组增量峰值显存为 20.35 MiB，检查点 331,467 字节。同历史的小幅收益提示编码有局部作用，等预算自主滚动的对照尚未确认其整体增益。暂时保留完整残差双种子结果作为精度参照。[下一窗干预](results/phase_relation_encoder_42_probe_paired.csv) · [干预预算](results/phase_relation_encoder_42_probe_budget.json) · [运行成本](results/phase_relation_encoder_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.phase_relation_encoder all
python -m error_transfer.phase_relation_score all
```

## 固定传播距离的逐区域时间坐标 · 2026-12-03

在同条原生预报和最近已发布历史的连续场上，按 4×4 网格计算每帧局部速度模长，并累积已知速度路径。对每个预测帧，向前查找累计传播距离相同的两个时间间隔，在相邻可见帧之间插值。两种距离为参考速度 0.22 在一帧和四帧内的行程。模型读入两个等距离速度变化及回溯帧数，同时保有固定帧距的速度差和局部速度输入。对照分别采用全场平均流速、左右错配的局部速度和固定物理帧距。该变换只用于特征；网络通过完整残差读出学习速度修正。主干和标签都保留原物理帧间隔。恒速三个速率下的合成检验恢复了相同的物理增量，另以连续变化速率核对了可微插值。实际原生两窗的后窗梯度能回到前窗及时间特征读出，主干调用保持为 99、66、33、0。[实现与检测](local_travel_time.py) · [采样与梯度](results/local_travel_time_42_audit.json)

种子 42 各组使用同一批源截取、240 步、六窗回传和 30,656 次样本级训练去噪，训练参数 77,434 个，同预算 Simple 有 77,496 个参数。各组均选末步，并从相同实测前缀各自滚动 400 帧。第 21–200 帧等 Re MSE，No Corrector 0.00037623，Simple 0.00031175，局部距离组 0.00030489。局部距离组比 Simple 低 +2.198% [1.817%, 3.016%]，比原完整模型低 +0.085% [−0.930%, +0.855%]。相对全场平均速度、固定帧距和错配局部速度的变化分别为 −0.0072%、−0.0024%、−0.0058%，三个区间都跨零。相对 Simple 的首窗、第 21–40、161–200、201–400 帧降幅分别为 0.299%、2.329%、3.227%、6.132%。三个开发 Re 的主区间分别下降 14.421%、1.606%、0.972%。[自主配对](results/local_travel_time_paired.csv) · [区间和逐工况](results/local_travel_time_primary.csv) · [预算与检查点](results/local_travel_time_budget.csv)

在第 2、5、9 窗沿局部组实际到达的共同历史冻结原生场及主分支，仅换输入时间表示。三个开发 Re 的长距离平均回溯量分别为 10.80、9.57、5.06 帧，局部和全场平均速度回溯量之差 RMS 为 2.81 帧。特征变动确实改变了读到的物理帧。按局部距离采样相对固定帧距，实际重算的下一窗 MSE 降低 +0.0044% [0.0006%, 0.0108%]；相对全场平均速度为 +0.0028% [−0.0008%, +0.0079%]，相对错配局部速度为 +0.0011% [−0.0008%, +0.0069%]。这些收益未反映在自主闭环主指标。单窗干预消耗 2,400 次样本级去噪，单独记账。[实际后一窗](results/local_travel_time_42_probe_paired.csv) · [局部时间差与支路能量](results/local_travel_time_42_probe_geometry.csv)

单样本 A100 的 200 帧中位耗时为局部组 96.38 ms、固定帧距组 90.25 ms、Simple 73.69 ms。局部组发布权重为 322,214 字节，增量峰值显存 20.35 MiB。所有预测窗仍只运行一次冻结主干。暂停在该速度坐标上继续微调，保留双种子完整残差作为精度参照。[运行成本](results/local_travel_time_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.local_travel_time all
python -m error_transfer.local_travel_time_score all
```

## 源工况分组加权与跨工况方向迁移 · 2026-12-03

沿用固定 3% 幅值的方向支路和实际正负发布对应的下一窗速度监督。每次更新选同一个物理预测窗，七个训练源 Re 各采一个起点。三组使用相同物理样本、初始化、480 次更新和每组 26,880 次训练去噪。真实分组根据源 Re 的近期平均方向损失增加难拟合工况的权重。随机分组对照以文件为单位重新分配分组并保持各组文件数，使用同一加权算法。均匀组保持每个物理样本权重相同。训练权重依赖源标签与实测速度，推理输入和模型结构完全相同。[训练与发布程序](regime_balanced_response.py) · [真实及随机分组](results/regime_balanced_response_42_groups.csv) · [预算](results/regime_balanced_response_42_budget.json)

真实分组在最后 80 步的七个源 Re 平均权重为 12.44%–16.24%，均匀组各为 14.29%。共同到达历史的实际下一窗 MSE，在源新时间段相对无额外修正降低 +0.261%，均匀组降低 +0.262%；源留出 Re 上分别为 +0.165%、+0.200%。开发工况处于训练 Re 范围之外。真实分组在开发相对无额外修正的下一窗 MSE 增加 0.012%，相对均匀组降低 +0.017% [−0.0003%, +0.053%]，相对随机分组降低 +0.028% [−0.014%, +0.080%]。在同一幅值下，真值选取的下一窗有利方向仍降低 15.62% 的 MSE；真实分组学到的方向与它的平均余弦为 0.00117。[各划分及 Re 的配对](results/regime_balanced_response_paired.csv) · [源权重轨迹](results/regime_balanced_response_42_weights.csv.gz) · [方向余弦](results/regime_balanced_response_geometry.csv)

种子 42 的三个方向网络沿各自历史自主滚动 400 帧，首窗共享原完整残差预测。从第 21–200 帧，No Corrector、已有 Simple 精度参照和真实分组的等 Re MSE 分别为 0.00037623、0.00031224 和 0.00030501，后者比已有 Simple 低 2.315%。在相同增量训练预算的三组之间，真实分组相对均匀降低 +0.023% [−0.054%, +0.153%]，相对随机分组降低 +0.056% [−0.025%, +0.150%]。相对原完整模型为 +0.047% [−0.434%, +0.368%]。相对均匀的第 161–200 和 201–400 帧分别为 +0.096% 和 −0.018%，两个配对区间都跨零。三个开发 Re 对均匀组的 21–200 帧改善为 −0.073%、+0.095%、+0.024%（Re 6306、7585、26761）。三组相同模型各 77,469 参数，部署每窗一次零起点、四次原生去噪。A100 单例 200 帧交错计时，真实分组中位 92.52 ms、均匀组 87.85 ms，增量峰值显存均为 20.35 MiB，真实分组发布权重 321,667 字节。这轮观察未支持继续加大该工况重加权。[自主闭环](results/regime_balanced_response_42_rollout_paired.csv) · [逐时段和工况](results/regime_balanced_response_42_rollout_by_condition.csv) · [运行成本](results/regime_balanced_response_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.regime_balanced_response
```

## 扩大源起点覆盖对跨起点修正的影响 · 2026-12-03

固定原来完整残差模型和等幅、有符号方向读出的结构。稀疏组在每个拟合文件用 0、4、400、404 帧四个起点；分散组用 0、134、266、404 帧四个起点；密集组覆盖包含两组的 24 个起点。三组每次更新抽取完全相同的文件及预测窗，匹配初始化、640 次更新和每臂 20,480 次训练原生去噪，只改动可抽中的起点。实际抽到的不同起点与预测窗组合依次为 382、382、1552。训练用 32 个文件，另留出 12 个源文件及其完整 Re；每个拟合文件的 624、648 帧起点也留出，20 帧初始历史及 200 帧标签范围均与该文件的读出训练片段不重叠。这个时间留出检验新增读出，本次复用的冻结底座已在历史源数据上训练过。两份长度不足的源文件按统一条件跳过。[实验程序](phase_coverage_response.py) · [物理起点清单](results/phase_coverage_response_42_starts.csv) · [预算与随机采样核验](results/phase_coverage_response_42_budget.json)

在同历史的真实下一窗计算中，稀疏、分散、密集组在训练共同起点的 MSE 降幅分别为 +0.729%、+0.444%、+0.448%；同文件后段的新起点上分别为 +0.014%、+0.276%、+0.412%。密集相对稀疏在同文件新起点改善 **+0.398%** [0.180%, 0.615%]，相对等数量的分散组 +0.136% [−0.101%, +0.398%]。源留出 Re 上，密集和稀疏分别改善 +0.394% 和 +0.239%。开发集上密集相对无额外修正约为 −0.055%，相对稀疏 +0.035% [−0.084%, +0.184%]。开发上密集方向与实际有利方向的余弦为 0.0012，同批离线实测方向仍能降低 15.62% 的下一窗误差。[各划分一次干预配对](results/phase_coverage_response_paired.csv) · [幅度与符号方向](results/phase_coverage_response_geometry.csv)

将三个读出合入方向幅度一致的完整模型，首窗保持原完整模型预测，从第二窗开始各自反馈自己的发布值。种子 42 的第 21–200 帧自主 MSE 密集组相对稀疏组增加 **0.207%** [−0.117%, +0.513%]，相对分散组降低 +0.009% [−0.292%, +0.455%]，相对原完整模型增加 0.090%。以既有 Simple 检查点作为精度参照，密集和稀疏分别降低 2.181%、2.383%，三种覆盖组相互比较使用同等增量训练预算。密集相对稀疏的第 161–200 帧为 +0.001%，第 201–400 帧为 +0.159%，区间均跨零。发布预算为每窗一次零起点四步去噪。A100 单样本的 200 帧中位耗时为密集 86.73 ms、稀疏 86.62 ms、原完整模型 82.67 ms；合并密集检查点 321,541 字节，增量峰值显存 20.35 MiB。[自主滚动结果](results/phase_coverage_response_42_rollout_paired.csv) · [区间和逐工况](results/phase_coverage_response_42_rollout_by_condition.csv) · [运行成本](results/phase_coverage_response_42_runtime.csv)

扩大覆盖对同文件新起点的局部迁移有帮助，在开发工况的独立收益仍未出现。评测中修正了 Pandas 列名与属性重名的问题，从已完成权重恢复评测。此次恢复额外重建了一遍源和开发轨迹，共 37,120 次样本级原生去噪。后续优先检验能跨工况辨认误差方向的输入或目标。

从 `Corrector-no-gt` 运行。已训练权重可以用第一条命令的 `--resume` 选项直接做配对评分。

```bash
source env.sh
python -m error_transfer.phase_coverage_response
python -m error_transfer.phase_coverage_rollout
```

## 从预报运动中分离平移与局部速度变化 · 2026-12-03

从已发布的最近历史与同次主干预报中选相隔 1、4 个物理帧的速度对，在每个 4×4 区域内用两分量的空间梯度做局部带正则最小二乘。特征由拟合的二维结构位移，以及该位移不能解释的有符号速度增量组成。位移只描述同轨迹中的场变化，网络利用这些特征输出完整数值残差。各组都保留真实顺序的有符号速度差、初始观测、当前原生预报和原有完整残差。打乱组仅重排几何特征的时间轴；速度对照在相同通道直接读入两个速度分量的空间梯度。各训练组有 77,434 个参数，匹配 Simple 有 77,496 个。240 次更新、六窗展开、源序列和 30,656 次样本级训练调用一致，均选中末步。已知平移的核验中，剩余速度变化能量占原位变化的 0.32%。实算确认几何读出的梯度及发布历史的梯度均能接收下一窗损失。[实现与合成几何核验](transport_split_corrector.py) · [两窗调用与梯度](results/transport_split_corrector_42_audit.json) · [匹配预算](results/transport_split_corrector_budget.csv)

种子 42 各组从同样的初始观测自主预测 400 帧。第 21–200 帧等 Re MSE，No Corrector 0.00037623，匹配 Simple 0.00031175，原序组 0.00030487。原序组相对匹配 Simple 降低 +2.205% [1.820%, 3.023%]；相对速度梯度组 +0.022% [−0.018%, +0.072%]；相对打乱重训组 +0.0010% [−0.0024%, +0.0056%]。相对 Simple 的首窗、第 21–40、161–200、201–400 帧降幅为 0.306%、2.337%、3.229%、6.126%。三个开发 Re 在主区间分别下降 14.458%、1.581%、0.979%。[自主闭环与文件配对](results/transport_split_corrector_paired.csv) · [逐区间与工况](results/transport_split_corrector_primary.csv)

沿该模型自己的开发轨迹，在第 2、5、9 窗固定到达历史和实际主干结果。相隔 1、4 帧的局部平均速度变化能量，拟合平移后的余量分别为 26.46%、23.72%。同权重重排几何线索时，原序下一窗 MSE 降幅仅 +0.0017% [−0.0003%, +0.0032%]；四帧增量误差降幅 +0.0041% [0.0014%, 0.0060%]。只撤掉几何特征、保留原有时间差时，原序下一窗 MSE 降幅 +0.0012%。这组干预另外消耗 2,400 次样本级原生去噪。[单窗和实际下一窗干预](results/transport_split_corrector_42_probe_paired.csv) · [物理量及支路能量](results/transport_split_corrector_42_probe_geometry.csv)

为单独检验后窗方向，将同三种输入表征用在固定 3% 幅值的签名方向读出中。各组都用实际正负发布后重算的半差，和同一起点的后窗实测误差计算有符号目标。主干和底座均冻结，每臂共享 240 步、32 个拟合源文件及 7,680 次训练去噪。方向模型在 12 个留出源工况文件和 12 个开发文件评分。原序方向相对无改动发布，在拟合源、源留出和开发的实际下一窗 MSE 降幅分别为 +0.523%、+0.187% 和 −0.104%；开发相对速度梯度是 −0.007%，相对打乱是 −0.003%。开发方向与同幅度实测有利方向余弦为 −0.0017。当前局部平移分解能描述已生成场的变化，两个目标下均未显示可复现的独立闭环收益。[定向训练](transport_direction_probe.py) · [逐工况方向和配对](results/transport_direction_probe_paired.csv) · [调用开销](results/transport_direction_probe_42_budget.json)

单样本 A100 交错运行 15 次，原序、速度对照、Simple 的 200 帧中位延迟分别为 91.11、85.20、69.04 ms。原序组增量峰值显存 20.35 MiB，发布权重为 322,767 字节。部署每窗仍为一次零起点原生采样、四步去噪。[运行成本](results/transport_split_corrector_42_runtime.csv)

从 `Corrector-no-gt` 运行，复用已发布的完整残差模型与同预算 Simple。

```bash
source env.sh
python -m error_transfer.transport_split_corrector all
python -m error_transfer.transport_split_score all
python -m error_transfer.transport_direction_probe
```

## 由正反向物理回放学习修正符号 · 2026-12-03

在已发布完整残差模型的自主轨迹上，用首 20 帧实测速度、最近历史、单次原生预报和该窗完整修正生成小幅方向。对源样本的已发布历史分别加上这个方向的正负值，变化幅值均为初始观测波动 RMS 的 3%，保留 20 个实际物理帧和空间 2×2 的读出粒度。在两次真实下一窗预测上，正负发布的半差定义为有符号响应，将该响应与同一起点实测下一窗误差作方向监督。直接 MSE 对照保留完全相同的正反采样，优化实际正向分支的速度误差。倒序重训组仅把产生的方向沿物理时间倒序再测得真实响应。各组使用同一冻结完整模型、源起点、3,977 个方向参数、240 步及每组 7,680 次样本级去噪。训练不向模型提供真实未来或固定方向标签，实测速度用于计算实际物理损失。[训练及物理回放](signed_child_response.py) · [调用预算及源划分](results/signed_child_response_42_budget.json)

在 32 个拟合源文件上，方向监督组的第 2、5、9 窗等幅干预，使下一窗 MSE 相对不施加改动降低 +0.475% [0.263%, 0.691%]，同权重方向倒序后的变化为 −0.065%。普通 MSE 组降低 +0.570%。12 个留出源 Re 文件上的方向监督组为 +0.179% [−0.078%, +0.450%]，普通 MSE 组为 +0.271% [−0.770%, +1.564%]。

在 12 个开发文件的共同到达历史上，方向监督组实际下一窗 MSE 相对无改动增加 **0.216%**，普通 MSE 组增加 **1.195%**。方向监督相对普通 MSE 的降幅为 **0.968%** [0.167%, 1.606%]，相对同容量倒序重训为 −0.161%，相对同权重倒序为 +0.045% [−0.245%, +0.381%]。有序组在拟合源、留出源和开发上的方向与真实有利方向平均余弦分别为 +0.0066、+0.0034、−0.0020。同批实测方向在开发仍能降低 15.62% 的下一窗误差。配对目标降低了普通 MSE 训练在开发上的损害，但方向没有取得相对未改动发布的收益。结束这组符号损失的筛选。已复现的完整残差模型仍用于自主闭环基准。[物理误差配对](results/signed_child_response_paired.csv) · [角度与幅值](results/signed_child_response_geometry.csv)

从 `Corrector-no-gt` 运行，复用发布的完整残差权重。

```bash
source env.sh
python -m error_transfer.signed_child_response
```

## 跨起点迁移由后窗误差方向限制 · 2026-12-03

冻结已发布的完整残差模型。每个文件用四个自主起点组成相互配对的近距和远距轨迹，物理时间差分别为 4 帧和 400 帧。各轨迹只由其首 20 帧实测速度初始化。在第 2、5、9 窗的实际发布上，计算下一窗发布对该输入的导数 `J_i`，以按前缀尺度归一化的下一窗真实速度减去实际发布速度为 `e_i`。对同一待改动的父窗，分别用 `J_iᵀe_i`、`J_iᵀe_j`、`J_jᵀe_i` 和 `J_jᵀe_j` 构造方向。各方向先在空间上做 2×2 格平均，再匹配到前缀速度波动 RMS 的 3%，最后用原生冻结主干实际重算下一窗。两组模型权重共用 12 个开发文件；源核对使用另外 44 个已有训练文件。两个源文件因长度不足而跳过，清单记录了具体文件。[导数互换与原生重算](feedback_factor_swap.py) · [开发实验预算](results/feedback_factor_swap_dev_42_budget.json) · [源实验预算](results/feedback_factor_swap_fit_42_budget.json)

在开发种子 42、7，本起点完整方向相对无改动使真实下一窗 MSE 降低 15.62%、17.47%。换成同文件相隔 400 帧的传播导数，保留本起点误差，降幅为 **15.46%、17.12%**，方向余弦为 0.980、0.980。反过来，保留本起点传播导数但换成相隔 400 帧的后窗误差，MSE **增加 42.34%、41.02%**，方向余弦为 0.018、0.019。交换仅相隔 4 帧的后窗误差，MSE 也增加 13.65%、11.79%，文件配对区间较宽。源工况重复了远距导数和误差交换之间的差异。真实后窗误差中，仅将其窗内波动分量用于构造方向，两个开发种子的下一窗 MSE 降低 7.65%、9.73%；仅用整窗均值为 4.73%、5.49%。各开发种子的实验各消耗 10,560 次样本级原生去噪，源为 38,720 次。[复核与逐窗口区间](results/feedback_factor_swap_paired.csv) · [误差和方向几何](results/feedback_factor_swap_geometry.csv)

进一步用父窗发布时已知的初始观测、最近发布历史、同次原生速度和实际发布速度，训练读出以直接预测下一窗的实测误差。两组读出共享完整速度输入，另一路输入分别来自同次 DiPred 最后一次解码层输入，或由已可见速度组装的相同通道数。配对监督对同文件相隔 400 帧的误差差分加权，同时监督成对平均误差。第三组使用同一个隐层编码和等权的直接误差监督。三组在相同的 32 个源文件和 192 对样本上各训练 320 步，另按完整 Re 留出 12 个源文件。源、开发数据采集分别使用 7,040、1,920 次样本级去噪，读出优化复用真实场与该次实际发布构成的标签。开发误差读出和导数回放没有进入部署。[实测误差读出](child_error_forecast_probe.py) · [训练与留出划分](results/child_error_forecast_probe_42_budget.json)

在开发集，隐层与速度组相对零估计的整体误差 MSE 分别增加 2.36%、1.99%。配对监督能使两组对远距起点误差差分的 MSE 降低 0.87%、0.90%，直接隐层监督为 −0.05%。将所学误差沿本轨迹的实际导数映射到父窗后，隐层、速度和直接隐层组与有利方向的平均余弦为 −0.065、−0.048、−0.061。在相同 3% 幅值及实际冻结主干重算中，下一窗误差增加 34.36%、31.32%、30.37%，同批实测方向的核验仍降低 15.62%。额外的物理重算使用 5,376 次样本级原生去噪。误差差分上的小幅改善尚未转化为对后窗有利的方向。结束这组隐层及速度子窗读出，保留双种子完整残差模型及其已有闭环评分。[实测误差技能](results/child_error_forecast_probe_prediction_summary.csv) · [实际下一窗干预](results/child_error_forecast_probe_intervention_paired.csv)

从 `Corrector-no-gt` 运行。两条命令复用已发布的完整残差权重，分别记录额外离线采样。

```bash
source env.sh
python -m error_transfer.feedback_factor_swap
python -m error_transfer.child_error_forecast_probe
```

## 同幅值有符号修正的学习与迁移 · 2026-12-03

完整残差主分支继续端到端训练。另用初始观测、最近发布速度、当前主干预测和已算出的完整残差，在 16×32 网格学习 20 帧双分量修正方向。每个空间值覆盖 2×2 网格，增量 RMS 固定为初始观测速度波动的 3%，以复用此前干预的幅值及空间尺度。后续窗组的方向支路只由实际后续窗的速度误差更新；当窗组该支路只由当前窗的速度误差更新。倒序组使用后续窗梯度，将方向支路输出沿 20 个物理帧倒序发布。完整残差主分支均保留自身的场监督与反馈梯度。三组使用 77,469 个参数，同预算 Simple 为 77,496 个。每组训练共享起点、240 步、六窗展开和 30,656 次样本级训练去噪，均选中末步。实际两窗采样核验了同幅值、帧序、零起始噪声、四步去噪和指定梯度的传递。[实现](fixed_norm_future_residual.py) · [训练预算](results/fixed_norm_future_residual_budget.csv) · [实际调用与梯度](results/fixed_norm_future_residual_42_audit.json)

种子 42 的各组从相同实测前缀各自滚动 400 帧。第 21–200 帧的等 Re MSE，No Corrector 0.00037623、Simple 0.00031175、后续窗组 0.00030484。后续窗组相对 Simple 降低 +2.214% [1.746%, 3.192%]，相对同容量当窗组 +0.022% [−0.099%, +0.282%]，相对同容量倒序组 +0.024% [−0.078%, +0.171%]，相对原完整模型 +0.101% [−0.846%, +0.824%]。相对 Simple，首窗、第 21–40、161–200、201–400 帧分别降低 0.004%、2.467%、3.199%、5.949%。三个开发 Re 的主区间分别下降 15.089%、1.534%、0.929%。[自主闭环配对](results/fixed_norm_future_residual_paired.csv) · [完整区间与工况](results/fixed_norm_future_residual_primary.csv)

在固定模型自主到达的第 2、5、9 窗，保留相同的核心预测，单窗改变方向支路并实际重算下窗。在 46 个源文件的另取起点和 12 个开发文件上，后续窗组保留所学方向相对置零的下一窗降幅分别为 −0.074% [−0.270%, +0.124%] 和 −0.031% [−0.387%, +0.257%]。学得方向与同网格的实测下降方向余弦分别为 0.0013 和 0.0021。开发上相对同权重倒序的下一窗变化为 −0.237%。当窗训练在开发上相对置零使当窗 MSE 低 0.171%，下一窗高 0.152%。在相同到达历史和幅值下，实测下一窗梯度选出的方向仍可降低 14.55%（源）和 15.31%（开发）的下一窗误差。该方向只用于离线核验。每臂的源与开发干预分别消耗 5,152 和 2,688 次样本级原生去噪。[开发干预](results/fixed_norm_future_residual_42_dev_ordered_probe_paired.csv) · [源干预](results/fixed_norm_future_residual_42_fit_ordered_probe_paired.csv) · [当窗训练对照](results/fixed_norm_future_residual_42_dev_field_probe_paired.csv)

对其中四个不同源 Re 各取一段自主历史，冻结原有完整分支与实际后窗 Corrector，只允许当前窗的方向网络用紧接下一窗的真值作梯度更新。96 步后四个拟合样本的下一窗平均 MSE 下降 12.00%，四个样本各下降 8.19%–24.24%。使用同四个文件的其他起点，下一窗 MSE 第 24 步降低 0.78%，第 96 步增加 0.64%。这项小样本诊断计入 1,856 次样本级去噪。固定幅值读出和真实原生反馈可以拟合有利方向，裸多窗训练目前没有从合法输入提取出跨起点可迁移的方向。[隔离拟合代码](fixed_norm_future_fit_check.py) · [拟合与迁移结果](results/fixed_norm_future_residual_42_isolated_fit_metrics.csv) · [诊断预算](results/fixed_norm_future_residual_42_isolated_fit_budget.json)

A100 单样本 15 次交错运行，200 帧中位延迟为后续窗组 84.14 ms、当窗组 84.18 ms、Simple 71.24 ms。后续窗组增量峰值显存 20.35 MiB，检查点 322,086 字节。[运行成本](results/fixed_norm_future_residual_42_runtime.csv)

从 `Corrector-no-gt` 运行，复用现有完整模型和同预算 Simple 权重。

```bash
source env.sh
python -m error_transfer.fixed_norm_future_residual all
python -m error_transfer.fixed_norm_future_residual_score all
python -m error_transfer.fixed_norm_future_fit_check
```

## 局部梯度冲突与后窗可改进方向 · 2026-12-03

对每个实际自主发布窗，将完整速度的梯度分成当前窗实测损失项和经已发布历史返回的后续窗项。在每个 8×16 空间区域内联合两个速度分量和全部 20 帧，若当窗梯度与后窗梯度的内积为负，就移除当窗梯度沿后窗梯度的冲突分量。倒序对照只反转这部分梯度改动的物理帧顺序，保持区域内改动范数。普通对照保持原梯度。三个训练方式前向预测一致，训练结束后加载同一结构的完整残差模型。实际两窗的原生采样与测得的后窗梯度验证了三条回传路径。每组 77,588 个参数、六窗展开、240 步和 30,656 次样本级训练调用，同预算 Simple 为 77,496 参数。没有生成额外训练标签。[梯度路由与检查点](future_gradient_conflicts.py) · [原生调用和梯度核验](results/future_gradient_conflicts_42_audit.json) · [配对训练预算](results/future_gradient_conflicts_budget.csv)

种子 42 的训练中约 19.5% 的区域出现冲突，实际改动范数约为当窗梯度的 0.55%，约 91.9% 的改动能量在窗内后十帧。后续窗梯度与当窗梯度的平均范数比约为 38。各组均选中第 240 步。各自滚动 400 帧后，第 21–200 帧等 Re MSE，No Corrector 0.00037623、Simple 0.00031175、真实梯度组 0.00030503。真实梯度组相对 Simple 改善 +2.155% [1.780%, 2.949%]，相对普通对照为 −0.00016% [−0.00049%, +0.00046%]，相对倒序为 −0.00002%。相对 Simple 的首窗、第 21–40、第 161–200、第 201–400 帧降幅为 0.252%、2.260%、3.213%、6.167%，三个开发 Re 主区间分别改善 14.269%、1.518%、0.945%。[训练曲线](results/future_gradient_conflicts_42_ordered_curve.csv) · [自主闭环配对](results/future_gradient_conflicts_paired.csv) · [分时段与工况](results/future_gradient_conflicts_primary.csv)

在两组已有完整模型的开发轨迹上，对第 2、5、9 窗用实测未来计算梯度。把每个方向都缩放到已知前缀速度波动 RMS 的 3%，加到实际发布值上，再重算下一窗。两个底座种子 42、7 使用同一组开发文件。以下均为相对保持原发布值的下一窗物理 MSE 变化，正数为改善。只用当窗实测梯度的改善为 +1.53%、+1.47%。只用下一窗真实梯度、保持正确物理帧顺序时为 **+16.49%、+18.44%**，对应文件配对区间为 [10.11%, 24.59%]、[11.83%, 23.78%]。把这一整条梯度倒序后为 **−11.37%、−11.28%**。只作用在前十帧为 +15.89%、+15.84%，只作用在后十帧为 +16.12%、+18.07%，各自重新匹配全场扰动能量。去掉各格点窗均值仍改善 +16.44%、+18.38%，保留每帧但将空间方向按 2×2 格平均后为 +15.92%、+17.86%。每个底座另计 4,416 次样本级原生调用。[种子 42 的逐窗干预](results/future_gradient_conflicts_42_probe_paired.csv) · [种子 7 的逐窗干预](results/future_gradient_conflicts_7_probe_paired.csv) · [离线调用预算](results/future_gradient_conflicts_42_probe_budget.json)

离线诊断中的方向选择依赖实测未来，反映的是发布值经过真实冻结主干反馈的可改进空间。仅移除局部梯度冲突相对普通联合梯度的离线下一窗改善在两个底座上都接近零，与自主闭环结果一致。结束这组冲突投影的训练。后续若检验能否学习上述传播方向，应在合法输入上直接用实际后继窗速度监督，单独对照同幅值逐帧读出与整段帧序倒置。[诊断实现](future_gradient_conflicts_score.py)

A100 单样本 15 次交错运行，200 帧中位延迟为真实梯度组 84.14 ms、普通对照 84.13 ms、Simple 74.88 ms。真实梯度组增量峰值显存 19.10 MiB，检查点 319,766 字节。部署仍为每窗一次原生零起点采样、四步去噪。[实测时延](results/future_gradient_conflicts_42_runtime.csv)

从 `Corrector-no-gt` 运行，复用已发布的两组完整模型权重和同预算 Simple。

```bash
source env.sh
python -m error_transfer.future_gradient_conflicts all
python -m error_transfer.future_gradient_conflicts_score all
python -m error_transfer.future_gradient_conflicts_score probe --seeds 7
```

## 用有符号帧间变化重建完整残差 · 2026-12-03

每个预测帧先用初始观测、最近发布速度、当前原生预测及直接残差估计一个全分辨率修正。相同的逐帧特征两两输入有符号变化读出。令 `a` 为逐帧的残差估计，`D` 为所选时间边构成的差分矩阵，`d` 为学习到的差分增量。以 `‖c−a‖² + 0.5‖D(c−a)−d‖²` 的唯一最小解整体重建修正 `c`。无差分增量时逐帧估计原样通过，模型仍可用逐帧读出改变窗均值及每一帧。乱序组以相同输入和参数将前后十帧交错后建边，两端保持首尾物理帧。逐帧组将两路特征都取自本帧，两套读出独立影响本帧。三个模型均用各自实际完整发布场与真值的误差端到端训练。[模型与训练](temporal_difference_release.py)

每组 77,596 个参数，Simple 77,496 个。各组共享源序列、六窗展开、240 次更新及每组 30,656 次训练去噪，并由相同的开发规则选中末步。求解核验的双精度误差低于 9×10⁻¹⁶，单帧干预只在有边连接的模型传播到其他帧。核验第二窗损失经冻结 DiPred 对第一窗实际发布场及变化读出权重的回传，每窗零起始的调用为 99、66、33、0。[调用与结构核验](results/temporal_difference_release_42_audit.json) · [训练预算](results/temporal_difference_release_budget.csv)

在开发种子 42 的独立 400 帧滚动中，第 21–200 帧等 Re MSE，No Corrector 0.00037623，Simple 0.00031175，相邻连接 0.00030488。相邻组相对 Simple 降低 +2.204% [1.761%, 3.087%]，相对逐帧独立组为 −0.003% [−0.033%, +0.037%]，相对乱序重训为 +0.033% [−0.007%, +0.089%]，相对原完整模型为 +0.090% [−0.790%, +0.758%]。相对 Simple 的首窗、第 21–40、第 161–200、第 201–400 帧降幅为 0.221%、2.194%、3.332%、6.176%。三个开发 Re 主区间分别为 14.720%、1.831%、0.920%。[自主闭环配对](results/temporal_difference_release_paired.csv) · [分时段与工况](results/temporal_difference_release_primary.csv)

在已训练相邻模型的共同到达历史上，将变化读出置零、更换边连接或保持同一增量幅值并反转物理顺序。每次仅干预一个窗口，并在第 2、5、9 窗的替代发布后实际重算下一窗。保持真实相邻连接相对置零，使当窗相邻帧变化 MSE 增加 0.0048%，下一窗整体 MSE 降低 +0.0217% [−0.0065%, +0.0538%]，下一窗相邻帧变化 MSE 增加 0.0140%。下一窗全部速度相对等能量反序为 −0.0107%。干预使用 2,112 次样本级去噪，单独计入离线诊断。当前改动未带来可辨别的独立闭环增益。[干预配对](results/temporal_difference_release_42_probe_paired.csv) · [逐轨迹](results/temporal_difference_release_42_probe_files.csv.gz) · [诊断预算](results/temporal_difference_release_42_probe_budget.json)

A100 单样本交错运行 15 次，相邻组 200 帧中位延迟 86.10 ms，逐帧组 85.10 ms，Simple 74.02 ms。相邻组增量峰值显存 20.35 MiB，发布检查点 323,440 字节。[运行成本](results/temporal_difference_release_42_runtime.csv)

从 `Corrector-no-gt` 运行，复用发布的完整模型与同预算 Simple。

```bash
source env.sh
python -m error_transfer.temporal_difference_release audit
python -m error_transfer.temporal_difference_release train
python -m error_transfer.temporal_difference_release_score all
```

## 更早已发布帧的独立贡献 · 2026-12-03

在完整残差模型的全分辨率残差读出中加入较早的自主速度。第三个预测窗开始，原序组读取比当前输入早 20 帧的一整窗发布值。打乱组使用完全相同的 20 帧空间场，按发布时刻改变时间排列。近期对照在对应通道读取最近 20 帧。三组的前两个预测窗都沿用合法初始观测作为这一路输入，保留原网络的初始观测、最近历史及同次主干特征。折叠原网络的固定通道置换后，各组有 77,565 个参数，同容量 Simple 有 77,496 个。训练使用相同起点、240 次更新、六窗回传和每组 30,656 次样本级训练去噪。三组与 Simple 都选中末步。检查验证第三窗确实读取第一窗发布值，打乱逐格保留相同输入，第三窗损失能沿读出回到第一窗，每窗为一次零起始、99、66、33、0 去噪。[实现](delayed_history.py) · [调用和梯度核验](results/delayed_history_42_audit.json) · [训练预算](results/delayed_history_budget.csv)

种子 42 从各自初始观测滚动 400 帧。第 21–200 帧的等 Re MSE，No Corrector 0.00037623，Simple 0.00031175，原序组 0.00030494。原序组相对 Simple 降低 +2.183% [1.804%, 3.014%]，相对近期对照为 −0.014% [−0.081%, +0.047%]，相对打乱为 +0.011% [−0.014%, +0.025%]，相对原完整模型为 +0.070% [−1.001%, +0.876%]。相对同预算 Simple 的首窗、第 21–40、161–200 和 201–400 帧降幅分别为 0.289%、2.332%、3.211% 和 6.139%。三个开发 Re 在主区间分别改善 14.513%、1.582% 和 0.947%。[文件配对](results/delayed_history_paired.csv) · [逐时段及工况](results/delayed_history_primary.csv)

在该模型自主到达的第 3、6、9 窗固定最近历史及原生预测，仅替换较早历史读出。下一窗对每个修改后的预测重新运行原主干，跨窗支路统一读取原先的最近历史。原序相对打乱使当窗 MSE 降低 +0.0004%，下一窗为 +0.0002% [−0.014%, +0.012%]。相对替换为最近历史，下一窗为 −0.003% [−0.017%, +0.007%]。保留同一组较早帧的时间均值，相对原序的下一窗分数也在配对波动内。原序组读出的场量 RMS 为 0.000032，打乱输入造成的发布差 RMS 为 0.000011。干预另计 2,400 次样本级去噪。较早发布帧的加入及其真实顺序均未提供可辨别的闭环收益，保留双种子完整残差模型作为精度参照。[单窗干预](results/delayed_history_42_probe_paired.csv) · [逐轨迹](results/delayed_history_42_probe_files.csv.gz) · [诊断预算](results/delayed_history_42_probe_budget.json)

单样本 A100 上 15 次交错运行的 200 帧中位耗时，原序组 86.31 ms，近期组 86.29 ms，Simple 75.18 ms。原序组增量峰值显存 19.42 MiB，发布检查点 321,842 字节。[实测开销](results/delayed_history_42_runtime.csv)

从 `Corrector-no-gt` 运行，复用已发布的完整残差和同预算 Simple 检查点。

```bash
source env.sh
python -m error_transfer.delayed_history audit
python -m error_transfer.delayed_history train
python -m error_transfer.delayed_history_score all
```

## 对齐同一物理变化的窗口边界与窗内视图 · 2026-12-03

每个源批次包含同一文件内两对起点相差 4 帧的轨迹，四条路径都只在初始化时读取 20 帧实测速度，再各自反馈已发布速度。每两个相隔 4 帧的路径中，一条轨迹的每窗接缝会出现在另一条的窗内。提取接缝前后各 4 帧的速度变化，两类时间分界均逐帧核对。辅助项对齐两条预测在同一物理事件上的实际增量误差。反序对照保留各自实测标签，只反转窗内误差增量的四个位置；实测增量对照以同样两份已有速度直接监督接缝与窗内增量。完整速度场的监督在每一组并行保留。部署独立滚动，每窗使用一条零起始轨迹及四次原生去噪。[配对与训练](boundary_phase_training.py) · [真实时刻、原生去噪与梯度核验](results/boundary_phase_training_42_audit.json)

样本、优化器、六窗回传、160 次更新与每组 20,816 次训练去噪沿用上一次近邻起点训练，完整模型参数量 77,588，Simple 参数量 77,496。普通完整与 Simple 使用完全相同起点和预算的已发布检查点。不同配对的原始辅助损失差异很大，使用 16 个源训练批次的冻结起始预测，把辅助项对相邻两个发布值的初始梯度范数的均方根定标为直接场梯度的 20%。本轮采用发布梯度定标，等初始损失量级的试跑单独留档。正式定标另计 2,128 次去噪，三组权重分别为 0.7003、0.0939、0.0517。[预算与起点摘要](results/boundary_phase_training_budget.csv) · [梯度和损失定标](results/boundary_phase_training_42_calibration.json)

种子 42 自主预测第 21–200 帧的等 Re MSE，No Corrector 0.00037623、Simple 0.00031224、同物理时间配对 0.00030475。对齐组相对 Simple 的降幅 2.400% [+1.895%, +3.309%]，相对普通完整续训为 +0.087% [-0.040%, +0.520%]，相对反序为 +0.080%，相对只监督实际增量为 +0.084%。选中权重为 `aligned` 第 80 步、`reversed` 第 80 步、`boundary` 第 80 步、`field` 第 80 步、`simple` 第 0 步。固定第 160 步相对普通完整续训为 +0.106%，相对同末步 Simple 为 +3.020%。[自主预测配对](results/boundary_phase_training_paired.csv) · [固定末步对照](results/boundary_phase_training_fixed_paired.csv) · [分时段与工况](results/boundary_phase_training_primary.csv)

在两个相位各自滚动的开发轨迹上，普通完整起始模型的相位差异项占平均增量误差能量的 0.63%（4 帧偏移）、0.69%（10 帧偏移）。固定末步，对齐组相对普通续训在 4 帧开发配对的相位差异误差改善 +5.267%，在训练未使用的 10 帧偏移为 +2.619%。实际接缝增量的物理 MSE 降幅分别为 +0.066% [+0.045%, +0.117%] 和 +0.062% [+0.052%, +0.123%]，训练复算的接缝增量改善为 +0.086%。相对起始完整模型，对齐组的相位差异误差在两个偏移下分别增加 4.32% 和 10.61%。[跨相位与真值诊断](results/boundary_phase_training_phase_paired.csv) · [相位能量分解](results/boundary_phase_training_phase_summary.csv) · [诊断成本](results/boundary_phase_training_phase_budget.json)

单样本 A100 交错重复 15 次，200 帧中位延迟，对齐组 83.48 ms、普通完整续训 83.56 ms、Simple 74.59 ms。对齐组增量峰值显存 19.10 MiB，发布检查点 320,036 字节。[实际运行成本](results/boundary_phase_training_42_runtime.csv)

从 `Corrector-no-gt` 运行。普通完整和 Simple 检查点沿用近邻起点训练。

```bash
source env.sh
python -m error_transfer.boundary_phase_training audit
python -m error_transfer.boundary_phase_training train
python -m error_transfer.boundary_phase_score score
python -m error_transfer.boundary_phase_score summary
python -m error_transfer.boundary_phase_score probe
python -m error_transfer.boundary_phase_score runtime
```

## 分离当窗与后窗对全分辨率数值支路的监督 · 2026-12-03

完整残差模型和一个全分辨率连续数值支路共同发布完整速度。支路每帧逐粗格点预测四个子格的双分量数值；输入是初始观测、自主历史、同次主干速度及直接残差。将原模型两处固定的帧内通道循环与线性合并吸收到卷积权重中，保留直接模型的前向表示及可训练性。新增支路零初始化，四个训练组使用相同网络和发布公式。后窗组在当窗损失内将该支路的本次输出置为常数，允许后窗误差经冻结主干回到发布值；当窗组只隔断该支路的后窗梯度；联合组两条路径均开放。反序组的前向场不变，只把后窗传给该支路的梯度沿 20 个物理帧倒序。直接残差在所有组中保留完整回传。[实现与训练入口](downstream_residual.py)

所有变体在源先后两窗实算中共享逐元素相同的发布值，零起始、99、66、33、0 四次调用均被核验。用同一条实测后窗的发布梯度核验了严格零梯度和反序路由。每组训练 77,565 个参数、240 步、同一批起点与六窗回传，训练主干样本级调用 30,656 次；同预算 Simple 77,496 个参数。没有额外的误差标签生成。[梯度核验](results/downstream_residual_42_audit.json) · [预算](results/downstream_residual_budget.csv)

在两种已有完整模型的共同设置下，从第 2、5、9 窗发布计算当窗目标与紧接下一窗目标对当前速度的梯度。按已知前缀尺度归一化并以 Re 和开发文件等权，种子 42 与 7 的当窗和下一窗梯度余弦均值为 0.031、0.031。在前十帧单独计算时，余弦为负的比例为 51.6%、60.1%。下一窗目标梯度能量在当前发布后十帧占 96.9%、96.8%。梯度诊断使用实测未来，单独记录调用预算。[空间时间分解](results/downstream_residual_gradient_summary.csv) · [样本](results/downstream_residual_gradient_files.csv.gz) · [诊断预算](results/downstream_residual_gradient_budget.json)

种子 42 的各组从同一批初始观测各自滚动 400 帧。第 21–200 帧的物理 MSE，No Corrector 为 0.00037623、Simple 为 0.00031175、纯后窗组为 0.00030489。纯后窗相对 Simple 变化 +2.201% [+1.803%, +3.053%]，相对只收当窗梯度 +0.044% [-0.046%, +0.176%]，相对反序 -0.022% [-0.077%, +0.064%]，相对联合组 -0.019%，相对原完整残差 +0.088%。开发选择全部保留第 240 步。[闭环配对](results/downstream_residual_paired.csv) · [统一末步](results/downstream_residual_fixed_paired.csv) · [逐工况与分时段](results/downstream_residual_primary.csv)

固定末步权重并比较同一模型的实际到达历史，后窗组新增数值支路的 RMS 为 0.00006，时间波动能量占 25.9%，前、后十帧的 RMS 分别为 0.00006、0.00006。保留支路相对置零的当窗 MSE 降幅为 -0.0067%，单窗干预后的下一窗为 -0.0055% [-0.073%, +0.074%]，相对保持窗均值为 -0.0070%，相对实际场反序为 -0.0416%。单样本 A100 上的 200 帧中位延迟，纯后窗组 84.46 ms、Simple 73.52 ms，纯后窗增量峰值显存 20.35 MiB、发布检查点 321,807 字节。部署各窗为同一原 DiPred 的一次零起始预测。[单窗干预](results/downstream_residual_probe_paired.csv) · [分支幅值统计](results/downstream_residual_branch_stats.csv) · [运行成本](results/downstream_residual_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.downstream_residual audit
python -m error_transfer.downstream_residual train
python -m error_transfer.downstream_residual_score score
python -m error_transfer.downstream_residual_score summary
python -m error_transfer.downstream_residual_score probe
python -m error_transfer.downstream_residual_score gradient --seeds 42 7
python -m error_transfer.downstream_residual_score runtime
```

## 连续位置修正的三窗诊断与闭环训练 · 2026-12-03

### 由实测速度拟合连续位置与数值修正

固定各自自主滚动的完整残差模型，在第 2、5、9 个物理窗发布后调整连续的局部位置、两分量幅值及剩余数值。空间位移和加法各用两分量、5×4×8 的系数格点，位置加幅值与加法加幅值各用四分量。两个速度分量共用坐标位移并分别调整幅值。每个坐标方向的位移不超过两格，幅值乘子在 0.75–1.25 之间，加法分量限于初始观测波动 RMS 的 2.5 倍。距测量区域及内部缺测边界两格以内的像素保持原预测。拟合只访问偶数物理帧的一个棋盘颜色，保留对侧颜色的奇数帧评估。联合拟合通过实际的下一次原 DiPred 发布对同样保留法的当窗和下一窗做监督。第三窗的全部真值只参与评估。原向、对称重采样和时间反序共用同一组位置系数；按原生发布逐窗实算两个后继窗。[离线程序](closure_deformation.py) · [开发机理预算](results/closure_deformation_dev_42_budget.json) · [逐样本范围](results/closure_deformation_dev_42_files.csv.gz)

只拟合当窗时，两个开发种子的位置加幅值相对等自由度数值加法，保留帧和网格上的当窗物理 MSE 降幅为 +7.456%、+7.861%，下一窗为 +3.561%、+2.957%，两个开发文件区间均跨零。下一窗相对对称重采样为 +4.993%、+5.396%，相对时间反序为 +8.706%、+8.293%。保留当窗位置和方向可以解释一部分后续误差。改为联合拟合当窗和下一窗，位置对数值加法的下一窗收益为 -13.622%、-13.916%，第三窗为 -4.341%、-4.147%。这组离线比较复用了原模型种子 42 和 7 的同一开发文件，源工况各抽一个文件做描述性核对，所有离线评估累计 61,744 次样本级去噪。联合拟合的结果用于衡量可表达范围；部署学习只接收合法观测。[当窗与未来的配对](results/closure_deformation_paired.csv) · [逐工况](results/closure_deformation_summary.csv)

### 合法输入的六窗闭环训练

在完整残差模型上加一个零初始化的小型全卷积读出，允许原残差参数与读出共同更新。三组沿用同一版冻结 DiPred，各自在自主到达历史上的完整残差后分别施加时变位移加幅值、共用窗内位置加幅值、数值残差加幅值。各自训练 80,688 个参数、240 步和 30,656 次训练去噪，来源、顺序、六窗回传及优化预算相同。Simple 沿用同源预算的相同历史训练，参数量为 77,496。第一、二窗的四次原生调用、零起始逐元素一致及后窗梯度均已核验。[训练与部署读出](closure_deformation_train.py) · [训练预算](results/closure_deformation_learned_budget.csv) · [两窗核验](results/closure_deformation_learned_42_audit.json)

种子 42 在开发第 21–200 帧的物理 MSE，No Corrector 0.00037623、匹配 Simple 0.00031175、时变形变 0.00030480。时变形变相对匹配 Simple 降低 2.229% [+1.851%, +3.057%]，相对同容量数值加法 +0.045% [+0.025%, +0.117%]，相对窗内共用位置 -0.008% [-0.013%, -0.000%]，相对原完整残差 +0.116%。四组权重均在第 240 步选中。[自主闭环配对](results/closure_deformation_learned_paired.csv) · [统一末步对照](results/closure_deformation_learned_fixed_paired.csv) · [逐工况和时段](results/closure_deformation_learned_primary_groups.csv)

以同一个学习模型、同一到达历史和原生速度比较当前发布。在固定末步权重处，开发时变位移的 RMS 为 0.005 格，去掉窗均值后的变化 RMS 为 0.001 格，同一格点布局上当窗真值拟合约为 0.58 格。位移相对同权重零位移的当窗 MSE 降幅为 +0.0084%，单窗干预后下一窗为 -0.0029% [-0.027%, +0.024%]，相对同权重时间反序为 -0.0093% [-0.023%, +0.000%]。单样本 A100 上，200 帧的中位延迟为时变形变 89.91 ms、数值加法 86.25 ms、Simple 73.83 ms，形变增量峰值显存 19.42 MiB、检查点 334,917 字节。每窗沿用零起始单轨迹的四次原生去噪。[同历史位移诊断](results/closure_deformation_learned_probe_paired.csv) · [位移统计](results/closure_deformation_learned_rms_summary.csv) · [资源成本](results/closure_deformation_learned_42_runtime.csv)

从 `Corrector-no-gt` 运行。离线拟合程序单独生成测量结果，学习训练直接使用实测未来速度监督。

```bash
source env.sh
python -m error_transfer.closure_deformation scan
python -m error_transfer.closure_deformation summary
python -m error_transfer.closure_deformation_train audit
python -m error_transfer.closure_deformation_train train
python -m error_transfer.closure_deformation_score score
python -m error_transfer.closure_deformation_score summary
python -m error_transfer.closure_deformation_score probe
python -m error_transfer.closure_deformation_score runtime
```

## 窗口内联合排序与候选局部修正 · 2026-12-03

复用上一轮同能量局部干预的实测物理收益。每个发布窗口的 24 个候选共享一个嵌入网络，每个候选读取本身、全窗汇总、另一半窗的对应区段及同半窗的相邻区段。位置波形选择和施加的正负方向由两个输出分别估计。排序组在同一窗口的候选之间学习实测收益顺序，也把零改动纳入排序。绝对回归组用相同网络监督每种位置波形的最优实测收益，符号分支使用同一回归目标。打乱邻接组用完全相同的排序损失，改变参与邻接的半窗和区段索引。三组的输入、参数量、采样顺序、320 次更新及源工况留出一致。训练复用源组 57,408 次已产生的原生去噪，新增训练标签采样为零。联合排序读出约 8 千参数，基础完整残差模型冻结。[实现](local_pulse_ranking.py) · [训练](local_pulse_ranking_score.py) · [训练划分与曲线](results/local_pulse_ranking_fit_manifest.json) · [源内训练曲线](results/local_pulse_ranking_fit_curves.csv)

开发共享历史上，分数相对实测收益的加权成对一致率，在底座种子 42 从绝对回归 72.0% 提高到排序 76.5%，在底座种子 7 从 72.0% 提高到 76.3%。打乱邻接两次为 76.0% 和 76.7%。排序器选中最优位置波形的比例为 19.4% 和 18.1%。相对绝对回归，实际选择对应的两窗平均物理 MSE 改善为 +0.005% 和 -0.305%。种子 7 的开发评分复用同一个以种子 42 源标签训练的读出器，两者使用同一批开发文件。[排序一致率](results/local_pulse_ranking_pair_concordance.csv) · [共享历史的真实收益](results/local_pulse_ranking_choices_paired.csv) · [选择分布](results/local_pulse_ranking_selection.csv)

在同一记录的历史中交换模式与符号预测。用绝对回归的符号预测固定排序组的模式，下一窗相对绝对回归的 MSE 改善为 -0.406%、-1.260%。固定实际选中的带符号修正，只用实测未来撤销有害操作，种子 42 和 7 的下一窗 MSE 相对零改动改善 +0.337%、+0.510%。这组接受实验只衡量当前推荐动作中可保留的收益。[符号交换](results/local_pulse_ranking_sign_exchange_paired.csv) · [实测收益筛选](results/local_pulse_ranking_acceptance_paired.csv)

自主滚动的第 21–200 帧，排序组相对匹配 Simple 降低 1.827% 和 2.082% MSE，包含附加读出的容量和训练开销。相对不加读出的完整残差模型，变化为 -0.453%、-0.400%；相对同容量绝对回归为 -0.155% [-0.624%, +0.427%] 和 -0.207% [-1.272%, +0.625%]。每模型每个开发种子实际运行 1,920 次原生去噪，均从首 20 帧观测起步并反馈自身发布速度。[闭环成对结果](results/local_pulse_ranking_natural_paired.csv) · [逐时段与工况](results/local_pulse_ranking_natural_summary.csv) · [实际调用预算](results/local_pulse_ranking_natural_budget.json)

向量化只构造局部候选并在选择后写回完整速度网格。旧标量读出的两种实现用相同权重、单样本 A100 各交错重复 15 次。200 帧中位延迟从 156.39 降至 91.38 ms，以及从 155.17 降至 90.56 ms。两次各两条十窗轨迹的输出最大绝对差低于 5.1×10⁻⁷。相同 H200 计时程序中，新排序组种子 42 中位延迟 86.80 ms、增量峰值显存 18.45 MiB，共 85,622 个参数。推理入口加载的基础权重及新训练档案合计 674,274 字节。[同权重计时](results/local_pulse_ranking_implementation_runtime.csv) · [逐窗一致性](results/local_pulse_ranking_implementation_audit.json) · [模型运行成本](results/local_pulse_ranking_42_runtime.csv)

从 `Corrector-no-gt` 运行。源与开发的局部干预结果沿用上一轮公开文件。

```bash
source env.sh
python -m error_transfer.local_pulse_ranking_score fit
python -m error_transfer.local_pulse_ranking_score natural
python -m error_transfer.local_pulse_ranking_analysis
python -m error_transfer.local_pulse_ranking_analysis --runtime
```

## 同能量局部修正的后窗响应与选择 · 2026-12-03

冻结完整残差模型后，将已发布校正分为两个十帧段和四个连续的 16 列空间区段。每个区段构造去该段均值的原序波形、段内反序波形与段均值三种方向。用同一个空间余弦窗保持支持范围，每种方向的全场均方根幅值都定为初始观测波动的 6%。在同一个真实到达的模型历史上，对第 2、5、9 个窗口的发布施加正负等量改动并各自计算下一窗。比较半差幅值、扰动相对实测未来的有符号收益及实际 MSE。种子 42 使用 46 个源文件各两个起点和 24 个开发轨迹，种子 7 重放同一批开发轨迹上的机制。源干预标签 57,408 次样本级原生去噪，各开发机制重放各 14,976 次，离线合计 87,360 次。冻结模型的常规发布走同一原生采样器。[实现](local_pulse_credit.py) · [源预算](results/local_pulse_credit_42_fit_budget.json) · [开发复现预算](results/local_pulse_credit_7_dev_budget.json)

开发集第 17–32 列的有序扰动，在种子 42 中前、后半段的下一窗响应与输入 RMS 比为 0.209 和 1.487，种子 7 为 0.242 和 2.366。晚段相对早段的响应幅值倍数为 7.12 和 9.77。复制的是响应幅值，真实误差收益进一步由正负方向和空间放置决定。[两种子逐区段结果](results/local_pulse_credit_transfer_replication.csv) · [文件配对](results/local_pulse_credit_late_early_paired.csv)

三个同容量读出器分别以实际当窗、下一窗或两窗平均 MSE 的正负收益为监督。输入是合法的初始与最近历史、当窗原生速度、已算出的完整残差及候选局部方向。三组使用同一源标签、采样次序和优化步数，按整组 Re 做五折源交叉拟合，再用全部源文件训练用于开发评分的三组权重。源留出 Re 上，两窗联合读出相对零扰动的下一窗改善 -0.256%。开发共享历史上，相同读出的下一窗改善 +0.060% [-0.185%, +0.214%]，两窗平均改善 -0.290%。[源留出与开发](results/local_pulse_credit_selection_paired.csv) · [划分和拟合设置](results/local_pulse_credit_42_fit_manifest.json)

固定联合读出器，用开发实测未来替换单个选择因素。保持已选模式，仅更换正负方向或撤销，下一窗改善 +0.131%。保持波形类别、让读出器负责每个候选的正负方向，仅重新选择空间区段与半段时间，改善 +0.734%。只换波形但固定位置及时段，改善 +0.138%；同时重选位置、时段和波形，且每个候选仍采用读出器的方向，改善 +1.882%。用实测同时选择全部因素，改善 +2.196%。各结果均相对同一不加扰动的父窗发布，且是共享到达历史上的离线反事实。[位置、波形与符号配对](results/local_pulse_credit_42_factorial_paired.csv)

在各自自主 H400 轨迹上，联合读出的第 21–200 帧 MSE 相对匹配 Simple 下降 1.829% [+1.141%, +2.687%]，相对不加读出的完整残差为 -0.450% [-1.143%, +0.195%]，相对只学习当窗收益的同容量读出为 +0.020%。每个模型都仅由首 20 帧实测速度初始化，四次原生去噪发布一次。单样本 A100 的 200 帧中位延迟，联合读出 156.68 ms、原完整残差 82.86 ms、Simple 73.86 ms。联合读出有 83,446 个参数，增量峰值显存 18.45 MiB。当前实现复用完整模型权重加一个含三组训练状态的档案，两个实际读取的文件合计 593,866 字节。[自主闭环三组和定位对照](results/local_pulse_credit_natural_paired.csv) · [逐时段与工况](results/local_pulse_credit_natural_summary.csv) · [资源成本](results/local_pulse_credit_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.local_pulse_credit
python -m error_transfer.local_pulse_credit --seeds 7 --roles dev
python -m error_transfer.local_pulse_credit_score fit
python -m error_transfer.local_pulse_credit_score natural
python -m error_transfer.local_pulse_credit_analysis
```

## 逐格点学习分数帧位移 · 2026-12-03

最后一个空间残差块从当前帧特征读出两个四组通道的位移。在当窗 20 帧的特征序列内以三次插值重新读取特征，位移上限四帧，通过已有的两条通道组合路径进入完整残差解码。初始位移为零，三组的首窗发布逐元素一致。时间差分对照在原时刻用中心差分乘位移，与分数帧插值在零位移处具有相同的一阶梯度。逐帧对照在每个通道组内部作分数索引。三组均训练 78,108 个参数，Simple 保持三层卷积和 77,496 个参数。各组源起点、六窗反传、240 步及 30,656 次样本级训练去噪一致，复用已公开的同设置 Simple 权重。[实现](adaptive_frame_alignment.py) · [实际梯度与采样核验](results/adaptive_frame_alignment_42_audit.json) · [预算](results/adaptive_frame_alignment_budget.csv)

种子 42，自主预测第 21–200 帧的等 Re 物理 MSE，No Corrector 为 0.00037623、Simple 为 0.00031175、分数帧对齐为 0.00030503。对齐相对 Simple 降低 2.156% [+1.781%, +2.947%]，相对同容量的局部差分和逐帧调制分别为 -0.00015%、-0.028%。四组选中权重均来自第 240 步。[成对闭环](results/adaptive_frame_alignment_paired.csv) · [固定步数](results/adaptive_frame_alignment_fixed_paired.csv) · [逐时段、逐工况三组结果](results/adaptive_frame_alignment_three_way.csv)

固定输入历史、单轨迹主干场及末步特征，分数帧对齐的实测四帧残差差 MSE 相对局部差分组在源训练重放为 +0.0006%、在开发为 +0.0005%。同一套权重中，相对零位移的改善低于 0.0001%，相对各格点共享本帧空间平均位移为 +0.0001%。开发有效位移的均方根为 0.282 帧，其中格点间差异为 0.222 帧。仅干预第 2、5、9 窗，然后恢复同一个对齐网络，下一窗物理 MSE 相对零位移干预为 +0.0001% [-0.003%, +0.003%]，相对同权重的局部差分干预为 +0.001% [-0.002%, +0.005%]。该诊断单独计入反事实主干调用。[有符号变化和后窗配对](results/adaptive_frame_alignment_probe_paired.csv) · [实际位移](results/adaptive_frame_alignment_offset_summary.csv) · [诊断预算](results/adaptive_frame_alignment_probe_budget.json)

在同三个开发窗口固定权重和历史，以实测未来对局部位移做 24 步离线优化。分数帧位移相对零位移使当前窗口的物理 MSE 变化 +1.091% [+1.074%, +1.112%]，真实四帧残差差 MSE 变化 +1.053%。在相同优化步数和自由度下，相对局部时间差分拟合和逐帧通道拟合的物理 MSE 变化分别为 -0.068%、-3.586%。逐帧通道拟合相对零位移降低 4.51% 的物理 MSE。这一结果衡量已训练读出的位移可表达性。[离线拟合配对](results/adaptive_frame_alignment_oracle_paired.csv) · [离线预算](results/adaptive_frame_alignment_oracle_budget.json)

单样本 A100 交错重复 15 次，200 帧推理中位耗时为对齐 90.34 ms、时间差分 86.87 ms、逐帧 90.29 ms、Simple 74.25 ms。对齐和 Simple 增量峰值显存分别为 24.41、20.20 MiB。推理每窗生成一条轨迹，实际按 [99,66,33,0] 去噪四次。[计时、参数和文件大小](results/adaptive_frame_alignment_42_runtime.csv)

从 `Corrector-no-gt` 运行。Simple 检查点由多尺度时间坐标实验按共同训练计划已生成并发布。

```bash
source env.sh
python -m error_transfer.adaptive_frame_alignment audit
python -m error_transfer.adaptive_frame_alignment train
python -m error_transfer.adaptive_frame_alignment_score score
python -m error_transfer.adaptive_frame_alignment_score summary
python -m error_transfer.adaptive_frame_alignment_score probe
python -m error_transfer.adaptive_frame_alignment_score oracle
python -m error_transfer.adaptive_frame_alignment_score runtime
```

## 多尺度时间坐标中的完整残差 · 2026-12-03

最后一个空间残差块保留逐帧读出，并增加两种已有通道的时间坐标读法。空间预激活投影到二叉分组的 20 个正交时间坐标。每个非均值坐标比较该段前后两组，覆盖 2、3、5、10、20 帧。一个读出保留系数的符号并作有界非线性，另一个用所处较长时段的系数调节同一变化，再把两类特征合成到物理时间。最终网络仍输出两分量完整残差。连续分组和交错分组只改变这 20 个物理帧的排列，逐帧组使用等维恒等坐标。三组参数量均为 77,588，无新增可训练参数。原块通道重排折叠进合并权重，源样本上改造前后初始发布的最大偏差为 3×10⁻⁸，第二窗梯度实际回到第一窗发布。使用完整场实测监督，各臂新训练 30,656 次样本级去噪，无额外标签生成。[实现](multiscale_residual.py) · [两窗核验](results/multiscale_residual_42_audit.json) · [训练预算](results/multiscale_residual_budget.csv)

种子 42 的以下结果来自各自发布的滚动历史。开发选模选中 `ordered` 第 240 步、`interleaved` 第 240 步、`field` 第 240 步、`simple` 第 240 步。第 21–200 帧，连续分组相对匹配 Simple 降低 2.157% MSE [+1.773%, +3.034%]，相对逐帧多读出为 +0.013% [+0.002%, +0.041%]，相对同架构的交错分组为 -0.006% [-0.015%, +0.013%]。四组选中权重和固定步数对照共用第 240 步的预测。正式三组第 21–200 帧的速度 MSE 依次为 No Corrector 0.00037623、匹配 Simple 0.00031175、连续分组 0.00030502。[闭环配对](results/multiscale_residual_paired.csv) · [固定步数对照](results/multiscale_residual_fixed_paired.csv) · [三组分时段及工况](results/multiscale_residual_three_way.csv)

固定第 240 步权重并共享同一完整模型的到达历史、原生场和末步特征时，连续分组相对交错分组的真实四帧残差差 MSE 变化为源训练重放 +0.001%、开发 +0.003%。相对起始完整模型的开发四帧残差差 MSE 降幅为 -0.078%。在连续组内部互换时间坐标时，正确顺序相对交错坐标的四帧差改善 +0.002%，较长时段条件相对只读当前坐标的四帧差改善 +0.002%。替换为交错坐标所引起的四帧修正变化，能量占待修正残差差能量的 0.0001%。所有比较直接使用有符号实测残差或实测残差差，分尺度 MSE 加权还原完整时空 MSE。[固定历史分尺度配对](results/multiscale_residual_scales_paired.csv) · [有符号方向和逐工况](results/multiscale_residual_scales.csv) · [机制评分计算量](results/multiscale_residual_scales_budget.json)

A100 单样本在 15 次交错重复中的 H200 延迟中位数，连续分组 84.70 ms、逐帧 84.70 ms、Simple 74.09 ms。连续分组与 Simple 的增量峰值显存分别为 20.66、20.20 MiB。每个模型实际核验每窗 [99,66,33,0] 四次计算，检查点大小及参数字节同表。[成本](results/multiscale_residual_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.multiscale_residual audit
python -m error_transfer.multiscale_residual train
python -m error_transfer.multiscale_residual_score score
python -m error_transfer.multiscale_residual_score summary
python -m error_transfer.multiscale_residual_score scales
python -m error_transfer.multiscale_residual_score runtime
```

## 同文件相邻起点的真实时序差监督 · 2026-12-03

每个源批次取同一文件的四个实测起点，相对起点为 0、4、128、132 帧。四条轨迹只读各自起点的首 20 帧实测历史，再按各自发布自主滚动。相邻组监督间隔 4 帧的两对，远距组监督间隔 128 帧的两对。两组使用完全相同的四条轨迹和单轨迹实测 MSE，辅助项直接监督不同真实未来之间的有符号速度差。它等价于约束对应的真实残差差，训练标签由当前预测和实测速度构成。用 16 个源训练批次上的冻结起始模型定标，使两种辅助项在起始评分时都约占普通 MSE 的 10%。相邻和远距权重分别为 0.34281、0.20412，定标额外消耗 2,128 次样本级去噪。实际两窗梯度核验覆盖了原生去噪和第一窗发布值。[训练和起点选择](origin_pair_training.py) · [源定标](results/origin_pair_training_42_source_scale.json) · [两窗核验](results/origin_pair_training_42_audit.json)

种子 42 各臂训练 160 步、六窗回传及 20,816 次样本级去噪。匹配 Simple 和普通完整模型均使用同一批次日程。相邻配对第 21–200 帧闭环 MSE 相对 Simple 降低 2.337%，相对普通完整续训为 +0.0223%，文件配对区间为 [-0.0896%, +0.0887%]。相对远距组为 +0.0688%。第 201–400 帧相对 Simple 的降幅为 5.45%。[预算](results/origin_pair_training_budget.csv) · [闭环配对](results/origin_pair_training_paired.csv) · [首窗、末段和工况](results/origin_pair_training_summary.csv)

在同一批校准源起点重放，相邻真差 MSE 相对普通完整续训降低 0.055%，固定第 160 步时，相对远距组降低 0.035%。在另外的开发起点四元组上，相邻训练相对普通续训对真实四帧相位差的估计，MSE 降幅为 +0.0504%，相对选中的远距组为 -0.1859%，该对照保留了起始权重。固定在第 160 步比较，真实四帧差的降幅相对远距组为 +0.0268% [+0.0194%, +0.0322%]，相对普通完整续训为 +0.0504%。对应两预测覆盖同一实测帧时，选中检查点的跨起点差异 MSE 相对普通续训降低 2.0261%。这两项分别检验真实不同相位的准确估计及同一物理帧的一致性。相邻实测残差差方向的修正余弦，相邻训练为 -0.0029、普通续训为 -0.0047。[源训练拟合](results/origin_pair_training_source_fit.csv) · [开发真实差与重叠](results/origin_pair_training_phase_paired.csv) · [固定 160 步对照](results/origin_pair_training_phase_fixed_paired.csv) · [有符号补偿](results/origin_pair_training_phase_summary.csv)

各模型部署沿用原架构及每窗 [99,66,33,0] 的单轨迹采样。单样本 A100 上 200 帧中位延迟，相邻组 82.51 ms，普通完整续训 82.51 ms，Simple 73.45 ms。额外源校准和配对机制评分各自计账。[运行成本](results/origin_pair_training_42_runtime.csv) · [源拟合预算](results/origin_pair_training_source_fit_budget.json) · [开发相位预算](results/origin_pair_training_phase_budget.json)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.origin_pair_training audit
python -m error_transfer.origin_pair_training train
python -m error_transfer.origin_pair_score score
python -m error_transfer.origin_pair_score summary
python -m error_transfer.origin_pair_score phase
python -m error_transfer.origin_pair_score phase-fixed
python -m error_transfer.origin_pair_score runtime
```

## 同一真实未来下的正负历史配对训练 · 2026-12-02

把同一发布窗中的完整模型与匹配 Simple 的零时间均值修正差，正负等量加入下一窗的两个输入历史；两个实际产生的下一窗预测共享同一实测速度。配对子窗之后按预先记录的一条分支继续滚动，主干冻结，后窗损失可以反传到前一窗发布。配对误差分为预测中点的实测 MSE 与两预测半差的能量。权重为 1 时恰等于普通双样本监督。按源集已有的被扰动发布响应定标，对相同扰动的半差取 12.619 倍权重，定标目标是在配对子窗增加约一成误差权重。完整训练后实测增加项相对配对子窗普通误差为 7.41%。[配对目标与训练](paired_history_training.py) · [源集定标](results/paired_history_training_source_weight.json) · [实际后窗梯度](results/paired_history_training_42_audit.json)

同时训练等能量反序高权重、原序普通双样本监督、相同历史的普通完整模型和匹配 Simple。相同历史对照的两条输入逐元素相同，保持相同批量和调用数。五个模型均从各自匹配权重开始，160 步使用相同源时段、闭环展开和配对时刻。每臂训练 23,104 次样本级主干调用，其中成对子窗增加 2,560 次；各臂额外计算的固定 Simple 读出均为 640 个样本。推理各自自主滚动，每窗仅原生 [99,66,33,0] 四次。配对没有进入部署路径。[训练预算](results/paired_history_training_budget.csv)

种子 42 在开发第 21–200 帧，原序高权重相对等预算 Simple 的 MSE 降幅为 2.368%，相对普通完整模型为 +0.0300%，文件配对区间为 [-0.2321%, +0.7433%]；相对原序普通双样本监督为 +0.0221%，相对等能量反序高权重为 +0.0357%。第 201–400 帧相对匹配 Simple 的降幅为 +6.54%。[自然闭环配对](results/paired_history_training_paired.csv) · [各时段与工况](results/paired_history_training_summary.csv)

在共享到达历史下施加相同的原序正负扰动，原序高权重相对原序普通配对使半差能量减少 +0.11395 个无扰动参照 MSE 百分点（配对区间 [+0.08451, +0.14677]）。成对预测的中点 MSE 改善 -0.00430 个百分点，双样本总 MSE 改善 +0.10965 个百分点。两臂相对原生半差抵消的能量比例为 36.54% 与 28.63%。该分解单独测量了对同一次干预的响应和对真实速度的拟合。自然闭环收益仍不足以支持扩大这条训练权重方案。[严格共享条件的配对误差](results/paired_history_training_pair_delta.csv) · [绝对响应及误差](results/paired_history_training_pair_summary.csv)

单样本 A100 上 200 帧，中位延迟为原序高权重 83.00 ms、普通完整模型 83.01 ms、Simple 74.25 ms。原序与普通完整模型均为 77,588 参数。[计时与权重文件](results/paired_history_training_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.paired_history_training audit
python -m error_transfer.paired_history_training train
python -m error_transfer.paired_history_score score
python -m error_transfer.paired_history_score summary
python -m error_transfer.paired_history_score probe
python -m error_transfer.paired_history_score runtime
```

## 用完整模型与 Simple 的时序修正差扰动训练历史 · 2026-12-02

从同一初始状态和同一次原生样本读取两个已匹配修正头。在训练的一个随机父窗内，取当前完整修正减等信息 Simple 修正的差，去掉逐格的 20 帧均值。用这一时序方向的正或负改变后续反馈历史，并对照该方向的反序以及等能量自身波形。相同训练样本、闭环长度、干预位置和符号。完整模型收到额外的 Simple 输出只用于形成训练历史，其训练标签始终是实际未来速度。实际部署无额外修正头，各臂的推理结构均为 77,588 参数的原完整模型。每组训练 160 步、20,544 次样本级原生去噪，增强组另算 640 次样本级 Simple 修正，无额外主干调用。[训练与闭环反馈](contrast_history_training.py) · [预算](results/contrast_history_training_budget.csv)

当自身修正近乎恒定时，等能量对照用时间移位的差波形作为回退，避免将舍入误差放大为均值变化。修正回退后重新训练了自身波形控制，开发主指标绝对变化 2.86e-11，以重跑权重评分。 同一前窗的三种干预均通过原生去噪序列、均值、能量和后窗梯度核验。原序与反序的波形运算在回退修正前后相同，对应训练源码和初始检查点已在 `fc751a8` 留档。[两窗核验](results/contrast_history_training_42_audit.json) · [重跑核验](results/contrast_history_training_42_own_replay.json)

种子 42 的每臂自然滚动 400 帧。第 21–200 帧中，差波形训练相对匹配 Simple 降低 2.361% MSE，相对同预算普通续训降低 0.0224%，文件配对区间 [-0.0317%, +0.2101%]。相对同能量自身波形及反序训练的降幅分别为 0.0272% 和 0.0019%，配对区间均跨零。第 201–400 帧相对 Simple 降低 6.15%。[自主配对](results/contrast_history_training_paired.csv) · [时段和工况](results/contrast_history_training_summary.csv)

在 24 个开发起点的三个预设窗口，冻结相同到达历史并共享各个被扰动历史的下一窗主干场。先扣除各修正器对未扰动历史的 MSE 差，再比较时序扰动引起的下一窗额外误差。原序差波形训练相对普通续训、反序训练、等能量自身波形训练分别减小 0.01351、0.00226、0.00971 个参照 MSE 百分点，三个比较均改善全部 12 个开发文件。相对反序训练的配对区间为 [0.00098, 0.00539]。同一个原序差波形在下一窗造成的原生场变化中，差波形训练抵消 28.62% 的能量，普通续训抵消 27.72%。说明模型对所施加时序方向的响应有可测改变，幅度尚未转化为稳定的自然闭环主指标提升。[扰动的额外误差配对](results/contrast_history_training_probe_interaction.csv) · [原生与发布响应](results/contrast_history_training_probe_summary.csv)

单样本 A100 上，200 帧推理的中位耗时为差波形训练 82.80 ms、普通续训 83.50 ms，增量峰值显存均为 19.10 MiB。训练和推理预算分开记录。[计时与存储](results/contrast_history_training_42_runtime.csv)

从 `Corrector-no-gt` 运行下列命令。原序和反序已随 `fc751a8` 发布，复用时只调用 `train --arms own` 复现受回退修正的这一训练。

```bash
source env.sh
python -m error_transfer.contrast_history_training audit
python -m error_transfer.contrast_history_training train --arms own
python -m error_transfer.contrast_history_score score
python -m error_transfer.contrast_history_score summary
python -m error_transfer.contrast_history_score probe
python -m error_transfer.contrast_history_score runtime
```

## 自主训练历史中的时序扰动 · 2026-12-02

沿用完整残差Corrector。在源训练六窗展开中，每次选择一个有后继窗的发布，将自身修正去掉时间均值后乘固定符号和幅度，只加入反馈历史。原发布仍接受该窗真实速度监督，后窗根据实际到达历史重新采样，再用对应真实速度监督。顺序组保留扰动的物理帧序，反序组仅对这个波形倒序。两者的训练起点、扰动位置、符号及计算预算匹配。扰动本身不接受梯度，后窗梯度仍经实际发布场返回前窗。实际两窗核验得到非零梯度，等历史下两种扰动保持同一窗均值及能量。种子 42 训练各 160 次更新、20,544 次样本级调用。推理用原完整模型的常规单轨迹滚动。[训练代码](history_perturbation_training.py) · [两窗核验](results/history_perturbation_calibrated_42_audit.json) · [匹配预算](results/history_perturbation_calibrated_budget.csv)

低幅度系数 0.5 时，实际顺序扰动能量为训练父窗 MSE 的 0.074%。此前 46 个源文件的有效帧序干预为 0.477%。根据这两项源集能量选定一次 1.25 倍自身波形的校准实验，保持顺序与反序对照。校准后顺序组实际扰动能量为 0.467%。匹配依据是能量，扰动方向仍是当前完整模型自身的时间变化。[源集校准](results/history_perturbation_training_source_calibration.json) · [校准后训练曲线](results/history_perturbation_calibrated_42_ordered_curve.csv)

各模型自行闭环 400 帧。校准评估复用权重与批尺寸完全相同的普通续训、Simple 和起始模型轨迹。第 21–200 帧上，低幅度和校准幅度的顺序训练相对匹配 Simple 的 MSE 降幅为 2.340% 和 2.333%。相对同预算普通续训是 +0.0011% 和 -0.0055%，相对等能量反序是 +0.0092% 和 +0.0146%。校准版相对普通续训的文件配对区间为 [-0.0396%, +0.0292%]。其第 201–400 帧相对 Simple 的降幅为 6.01%。[低幅度配对](results/history_perturbation_training_paired.csv) · [校准幅度配对](results/history_perturbation_calibrated_paired.csv) · [分时段与工况](results/history_perturbation_calibrated_summary.csv)

在原完整模型实际到达的共同历史上，分别对上一窗加入顺序和反序扰动。所有学习器共享同一条对应的下一窗原生采样，使用相同实测标签评分。从有扰动与无扰动的 MSE 差中，比较顺序训练与普通续训。顺序扰动导致的额外误差减少量，低幅度和校准幅度分别为 +0.000081 和 +0.002753 个参照 MSE 百分点。该对照可区别基准预测差异和对扰动本身的反应。完整模型自身的时间波形与完整模型相对 Simple 的时间修正差，在相同历史上的方向余弦为源集 0.526、开发集 0.464。结束按完整模型自身波形进行的这组增强。[扰动方向](results/history_perturbation_calibrated_probe_geometry.csv) · [低幅度条件响应](results/history_perturbation_training_probe_interaction.csv) · [校准条件响应](results/history_perturbation_calibrated_probe_interaction.csv)

校准后的单样本 200 帧计时中，顺序训练 78.88 ms、普通续训 79.02 ms，均为 77,588 参数，增量峰值显存分别为 19.10 和 19.10 MiB。主干仍每窗运行 [99,66,33,0] 四次去噪。[计时与权重文件大小](results/history_perturbation_calibrated_42_runtime.csv)

低幅度实验的原脚本与完全匹配的权重存于提交 `6bdedeb`。从 `Corrector-no-gt` 复现校准实验。

```bash
source env.sh
python -m error_transfer.history_perturbation_training audit --source-calibrated
python -m error_transfer.history_perturbation_training train --source-calibrated
python -m error_transfer.history_perturbation_score score --source-calibrated
python -m error_transfer.history_perturbation_score summary --source-calibrated
python -m error_transfer.history_perturbation_score probe --source-calibrated
python -m error_transfer.history_perturbation_score runtime --source-calibrated
```

## 在发布残差上直接协调均值与帧间变化 · 2026-12-02

在同一个可共同训练的完整残差网络上，把原预测修正分成窗均值和逐帧变化。新增读出直接预测两分量的速度更新。均值读出接收标准化逐帧残差与实际拟发布速度四帧差的有符号乘积，波形读出用标准化修正均值调制同一速度差。对照删除跨分量乘积，或逆序重配其中的时间消息，保留直接的帧间变化输入。输出投影零初始化，全部新增分支均从逐元素相同的原发布值开始。实际两窗核验显示，后续损失达到前一窗的均值和波形读出。[模型与闭环训练](output_residual_coordination.py) · [实际梯度核验](results/output_residual_coordination_42_audit.json)

三个新增读出各 78,772 个参数，与原三层匹配 Simple 的 77,496 个参数接近。原结构正常续训和 Simple 续训使用相同的源起点、六窗反传、160 次更新及 20,544 次样本级训练去噪。新增读出使用 0.0016 学习率，原完整结构使用 0.0004，三个新增模型的学习率完全相同。各臂在相同四样本推理批量上独立滚动 400 帧，核验每窗原四次去噪。[续训预算](results/output_residual_coordination_budget.csv) · [种子 42 曲线](results/output_residual_coordination_42_coupled_curve.csv)

开发主指标中，直接耦合相对相同预算 Simple 的 MSE 降幅为 2.410%，相对等预算原结构正常续训为 +0.073%，95% 文件配对区间 [-0.030%, +0.133%]。等容量无交换对照的配对差为 -0.0153%，消息反序对照为 +0.0058%。相对原始完整结构差为 +0.144%，第 201–400 帧相对 Simple 改善为 +5.98%。[自主配对](results/output_residual_coordination_paired.csv) · [时段和工况](results/output_residual_coordination_summary.csv)

在同一个已训练模型的四个固定到达时刻，对新增场作干预。整个新增场的能量占当前整体剩余 MSE 的 0.00723%，直接删掉它使当窗 MSE 改变 +0.04581%。只取消交叉消息的扰动能量比例为 0.00096%，当窗 MSE 改变 -0.00848%。这次直接读出确实发布了可测的修正，等容量对照仍未支持交叉乘积有独立收益。暂停扩展这条读出。[同历史物理输出干预](results/output_residual_coordination_interventions.csv) · [时序残差误差](results/output_residual_coordination_changes.csv)

单样本 200 帧 A100 中位耗时为直接耦合 92.93 ms、原完整结构 84.24 ms、匹配 Simple 75.11 ms；增量峰值显存分别为 19.10、19.10、20.20 MiB。冻结主干的单轨迹预算相同。[计时与存储](results/output_residual_coordination_42_runtime.csv)

从 `Corrector-no-gt` 运行。匹配 Simple 和原结构续训检查点已随此前实验发布。

```bash
source env.sh
python -m error_transfer.output_residual_coordination audit
python -m error_transfer.output_residual_coordination train
python -m error_transfer.output_residual_score score
python -m error_transfer.output_residual_score summary
python -m error_transfer.output_residual_score runtime
```

## 窗均值与有符号帧间变化的可学习交换 · 2026-12-02

保持原完整残差主体和原生解码输入，用最后一个空间块后的小型读出预测两种潜在更新。均值通路接收帧间变化与当前逐帧偏差的有符号乘积，逐帧通路以当前窗均值调制四帧时差。两个输出投影零初始化，与同一原模型逐元素得到相同的初始发布。对照分别移除双向交换、只把进入交换的有符号消息逆序、用同容量逐帧读出代替时间模块。后两组保留正常直接残差通路。所有新结构各 78,868 参数，原三层匹配 Simple 为 77,496 参数。每组种子 42 从各自已匹配的历史检查点继续训练 240 步，使用相同源起点、六窗反传与 30,656 次样本级训练去噪调用。所有评价检查到每窗 [99,66,33,0] 四次原生调用。[实现](conditional_window_corrector.py) · [续训预算](results/conditional_window_corrector_budget.csv) · [实际后窗梯度](results/conditional_window_corrector_exchange_audit.json)

各自自主滚动 400 帧。在开发第 21–200 帧，加双向交换相对同预算 Simple 的 MSE 下降 2.160%，相对原完整残差模型下降 0.045%。相对等容量无交换，差值为 +0.00075%，95% 文件配对区间为 [-0.00011%, +0.00145%]；相对交换消息反序对照为 +0.00040%。各组在同一四样本推理批尺寸下评分，含原检查点重新运行。加交换组第 201–400 帧相对同预算 Simple 的降幅为 6.18%。[配对结果](results/conditional_window_corrector_paired.csv) · [分时段与工况](results/conditional_window_corrector_summary.csv)

在完整耦合模型已经到达的相同历史上，保持权重、输入和直接预报通路，取消潜在均值与时间变化的消息交换使当窗 MSE 变化 +0.000166%，交换消息反序时为 +0.000612%。取消消息的发布场扰动能量约为相同历史所剩 MSE 的 0.00000155%。实际梯度能到达第一窗的两个读出，训练最终只在这条额外路径上实现了很弱的发布变化。停止扩大这一潜在读出。原完整结构及其窗内干预证据保留。[同历史配对](results/conditional_window_corrector_exchange_summary.csv)

单样本 A100 上 200 帧的中位耗时，耦合版 81.07 ms，原完整结构 78.21 ms，匹配 Simple 69.98 ms，增量峰值显存依次为 19.10、19.10、20.20 MiB。各模型仍使用相同主干预算。[计时和权重文件大小](results/conditional_window_corrector_42_runtime.csv)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.conditional_window_corrector audit
python -m error_transfer.conditional_window_corrector train
python -m error_transfer.conditional_window_score score --fixed-and-intervene
python -m error_transfer.conditional_window_score summary
python -m error_transfer.conditional_window_score runtime
python -m error_transfer.conditional_window_exchange_audit
```

## 窗内修正顺序对自主反馈的作用 · 2026-12-02

两个已匹配的修正头读取同一初始观测、自主历史以及同一次冻结 DiPred 解码。将完整模型相对 Simple 的修正差拆成 20 帧均值和零均值时间变化，构造只使用均值差、只使用时间变化、使用完整差、反转时间变化帧序、反转其符号的干预。后两者保留均值与新增变化能量。逐窗干预从相同的 20 帧观测起步，每个对照独立滚动 400 帧。两组未干预端点重新复现了已保存的逐起点 MSE；混合推理用于诊断，两个头仍共享单次原生采样。[干预实现](matched_temporal_credit.py) · [自主逐轨迹结果](results/matched_temporal_credit_closed_files.csv.gz) · [采样预算](results/matched_temporal_credit_closed_budget.json)

按各自自主历史，在第 21–200 帧，完整模型相对 Simple 降低 2.37% MSE。只替换窗均值使 MSE 增加 0.38%，只替换时间变化使其降低 0.30%。二者联合超过各自降幅之和 2.46 个 Simple MSE 百分点，按文件分层的配对区间为 [1.55, 3.55]，12 个文件中有 11 个为正。相对只替换窗均值，完整版本降低 2.74% MSE。在保留新增时间变化能量的条件下，完整版本相对反序版本降低 4.91%。该干预测量已训练模型对于它所发布的时间顺序的依赖。[两因素配对](results/matched_temporal_credit_factorial.csv) · [自主分时段配对](results/matched_temporal_credit_closed_paired.csv)

再从同一条完整模型历史出发，在三个预设窗口分别只干预一次，后续四窗恢复原模型。保持相同发布均值、去掉该次的时间变化后，保留真实顺序的完整模型在被干预当窗及下一窗的 MSE 分别低 0.67%、1.29%；下一窗配对区间为 [0.88%, 1.80%]。同能量的反序对照在下一窗劣于实际顺序 1.53%，后续第 2–4 个窗口差距平均为 0.14%。同一窗口均值项与零均值项的即时 MSE 交互在数值容差内为零。将不改动的分支放进干预批次时，最大响应能量小于 1×10⁻¹⁴。逐窗全量差和单窗干预共同表明，准确的窗内时间排列能改善紧接着的下一窗，并与均值修正一起参与闭环收益。[单窗配对](results/matched_temporal_credit_pulse_paired.csv) · [批量数值对照](results/matched_temporal_credit_noop_audit.csv)

匹配训练保持发布值和逐窗监督完全相同，只通过零时间均值部分反传后续窗口梯度，比较真实时序与同范数反序。以普通全梯度续训与匹配 Simple 续训为对照。四组各消费同源六窗展开的 20,544 次样本级原生去噪调用，均在实际自主历史上训练。真实 DiPred 两窗核验显示，两个时间投影的梯度范数均为 0.0003357，前向发布完全一样。[训练](matched_temporal_gradient.py) · [两窗梯度核验](results/matched_temporal_gradient_42_audit.json) · [预算与选模](results/matched_temporal_gradient_budget.csv)

种子 42 在相同选模规则下，真实时序的续训相对普通全梯度使主指标 MSE 降低 0.003%，文件区间 [−0.181%, +0.605%]，第 201–400 帧 MSE 增加 0.102%。反序梯度两次续训评估均劣于起始权重，保留第 0 步。正确时间排列对已发布速度有直接作用；把后窗梯度限制到已有发布的零均值部分，未产生额外的自主改善。暂停扩大这一梯度变体。[梯度配对](results/matched_temporal_gradient_paired.csv)

从 `Corrector-no-gt` 复现干预。

```bash
source env.sh
python -m error_transfer.matched_temporal_credit closed
python -m error_transfer.matched_temporal_credit pulse
python -m error_transfer.matched_temporal_credit_analysis
```

匹配续训依赖已发布的全梯度与 Simple 对照检查点，复现命令为

```bash
python -m error_transfer.matched_temporal_gradient audit
python -m error_transfer.matched_temporal_gradient train
python -m error_transfer.matched_temporal_gradient score
python -m error_transfer.matched_temporal_gradient summary
```

## 按下一窗残差变化选择上一窗状态方向 · 2026-12-02

用源集实测的前窗晚段速度差误差，与下一窗去除窗均值的真实剩余残差，计算交叉协方差。选其六个左奇异方向，作为有符号状态的直接监督坐标。等秩实测对照按前窗自身的误差能量选方向。读出另有同一原生未来场、已应用修正和已发布历史。三组可用输入分别采用前后两窗的末步解码图、仅当前窗的解码图，或两窗最终速度构造的等宽输入。在各自固定的双种子完整模型历史上比较，全部读出训练 400 步并在末步评分。解码图来自原生标签 0 的最后输出层输入，重采集只使用每窗原四次调用，每种子源集、开发集分别 7,360、960 次样本级调用；归一化对照重用同一批图。实测坐标仅用于辅助监督或离线干预。[解码采集](parent_direction_features.py) · [配额](results/parent_direction_features_manifest.json) · [训练实现](parent_direction_readout.py)

在源集，实测交叉协方差方向相对能量方向提高全场收益 0.26、0.16 个百分点。开发集上，在相同到达历史上，实测交叉协方差方向相对能量方向改善为 −0.136 个参照 MSE 百分点，配对区间 [−0.163, −0.113]，12 个开发文件均下降。使用两窗解码图相对只用当前窗的主指标差为 +0.00027 个百分点，配对区间跨零。两种子开发状态方向余弦为 −0.060、−0.054，两个低 Re 工况为正，最高 Re 为负。将前窗图换成同文件同窗口的另一条自主轨迹，也未见稳定的影响。[绝对量纲配对](results/parent_direction_readout_paired.csv) · [分时段与工况](results/parent_direction_readout_summary.csv)

每个网格点减去初始观测在该点的时间均值，再用初始观测在整个网格上的均方根时间波动归一化。这一步只改变速度输入及监督坐标的量纲，评分还原到物理速度。两种子整体状态余弦为 −0.050、−0.011，最高 Re 仍为负；两窗解码相对只用当前窗的全场优势为 +0.00237 个百分点，区间同样跨零。即使读出实测的六个交叉协方差方向，主指标相对固定完整模型也只变化 −0.136%、+0.229%。这组归一化没有恢复帧间方向可预测性。暂停这一六维读出。所有数字来自相同历史上的机制诊断。[归一化配对](results/parent_direction_normalized_paired.csv) · [分时段和工况](results/parent_direction_normalized_summary.csv)

从 `Corrector-no-gt` 运行。第一步建共同的自主历史缓存，已有缓存时可复用。

```bash
source env.sh
python -m error_transfer.parent_innovation_denoising collect
python -m error_transfer.parent_direction_features
python -m error_transfer.parent_direction_readout
python -m error_transfer.parent_direction_score
python -m error_transfer.parent_direction_readout --normalized
python -m error_transfer.parent_direction_score --normalized
```

## 用带噪源样本恢复上一窗的有符号速度变化 · 2026-12-02

在两种子完整残差轨迹上，取已经发布的上一窗最后两组五帧速度的均值差。在 8×16 网格上恢复这个速度差的有符号误差，并让同容量的当前窗读出处于四种条件下预测剩余速度误差。去噪组在源实测速度差上加入按源实测误差均方根定标的正负高斯扰动，并学习恢复方向；另三组用实际误差标签、只用当前窗预测监督，或读入建模时实测的状态。实际评分时三个可用输入组都从已发布的速度估计状态；实测状态组只用于定位信息，禁止用于部署。当前窗读出另有同一原生场、已应用修正及历史均值。对上一窗晚段速度差做保持均值的干预时，该差值只能通过状态输入未来读出。每种子在源集采集 7,360 次样本级去噪、开发集 960 次。各臂共同训练 360 步并固定在末步评分。[采集与训练](parent_innovation_denoising.py) · [轨迹清单](results/parent_innovation_denoising_data.json) · [训练曲线](results/parent_innovation_denoising_curve.csv)

实测状态下，两种子在共同历史上使完整残差模型第 21–200 帧的剩余全场 MSE 下降 2.11%、2.35%，窗内波动 MSE 下降 1.27%、1.58%。将状态换成同一文件、同一窗口的不同起点后，其利用同轨迹状态的优势为 5.34 个参照 MSE 百分点，95% 文件配对区间为 [1.49, 7.15]。这项差值包含错配状态带来的误差；相对清零的差值为 2.06 个百分点，区间跨零。[等历史分时段结果](results/parent_innovation_denoising_summary.csv) · [状态干预](results/parent_innovation_denoising_paired.csv)

扰动恢复组在开发实际误差上的方向余弦为 0.031、0.047，状态误差相对零估计分别增加 0.43%、0.22%。用自己的状态相对同文件错起点状态的全场优势仅 0.00024 个参照 MSE 百分点，区间跨零；相对同结构纯预测监督的优势约 0.001 个百分点。源合成恢复损失明显减小，但真实状态的识别没有迁移。暂停该扰动学习支路。该组分数均来自固定自主到达历史，仅用于机制定位。[状态方向](results/parent_innovation_denoising_state.csv) · [配对实现](parent_innovation_denoising_score.py)

从 `Corrector-no-gt` 运行。

```bash
source env.sh
python -m error_transfer.parent_innovation_denoising collect
python -m error_transfer.parent_innovation_denoising fit
python -m error_transfer.parent_innovation_denoising_score
```

## 自主窗界的有符号残差监督 · 2026-12-02

用同一个完整残差检查点继续训练 160 步。每个臂共享源时间起点、六窗展开及 20,544 次样本级去噪调用。窗界监督使用前一窗最后五帧与当前窗最初五帧各自的发布误差。差值损失与端点损失相差发布误差的负平均乘积，因而这组对照隔离了有符号跨窗项。另设仅用全场损失的同结构对照和同预算的匹配 Simple。评分沿各模型自主历史展开 400 帧，检查每窗四次原生去噪调用。[训练实现](boundary_supervision.py) · [预算与选模](results/boundary_supervision_budget.json)

种子 42 上，有符号损失相对端点损失使第 21–200 帧 MSE 降低 0.020%，文件配对区间为 [−0.056%, +0.200%]；相对只用全场损失降低 0.018%。按五帧逐点定义的窗界残差变化误差相对端点组降低 0.0063%，下降幅度很小。相对匹配 Simple 的 2.36% 全场优势与原完整结构的 2.27% 接近。Simple 继续训练两次评估均劣于起始权重，由同一选模规则保留起始权重。仅这一损失没有提供单独的跨窗收益证据，暂停扩大权重扫描及种子数。[主指标配对](results/boundary_supervision_paired.csv) · [分时段窗界误差](results/boundary_supervision_changes.csv)

从 `Corrector-no-gt` 运行以下命令复现。

```bash
source env.sh
python -m error_transfer.boundary_supervision train
python -m error_transfer.boundary_supervision score
python -m error_transfer.boundary_supervision_score
```

## 完整残差模型的双种子复核与输出参数化 · 2026-12-02

在种子 7 上按种子 42 的公平比较复训，完整结构使用 77,588 个参数，同信息三层 Simple 使用 77,496 个参数。两种模型各自展开已发布历史，640 步中只消费匹配的源序列和单次 DiPred 采样。种子 42、7 各臂的样本级训练去噪调用分别为 65,900、65,820；额外标签调用数为零。每次评分在原物理采样间隔上滚动 400 帧。

去掉显式帧间交互的完整结构相对同容量、同信息 Simple，开发第 21–200 帧的两种子 MSE 降幅为 2.27%、2.47%，合并为 **2.37%**，12 个开发文件中 11 个改善，按 Re 分层的文件配对区间为 [1.46%, 4.27%]。首窗、第二窗、第 161–200 帧以及 201–400 帧的两种子降幅分别为 0.25%、1.17%、3.91%、1.55%、4.10%、2.72%、6.45%、3.96%。在三个开发 Re 上均有改善，幅度随工况不同。[两种子预算](results/matched_full_comparison_independent_replication_training_budget.json) · [主指标配对](results/matched_full_comparison_independent_replication_paired.csv) · [时段与工况](results/matched_full_comparison_independent_replication_summary.csv)

原生速度误差定义为当窗实测速度减去该模型实际读入历史后的原生输出。四帧残差变化的解释率在完整结构上为 0.721%、0.699%，Simple 为 0.333%、0.421%；跨窗边界五帧均值变化的解释率分别为 1.850%、1.356% 和 0.487%、0.163%。分母按各模型自身到达历史的实际变化计算。完整结构与 Simple 的差异包含编码和解码结构，不能据此单独归因到显式帧间传递。[残差变化](results/matched_full_comparison_independent_replication_changes.csv)

在同一个完整结构内，用初始速度均值作输出原点时，网络直接预测绝对未来速度。该控制仍拥有与残差读出相同的历史、当窗原生速度和解码特征，从相同源起点训练，参数数及生成预算相同。种子 42 的残差参数化相对直接未来预测使主指标降低 1.00%，描述性区间为 [-0.65%, 1.82%]。[直接预测实现](matched_absolute_control.py) · [闭环配对](results/matched_full_comparison_absolute_control_paired.csv)

种子 7 在单样本 A100 上交错重复 15 次，200 帧中位耗时为完整结构 84.38 ms、匹配 Simple 75.45 ms，增量峰值显存分别为 19.73、20.82 MiB。均通过两窗各四次原生调用与后窗损失对前窗发布场的梯度核验。以上仍是开发复核。[计算成本](results/matched_full_comparison_7_runtime.csv) · [去噪计数与梯度](results/matched_full_comparison_7_audit.json)

### 四帧物理增量的方向关系

在复核的完整残差模型上，取当前原生速度与四帧之前的可用速度之差。再结合已发布历史或当前原生窗内的四帧差，构造有符号点积、叉积及其乘在当前增量上的两个速度方向。各组共享三个基础输入，区别是两个关系方向使用有序历史、反转历史或只读原生窗。只在源文件拟合线性系数，分别最小化完整场误差及完整场加四帧变化误差；评分冻结到达历史。每种子记录 7,360 次训练样本级调用、960 次开发调用。[读出与独立对照](residual_transport_basis.py) · [逐工况及目标](results/residual_transport_basis_summary.csv)

联合损失下，开发四帧变化的降幅，有序历史为 +0.346%、+0.300%，只用原生窗为 +0.380%、+0.313%。在 4×4 小块上，允许以实测误差为每个窗口选择两方向的有界最佳系数，有序历史可拟合的四帧变化降幅为 4.474%、4.655%，反转历史为 7.422%、7.519%。局部表示能拟合一定残差变化，但当前源训练没有证据显示历史真实顺序带来额外的预测能力。限定在这一关系读出。[局部容量](residual_transport_local.py) · [逐时段](results/residual_transport_local_summary.csv)

从 `Corrector-no-gt` 运行，以下序列复用已发布的种子 42 配对。

```bash
source env.sh
python -m error_transfer.full_residual_train --architecture decoder --interaction independent --loss-units prefix --rate-mode timing --seed 7
python -m error_transfer.matched_simple_control --seed 7
python -m error_transfer.matched_full_score score --seeds 7 --arms independent matched_simple
python -m error_transfer.matched_full_score summary --seeds 42 7 --arms independent matched_simple
python -m error_transfer.matched_full_score runtime --seeds 7 --arms independent matched_simple
python -m error_transfer.matched_full_score audit --seeds 7 --arms independent matched_simple
python -m error_transfer.matched_absolute_control --seed 42
python -m error_transfer.matched_full_score score --seeds 42 --arms direct_future
python -m error_transfer.matched_full_score summary --seeds 42 --arms independent matched_simple direct_future
python -m error_transfer.residual_transport_basis
python -m error_transfer.residual_transport_local
```

## 同容量、同信息的完整残差复核 · 2026-12-02

此前达到较低开发误差的 32 通道解码特征网络，使用的是历史强修正器参照。这里重训以核对相对公平 Simple 的结构贡献。有序和独立两组均为 77,588 参数，均读入同一个初始观测、当前自主历史、已生成的当前原生场和同一次推理的最后解码特征。独立组移除两个时空块的显式邻帧特征读取，保留共同的历史编码和解码特征。新增同信息的 Simple 保留标准三层 3D 卷积，并扩宽到 77,496 参数。三组都在自身真实到达的历史上重新计算残差标签，训练种子为 42。历史有序权重的源代码指纹与当前版本不同，此表使用当前版本重跑的权重。[匹配 Simple 实现](matched_simple_control.py) · [分时段闭环](results/matched_full_comparison_summary.csv)

三组共享 640 次更新、源起点和窗口展开顺序，训练使用前缀速度波动归一化与相同的源时间重采样。每组调用 65,900 次训练样本级去噪，直接使用速度监督，各自反馈自身发布。只有初始 20 帧真实速度可输入主干。主指标以原始时间间隔的开发文件在第 21–200 帧的物理 MSE 计算。[预算核验](results/matched_full_comparison_training_budget.json) · [去噪序列和梯度](results/matched_full_comparison_42_audit.json)

| 结构 | 开发主指标 MSE | 相对同信息 Simple 的降幅 | 95% 文件配对区间 |
| --- | ---: | ---: | ---: |
| 匹配 Simple | 0.00031223 | 基准 | — |
| 完整结构，去掉显式帧间交互 | 0.00030515 | +2.27% | [+1.53%, +3.50%] |
| 完整结构，保留显式帧间交互 | 0.00030535 | +2.21% | [+0.85%, +3.96%] |

去掉显式帧间交互的版本在 12 个开发文件中改善 11 个，三个 Re 的降幅为 +11.42%, +0.94%, +1.48%。首窗、第二窗、第 161–200 帧、第 201–400 帧相对同信息 Simple 的改善为 +0.25%, +3.91%, +4.10%, +6.45%。相对参数更小的正式双均值，该版主指标低 6.42%，该数字同时包含架构与输入配置的差异。[文件配对](results/matched_full_comparison_paired.csv)

保留显式交互相对独立组的主指标变化为 -0.063%，区间 [-1.09%, +1.01%]。保留交互减少了窗内波动误差 0.214 个主指标百分点。在各自到达的原生历史上，四帧残差变化的解释率分别为 1.001% 和 0.721%，窗界前后五帧变化的解释率为 1.021% 和 1.850%。两个种类的变化分母由各自原生场实际生成的目标计算。现有证据支持完整结构的预测收益，显式帧间路径尚未额外改善主指标。[实际有符号变化](results/matched_full_comparison_changes.csv)

单样本 200 帧在一张 A100-SXM4-80GB 上交错运行 15 次。去掉交互与保留交互的中位延迟为 82.09、83.57 ms，匹配 Simple 为 73.42 ms。三个模型此时的增量峰值显存分别为 19.73、19.73、20.82 MiB。各候选检查点的字节数也保存在计时数据中。第二种子已按预定条件进入去掉显式交互的结构与匹配 Simple 的有限复核，暂保留既有正式发布权重。[计时与存储](results/matched_full_comparison_42_runtime.csv)

从 `Corrector-no-gt` 运行，复现种子 42 的训练和自主闭环比较。

```bash
source env.sh
python -m error_transfer.full_residual_train --architecture decoder --interaction independent --loss-units prefix --rate-mode timing --seed 42
python -m error_transfer.full_residual_train --architecture decoder --interaction temporal --loss-units prefix --rate-mode timing --seed 42 --variant decoderratetimingprefixmatched
python -m error_transfer.matched_simple_control --seed 42
python -m error_transfer.matched_full_score score
python -m error_transfer.matched_full_score summary
python -m error_transfer.matched_full_score runtime
python -m error_transfer.matched_full_score audit
```

## 单轨迹的四阶段响应与误差方向 · 2026-12-02

在正式双均值模型已经到达的自主轨迹上，记录每窗原生去噪器在标签 99、66、33、0 给出的干净场估计。最后一个记录场与实际原生输出逐元素一致。每种子在 46 个源文件及 12 个开发文件的同一批起点上缓存分别 7,360、960 次样本级去噪调用。缓存保留完整的 20 个物理帧，在空间用 4×4 平均。这里的四阶段来自同一条生成轨迹。[缓存生成](joint_stage_trajectory.py) · [开发清单](results/joint_stage_trajectory_42_dev_inputs.json)

三组读出共同读入前窗已发布速度、当前原生速度和已应用的双均值修正，并以真实剩余场及其四帧差分共同监督。阶段组另外读入三个相邻去噪阶段的有符号更新及其物理帧间点积、叉积。打乱组的三个更新保留原值和物理帧位置，每个轨迹窗口单独乱排阶段索引。终态组用最终速度内的三个物理时滞差分占用相同输入通道。宽度两档为 11,066 和 29,906 参数，两个种子各优化 320 步。输出覆盖全部 20 帧和 8×16 粗网格的两分量剩余误差，评价时把网格增量还原到原物理场，比较同历史 MSE。[读出和训练](joint_stage_readout.py) · [配对实现](joint_stage_score.py)

| 有序四阶段组的对照 | 11,066 参数，全场 MSE 降幅 | 29,906 参数，全场 MSE 降幅 | 29,906 参数，四帧误差变化 MSE 降幅 |
| --- | ---: | ---: | ---: |
| 只用终态速度 | +0.033% | +0.151% | −0.113% |
| 打乱去噪阶段顺序 | +0.008% | +0.143% | −0.039% |

较宽读出相对终态的全场收益区间为 [+0.059%, +0.429%]，12 个开发文件中 5 个改善。相同对照下，四帧变化的描述性文件配对区间为 [−0.161%, −0.053%]。粗空间投影保留了约 61.7% 的开发集四帧残差变化能量。干预核验表明，阶段输入到预测变化的梯度非零。当前读出的小幅全场收益没有转化为目标的有符号变化收益，结束这一粗网格阶段读出分支的扩展。所有结果属于共同历史，正式闭环仍使用双时间均值权重。[配对结果](results/joint_stage_readout_paired.csv) · [逐种子、工况、时段](results/joint_stage_readout_summary.csv) · [梯度和能量核验](results/joint_stage_readout_audit.json)

```bash
source env.sh
python -m error_transfer.joint_stage_trajectory
python -m error_transfer.joint_stage_readout train
python -m error_transfer.joint_stage_readout score
python -m error_transfer.joint_stage_score pair
python -m error_transfer.joint_stage_score audit
```

## 连续帧序与可学习邻域传递 · 2026-12-02

### 连续物理帧与反序对照

在相同的双均值自主历史上，测试完整残差网络。从前窗原生场、实际修正和当前原生场出发，主要版本沿时间轴保留 40 个连续物理帧，匹配对照仅反转前窗帧。另将前后窗的相同帧号沿通道拼接，用来比较两种组织方式。种子 42 使用相同的 320 步和源起点。时间轴版本的两档参数为 8,762、30,482，反序版在相应档使用相同参数数及输入场。整个筛选在已有的源和开发轨迹上进行。[训练入口](boundary_time_corrector.py) · [逐窗结果](results/boundary_time_corrector_summary.csv)

| 对照 | 8,762 参数，开发 21–200 帧降幅 | 30,482 参数 |
| --- | ---: | ---: |
| 反转前窗帧序 | +0.015% | +0.083% |
| 按两窗相同帧号拼接 | -1.038% | — |

反序对照的按文件配对区间分别为 [-0.010%, +0.038%] 和 [-0.017%, +0.306%]。主指标以双均值同历史速度场为参照时，按物理时间编码的宽模型误差仍高 1.814%。宽模型的跨窗五帧变化 MSE 相对反序高约 0.071%。这组结果支持停止该卷积形式的扩展。[配对区间](results/boundary_time_corrector_paired.csv) · [权重和预算核对](results/boundary_time_corrector_runs.csv)

### 四帧间隔上的可学习空间邻域

把前窗发布和当前 DiPred 速度按物理时间连接，在 4×4 池化后的空间网格上用当前帧的查询给前四帧的 3×3 邻域分配权重。局部分支和邻域消息一起输出完整速度修正。匹配对照在同一物理帧作邻域读出，两个版本都可从相同历史读取局部特征。不可用的边界邻格在归一化前被屏蔽。两个种子和两个机制均为 12,355 参数，320 次离线更新。[学习算子](neighbor_frame_corrector.py)

| 对照 | 前四帧邻域的开发 21–200 帧 MSE 降幅 |
| --- | ---: |
| 重训的同帧邻域 | +0.061% |
| 固定权重，只取邻域中心 | +0.124% |
| 固定权重，邻域方向沿流向反转 | -0.038% |
| 固定权重，均匀邻域权重 | -0.052% |

相对同帧邻域，两个种子的降幅分别为 +0.133%、−0.010%。采用原生部署接口核验连续两次发布，每窗的去噪时刻为 99、66、33、0；第二窗损失对第一窗发布场的梯度范数为 0.01554。上述配对保持相同的到达历史，闭环梯度核验单独运行。第 21–200 帧较小的差异与方向干预一起显示，当前学习的邻域选择对真实误差变化贡献有限。[文件配对](results/neighbor_frame_corrector_paired.csv) · [相同历史分段与逐 Re](results/neighbor_frame_corrector_summary.csv) · [主干调用和梯度核验](results/neighbor_frame_corrector_audit.json)

### 调整两分量速度修正的方向

在相同双均值历史上，给每个 4×4 区域、每五帧一个幅度系数和一个平面旋转角，用实测误差求受限最优值。幅值范围为 [0.5,1.5]，旋转范围为 [−90°,90°]。相对只调整幅值，在完整修正场上允许旋转多解释 3.584、3.595 个第 21–200 帧的全场基准 MSE 百分点，其中 1.664、1.533 个百分点来自窗内波动。只旋转双均值中带符号的对比项，幅值与方向联合相对只调幅值多解释 1.303、0.975 个百分点。种子顺序为 42、7。数据均来自训练和开发，实测误差在这里用于测量这类局部变换的可表达收益。闭环三组分别学习逐五帧旋转、同容量幅值或整窗共享角度。[受限求解](vector_contrast_probe.py) · [分区及分时段结果](results/vector_contrast_probe_summary.csv) · [闭环实现](vector_rotation_corrector.py)

旋转、调幅及整窗角度各从正式模型的权重出发，全部 3,042 个参数继续更新。训练沿自身到达历史展开六窗，160 次更新中的训练起点、开发检查次序及主干去噪样本预算，都与已续训的 Simple 完全匹配。两个种子的附加训练样本调用数为 20,544、20,768。每个发布窗均沿用一次零起始、99、66、33、0 去噪轨迹。

| 逐五帧旋转的对照 | 开发 21–200 帧 MSE 降幅 | 同文件的三个额外起点 |
| --- | ---: | ---: |
| 匹配六窗续训的 Simple | +10.113% | +11.979% |
| 匹配六窗续训的双均值 | -1.176% | -1.489% |
| 同容量、同预算的幅值 | -0.586% | -0.702% |
| 同容量、同预算的整窗角度 | -0.002% | -0.020% |
| 同权重清零角度 | +0.100% | — |
| 同权重整窗共享角度 | -0.009% | — |

在逐五帧版自身到达的历史上，固定相同幅值，加入所学角度使速度 MSE 变化为 +0.026%、+0.009%。对真实原生速度误差的窗界五帧变化，加入角度的 MSE 降幅为 −0.010%、+0.001%。在相同记录中，用实测误差确定角度的离线 MSE 降幅为 3.759%、5.535%，而按实测正交误差绝对值加权的角度符号正确率为 46.15%、49.63%。闭环 MSE 采用各自轨迹，角度的局部干预使用共同的当窗原生轨迹。[等预算闭环配对](results/vector_rotation_corrector_dev_paired.csv) · [额外开发起点](results/vector_rotation_corrector_extra_paired.csv) · [窗界及角度符号](results/vector_rotation_corrector_dev_changes_summary.csv)

另在双均值的共同历史上直接监督真实误差沿已发布修正方向和正交方向的投影。卷积只读取实际相邻窗的单次原生速度、发布修正和速度变化。学习后，保持估计幅值相同，开发集的旋转独立贡献为 −0.005%、−0.025%，加权符号正确率为 48.21%、54.39%。直接监督仍未使当前读出的方向改善开发 MSE，结束这类旋转分支的扩展。[真值投影学习](vector_direction_estimator.py) · [逐种子和逐 Re 结果](results/vector_direction_estimator_summary.csv)

A100-SXM4-80GB，批量 1，交错 15 次的 200 帧预测中位数为同预算 Simple 67.13 ms、双均值续训 70.10 ms、逐五帧旋转 77.36 ms；增量显存峰值分别为 7.34、7.57、7.88 MiB，三组均为 3,042 参数。保留已冻结的正式双均值权重，开发和历史复核相对同预算 Simple 分别改善 10.21%、15.78%。[时间、显存和权重字节](results/vector_rotation_corrector_runtime.csv)

从 `Corrector-no-gt` 运行。以下前两组训练依赖已由 `parent_error_trajectory` 生成的源与开发缓存。

```bash
source env.sh
python -m error_transfer.boundary_time_corrector train --seeds 42
python -m error_transfer.boundary_time_corrector score --seeds 42
python -m error_transfer.boundary_time_corrector train --widths 24 --seeds 42 --arms ordered reversed_parent
python -m error_transfer.boundary_time_corrector score --widths 24 --seeds 42 --arms ordered reversed_parent
python -m error_transfer.neighbor_frame_corrector train
python -m error_transfer.neighbor_frame_corrector score
python -m error_transfer.physical_frame_pair boundary
python -m error_transfer.physical_frame_pair neighbor
python -m error_transfer.physical_frame_pair neighbor_audit
python -m error_transfer.vector_contrast_probe
python -m error_transfer.vector_rotation_corrector train
python -m error_transfer.vector_rotation_corrector score
python -m error_transfer.vector_rotation_corrector score --extra
python -m error_transfer.vector_rotation_corrector score --arms ordered --actions no_angle reverse window_angle
python -m error_transfer.vector_rotation_score pair
python -m error_transfer.vector_rotation_score pair --extra
python -m error_transfer.vector_rotation_score changes
python -m error_transfer.vector_rotation_score runtime
python -m error_transfer.vector_direction_estimator
```

## 用当窗单轨迹反推前窗剩余误差 · 2026-12-02

把状态监督从空间相位系数扩大到完整两分量逐帧场。在已冻结双时间均值模型的自主历史上，储存前后两窗的原生速度、前窗发布修正和相应的实测误差。源集为 46 个文件、每种子 184 个起点，开发集为 12 个文件、每种子 24 个起点。在 200 帧窗口逐次核对 99、66、33、0 原生去噪时刻，两个种子各缓存 7,360 次源样本去噪与 960 次开发样本去噪。速度输入用半精度缓存，监督误差保留单精度；聚合至五帧后与原缓存的最大绝对差为 3.81×10⁻⁶，单位为训练缩放后的残差。以下数对依次为种子 42、7。[缓存生成与回放核对](parent_error_trajectory.py) · [源缓存清单](results/parent_error_trajectory_42_fit_inputs.json) · [开发缓存清单](results/parent_error_trajectory_42_dev_inputs.json)

### 当前原生速度能否帮助重建前窗误差

在相同自主历史上测试三组等容量 3D 卷积。共同输入含上一窗原生速度与其实际发布修正、当前原生速度、以及相对到达历史的速度变化。状态组额外监督上一窗发布场的有符号误差，直接组只监督当前原生预测的完整残差，两组的当前输出均为每格每帧完整加法修正。另一组也监督上一窗误差，但状态编码器只读上一窗，解码器仍读取完整当前信息。所有组都从同一随机初始化起，在同样的训练轨迹与抽样顺序上优化 320 步。宽度 12 和 24 的参数量分别为 24,076 和 63,700。真值只构造离线监督。三组诊断共用已到达的历史。[网络、损失和逐轨迹评分](parent_error_state.py)

| 条件状态组的对照 | 宽度 12 主指标降幅 | 宽度 24 主指标降幅 |
| --- | ---: | ---: |
| 同容量直接残差 | -0.053% [-0.143%, +0.058%] | -0.134% [-0.395%, -0.040%] |
| 状态只读前窗 | +0.006% [-0.020%, +0.015%] | +0.003% [-0.091%, +0.047%] |
| 同权重清零状态 | +0.039% [+0.009%, +0.070%] | +0.203% [+0.190%, +0.230%] |
| 同权重翻转状态 | +0.093% [+0.041%, +0.147%] | +0.544% [+0.458%, +0.653%] |

第 21–200 帧以每组当前场误差作文件配对，95% 描述性区间在各 Re 内分层重采样。宽度 24 条件状态组相对冻结双均值在同历史上的主指标改善为 +0.948%、+0.865%；相对仅用前窗信息的状态编码器，父窗误差 MSE 降幅为 -0.236%、+0.349%。条件状态组对前窗误差场相对零估计的 MSE 降幅为 +0.640%、+0.572%，仅考察窗内波动时为 +0.173%、-0.107%。相对原双均值修正，预测真实原生误差在窗交界前后五帧的变化，MSE 降幅为 -0.921%、-1.240%；以相同五帧段编号计算相邻窗变化为 -0.239%、-0.654%。自动微分检验显示，用当前速度的状态分支对本窗输入有非零梯度，只用父窗的编码器该梯度为零，各组的当前输出均对中间状态有非零梯度。[主指标配对](results/parent_error_state_paired.csv) · [训练集、开发集和分窗诊断](results/parent_error_state_summary.csv) · [容量与梯度核对](results/parent_error_state_audit.json)

### 父窗什么量含有可传信息

用仅依赖源文件的读出，固定共同当窗信息，以实测父窗误差作离线诊断。相比使用实际前窗发布修正的对照，额外给前窗实测误差的窗均值，能再解释 +7.71、+8.96 个全场基准 MSE 百分点，其中窗内波动为 -0.01、-0.01 个百分点。用实测的末五帧误差时，分别为 +6.57、+7.41 和 +0.57、+0.56；用末两个五帧段之间的实测误差变化时，分别为 +1.12、+1.13 和 +0.62、+0.64。这些比较保留实测父窗误差所能解释的部分，评分过程不改动到达历史。[局部与错起点对照](parent_error_state_signal.py) · [各分段结果](results/parent_error_state_signal_summary.csv)

### 固定门控下按预报帧选择历史片段

将正式模型的两个时间参照各分成四个连续五帧均值，用七种归一化权重从偏早连续变化到偏晚。原模型的直接修正及学习门控固定。对每个 4×4 格点区域和速度分量，用同期实测误差在完全相同的到达历史上分别为两个参照选择权重。在整窗共用权重时，按时间顺序的可拟合收益为 0.144、0.121 个全场 MSE 百分点；允许每个预报五帧段重选时为 0.207、0.173 个百分点，差额为 0.063、0.051 个百分点。保留相同四段值但按数值排序，对应可拟合收益为 0.289、0.244 个百分点。这个结果只覆盖固定门控与所给权重族。结束这一选择器的扩展。[片段权重与幅值顺序对照](adaptive_temporal_pool_probe.py) · [逐时段筛选](results/adaptive_temporal_pool_probe_summary.csv)

本次同历史筛选保留正式冻结双时间均值方案。完整的延迟反推状态未显示出转为自主性能的依据。固定同历史的读出结果用来判断机制，已发布方案对公平匹配 Simple 的开发和历史复核仍分别为 10.21% 和 15.78%。

```bash
source env.sh
python -m error_transfer.residual_change_data
python -m error_transfer.parent_error_trajectory --roles dev fit
python -m error_transfer.parent_error_state train
python -m error_transfer.parent_error_state score
python -m error_transfer.parent_error_state_score summary
python -m error_transfer.parent_error_state_score audit
python -m error_transfer.parent_error_state_signal
python -m error_transfer.adaptive_temporal_pool_probe
```

## 粗空间相位与跨窗残差状态 · 2026-12-02

尝试用本窗单次原生速度与上一窗发布速度之差，预测后窗有符号残差。把每窗分成四段五帧均值，空间上用 16×16 正弦加窗、步长 8 的局部傅里叶变换，检查大于 8 格、约 4–8 格和小于 4 格的波长。空间边界用对称反射填充，重叠相加恢复原格点。所有筛选仅使用 46 个训练文件和 12 个开发文件，每个种子 184 个训练起点和 24 个开发起点。以下数对依次为种子 42、7。[空间分解与源拟合](spatial_fourier_residual.py) · [逐波段比较](results/spatial_fourier_residual_probe_summary.csv)

### 时空表示、系数估计和前窗信息

源数据上拟合每个速度分量和波矢的共享复数响应。在相同的原双均值到达历史上，对于第 21–200 帧相邻窗口的剩余误差变化，最长波段的复数响应在开发集带来 +0.093、+0.021 个全场基准 MSE 百分点。保留响应的实部为 +0.002、−0.022，复共轭为 −0.119、−0.074，保留频谱幅值并替换成同文件另一起点的相位为 −0.042、−0.098。分母为原双均值发布的速度 MSE，分子为同历史上拟合误差变化的 MSE 改善。

对原生误差 `Y−P` 的相邻窗变化，用格点数 4×4 的局部块和幅度范围 [−1,1]，同时拟合同相及空间正交方向相对仅拟合同相多解释 +4.44、+4.12 个全场基准 MSE 百分点。独立使用当前窗前十帧的实际误差拟合系数，评估后十帧的原生误差变化，联合方向解释其能量的 2.85%、2.40%，同相为 1.19%、0.83%。两项系数实验都使用实测目标，仅用于判断方向族的表达能力及时间迁移性。[局部拟合](spatial_fourier_capacity.py) · [同期及前后段结果](results/spatial_fourier_capacity_summary.csv)

另用上一窗的原生误差估计局部空间相位系数，在本窗的粗波段载体上解码。与保留同相状态的匹配读出相比，若前窗系数由实测误差计算，开发集本窗剩余误差的额外改善为 +0.73、+0.78 个全场基准 MSE 百分点，原生窗间误差变化为 +0.85、+0.87 个百分点。将状态输入换为实际发布修正，剩余误差为 −0.005、+0.001 个百分点，原生变化为 −0.005、−0.045 个百分点。用前窗实测误差的控制只在离线评估中运行。[上一窗状态实验](spatial_fourier_state.py) · [配对结果](results/spatial_fourier_state_summary.csv)

### 等 Simple 容量的闭环训练

直接残差头输出完整修正。首窗使用该头的直接估计，后窗预测传播修正＝上一窗估计的完整修正＋当前粗波段的同相和空间正交增量，再用范围为 [−0.25,0.25] 的学习门控，将传播与直接估计之差加回直接估计。相位版、仅调幅值、逐窗重新估计均为 3,042 个参数，各按与原始 Simple 一致的训练起点和展开顺序训练 960 次，分别调用 84,384、84,944 个训练样本去噪步。仅调幅值继续训练两个系数，将它们合成同一个方向，保留系数的范数约束。第三组也保留空间相位输入，每窗使用直接估计代替前窗状态。三个模型均反馈自己的完整场。部署评估仅初始化提供 20 帧实测速度，随后每 20 帧仅执行一次 99、66、33、0 的原生去噪序列。[闭环训练和推理](spatial_fourier_feedback.py) · [分时段、工况、变化误差与梯度核验](spatial_fourier_feedback_score.py)

| 相位组的对照 | 开发主指标降幅 | 按文件配对 95% 区间 | 三个额外起点 |
| --- | ---: | ---: | ---: |
| 等容量、等预算 Simple | +10.16% | [+6.80%, +19.63%] | +12.08% |
| 正式双时间均值 | -0.05% | [-0.18%, +0.07%] | -0.08% |
| No Corrector | +12.45% | [+9.05%, +22.12%] | +14.59% |
| 同容量重训，仅调幅值 | -0.31% | [-1.13%, -0.04%] | -0.38% |
| 同容量重训，逐窗重新估计 | -0.01% | [-0.08%, +0.09%] | -0.04% |
| 固定权重，逐窗重新估计 | +0.04% | [-0.05%, +0.15%] | — |
| 固定权重，翻转相位增量 | -0.05% | [-0.16%, -0.01%] | — |
| 固定权重，去掉相位增量 | -0.04% | [-0.11%, -0.01%] | — |

与同容量幅值组比较，首窗为 -0.24%、-0.08%，第二窗为 -0.09%、-0.02%，第 161–200 帧为 -0.84%、-0.18%，第 201–400 帧为 -1.80%、-0.40%。用每个模型实际到达的原生场定义真实误差 `Y−P`。该误差的相邻窗口均值变化，其预测 MSE 相对幅值组的降幅为 +0.01%、+0.01%。在前窗最后五帧与本窗最初五帧的边界，变化 MSE 降幅为 -0.05%、-0.01%，在相同五帧段编号的相邻窗间为 -0.02%、-0.01%，窗内相邻五帧为 -0.04%、-0.02%。三组使用各自的历史，所见原生误差也随闭环变化。在相位组自身到达的同一历史上，使用传播混合相对直接估计的速度 MSE 降幅为 +0.04%、+0.02%。[开发配对](results/spatial_fourier_feedback_dev_paired.csv) · [逐时段和逐工况](results/spatial_fourier_feedback_dev_summary.csv) · [额外起点配对](results/spatial_fourier_feedback_extra_paired.csv) · [四个五帧段的实际变化](results/spatial_fourier_feedback_segment_changes_summary.csv)

将前窗发布速度与状态视为独立输入，第二窗损失对两者均有非零偏导，状态梯度范数为 1.12e-05、3.96e-06。批量 1，A100-SXM4-80GB 单卡交错计时 15 次。以下为 200 帧中位数，参数均为 3,042。相位状态保存一个完整两分量修正窗口，共 327,680 字节。[采样和训练核验](results/spatial_fourier_feedback_audit.json) · [逐次测量](results/spatial_fourier_feedback_runtime.csv)

| 模型 | 耗时 ms | 增量显存 MiB |
| --- | ---: | ---: |
| Simple | 65.50 | 7.34 |
| 双时间均值 | 68.38 | 7.57 |
| 相位 | 77.73 | 8.50 |
| 幅值 | 81.78 | 8.50 |
| 逐窗重新估计 | 79.60 | 8.50 |

保留正式双时间均值模型。现有的粗空间相位状态在实测误差下能够预测一部分后窗变化，当前单轨迹读出尚未恢复这部分信号。停止扩大这一频带和同格门控的训练网格。

从 `Corrector-no-gt` 目录运行，空间筛选复用已有的自主残差缓存。

```bash
source env.sh
python -m error_transfer.residual_change_data
python -m error_transfer.spatial_fourier_residual probe
python -m error_transfer.spatial_fourier_residual summary
python -m error_transfer.spatial_fourier_capacity
python -m error_transfer.spatial_fourier_state
python -m error_transfer.spatial_fourier_feedback train
python -m error_transfer.spatial_fourier_feedback score
python -m error_transfer.spatial_fourier_feedback score --extra
python -m error_transfer.spatial_fourier_feedback score --arms phase --actions reset reverse no_phase
python -m error_transfer.spatial_fourier_feedback_score pair
python -m error_transfer.spatial_fourier_feedback_score pair --extra
python -m error_transfer.spatial_fourier_feedback_score segments
python -m error_transfer.spatial_fourier_feedback_score audit
python -m error_transfer.spatial_fourier_feedback_score cost
```

## 单轨迹残差的相位与幅值 · 2026-12-02

上一轮一次符号干预留下的远期扰动约 99.4% 落在窗均值。本轮检查有无另一条可预测的帧内相位误差。每个窗口以双时间均值已发布速度的窗内波动为载体，沿 20 个物理帧作离散希尔伯特变换，得到与原波形正交的方向。变换的周期延拓仅用于表示当窗波形。另用原生速度与当前已发布历史在相同帧号上的差值作为载体对照。整个实验只用 46 个源文件和 12 个开发文件。每种子使用 92 个源起点和 24 个原开发起点。以下数对依次为种子 42、7。[特征、分割与真值拟合](residual_quadrature_data.py)

### 同历史上可拟合的相位以及时间迁移

在每个速度分量的 4×4 区域，共用两个幅度限制为 [−1,1] 的有符号系数。只调幅值的对照使用载体本身，另一组同时投影到载体及其正交分量。在同历史的第 21–200 帧，真实误差求得的相位分量相对只调幅值能再降低 +4.718 / +4.706 个全场 MSE 百分点。以原生速度相对历史的差作载体时为 +5.044 / +4.913 个百分点。允许同期真值选择系数，足以衡量相位表示所能解释的部分。

只用前十帧真值拟合，用后十帧评价，已发布波形的只调幅值收益为 -0.747% / -0.811%，同时拟合相位为 -1.324% / -1.190%。训练只用源文件拟合一个二维跨窗桥接，将前一窗**真实误差**的系数送到下一窗相同位置，开发 MSE 变化为 -0.130% / -0.201%。用两个窗口的单轨迹速度解析波形先对齐相位，再使用匹配训练的桥接，结果为 -0.113% / -0.142%。其它起点、相反旋转以及 40、60 帧的干预也有记录。这里使用真实残差的两项实验都在同历史离线运行。[同期与前后半窗](results/residual_quadrature_oracle_summary.csv) · [跨窗相对相位对齐](residual_quadrature_memory.py) · [跨窗实测结果](results/residual_quadrature_memory_summary.csv)

### 学习读出及闭环因果对照

相位与幅值两臂都接收相同的原生单轨迹、实际历史、已经发布的速度、载体及其正交分量。各臂用相同卷积控制可学习的四通道局部状态，同时输出五帧分段水平与有符号波动。两臂增加量的最大系数范数一致，幅值臂将两个输出系数折回同一方向。对照重训时可以逐窗清空状态。宽度 12、24 各做 480 步共同历史训练。在较宽组，相位相对幅值的同历史全场收益差为 -0.076, +0.069 个百分点。在宽度 12 的相位模型内部直接关闭相位项，同历史的实际独立收益为 -0.006% / +0.026%。

随后用同一结构做 320 步辅助监督对比，两臂显式惩罚真值速度残差投影在正交方向或同相方向的误差。直接监督正交方向后，关闭该项所对应的全场收益为 +0.014 / +0.007 个百分点，对照为 +0.010 / +0.017。模型选择规则、计算量与数据匹配，真值只用于损失。[相位与幅值架构](residual_quadrature.py) · [辅助投影损失](residual_quadrature_supervision.py)

宽度 12 的三臂还接受 240 步自主三窗训练，训练标签由各自实际到达的预测重新生成。新增源去噪样本调用为 18,672 / 18,648。每个臂随后各自滚动 400 帧，再复测相同开发文件的三个其它起点。指标为第 21–200 帧物理 MSE。原始 Simple 与正式双均值参数及训练预算较小，它们只在本表中提供整体差异，独立机制以内部预算匹配对照为依据。[闭环训练](residual_quadrature_closed.py)

| 相位版的对照 | 开发降幅 | 95% 文件配对区间 | 额外起点降幅 |
| --- | ---: | ---: | ---: |
| 原始 Simple | +13.00% | [+7.99%, +26.20%] | +15.79% |
| 冻结的 3,042 参数双均值 | +3.11% | [+1.19%, +7.95%] | +4.14% |
| 同容量，仅调幅值 | +0.44% | [+0.20%, +0.98%] | +0.47% |
| 同容量，重训时清空状态 | +0.30% | [+0.18%, +0.45%] | +0.27% |
| 固定权重，去掉相位增量 | +0.10% | [-0.05%, +0.22%] | — |
| 固定权重，翻转相位增量 | +0.27% | [-0.01%, +0.54%] | — |
| 固定权重，逐窗清空状态 | +0.22% | [+0.01%, +0.55%] | — |

相对同容量幅值对照，首窗为 -0.338% / -0.339%，第二窗为 -0.094% / -0.295%，第 161–200 帧为 +0.610% / +1.380%，第 201–400 帧为 +1.507% / +2.112%。主指标中窗内波动的贡献为 +0.031 / -0.024 个百分点。后窗损失对上一窗的速度与状态均有非零梯度，状态梯度范数为 2.71e-07 / 2.74e-07。推理核对四次原生去噪调用的标签 99、66、33、0。单 GPU 批量 1，交错运行 15 次，计时为 200 帧，中位结果如下。[开发完整配对](results/residual_quadrature_closed_dev_paired.csv) · [额外起点配对](results/residual_quadrature_closed_extra_paired.csv) · [梯度和采样核验](results/residual_quadrature_audit.json)

| 模型 | 参数 | 权重字节 | 中位耗时 ms | 增量显存 MiB |
| --- | ---: | ---: | ---: | ---: |
| 原始 Simple | 3,042 | 12,168 | 65.46 | 7.30 |
| 双时间均值 | 3,042 | 12,168 | 68.50 | 7.53 |
| 相位读出 | 10,734 | 42,936 | 78.33 | 7.56 |
| 幅值读出 | 10,734 | 42,936 | 78.35 | 7.56 |
| 清空状态 | 10,734 | 42,936 | 78.61 | 7.56 |

从 `Corrector-no-gt` 目录复现。共同历史诊断和实际闭环成绩分别保存。

```bash
source env.sh
for task in collect oracle summary; do
    python -m error_transfer.residual_quadrature_data "$task"
done
python -m error_transfer.residual_quadrature_memory
python -m error_transfer.residual_quadrature
python -m error_transfer.residual_quadrature --width 24 --arms phase amplitude
python -m error_transfer.residual_quadrature_supervision
python -m error_transfer.residual_quadrature_closed train
python -m error_transfer.residual_quadrature_closed score --stage common
python -m error_transfer.residual_quadrature_closed score
python -m error_transfer.residual_quadrature_closed score --extra
python -m error_transfer.residual_quadrature_closed score --arms phase --actions reset reverse no_phase
python -m error_transfer.residual_quadrature_score summary --stage common
python -m error_transfer.residual_quadrature_score summary
python -m error_transfer.residual_quadrature_score summary --extra
python -m error_transfer.residual_quadrature_score audit
python -m error_transfer.residual_quadrature_score cost
```

## 逐窗符号更新的空间范围与反馈时距 · 2026-12-02

使用冻结的 3,042 参数双时间均值 Corrector，保持当前两个均值差的绝对值、门控以及完整直接残差。将其符号固定为首窗，只在预先划分的一个区域执行。三段按流向覆盖 0–20、21–42、43–63 列。两个种子分别在 46 个源文件及 12 个开发文件上做同历史诊断，每个开发文件用两个起点，并在开发集将各干预独立滚动 400 帧。以下数对依次为种子 42、7。所有新筛选使用源和开发文件。[地区干预和同历史精确分解](spatial_contrast_probe.py)

| 固定首窗符号的范围 | 动态更新相对该干预的全场 21–200 帧 MSE 降幅 | 相邻窗平均误差场变化的全场 MSE 降幅 |
| --- | ---: | ---: |
| 全场 | 3.00%、2.28% | 0.92%、0.81% |
| 上游 | 0.40%、0.37% | 0.01%、0.01% |
| 中段 | 0.81%、0.61% | 0.47%、0.62% |
| 下游 | 1.78%、1.30% | 0.26%、0.08% |

在完全相同的到达历史上，动态更新全场的单步 MSE 降幅为 0.52%、0.36%。全场收益中，符号不同且时间均值差自上个窗口的变动量高于当例中位数的格点贡献 0.48、0.32 个百分点。下游局部收益为 0.97%、0.68%，中段为 −0.02%、−0.07%。各区域干预都改变后续输入，独立滚动的区域收益允许交互。[逐阶段闭环](results/spatial_contrast_probe_closed_summary.csv) · [相同历史与变化量](results/spatial_contrast_probe_local_summary.csv)

在第二窗只固定一次下游符号，随后恢复正常更新。这样造成的下游速度差 RMS 在两个种子初始为 0.001780、0.001271，六窗后仍有 0.000572、0.000465。六窗后中段和上游响应都小于 0.00006。全场扰动能量在六窗后有 99.39%、99.35% 属于窗口均值。全场在该窗的 MSE 增量仍为 0.33%、0.14%。此次脉冲干预表明，改变下游符号会在持续反馈中主要留下区域内的慢变化，并可波及六窗以外。[只改一窗的空间与时间响应](results/spatial_contrast_pulse_summary.csv)

再问是否有额外的可学习邻域方向。在同一个冻结模型到达历史上，用本格的跨窗差与邻域平均跨窗差构造两个修正方向，每个分量、每 4×4 格点共享两个幅度，幅度范围均为 [−1,1]。真值优化严格比较在二维约束矩形内部及四条边的最大改善。加入有符号邻域信号，相对只用本格的最优幅值，额外可表达全场收益为 1.08、0.77 个百分点。用相同邻域幅度、令方向继承本格符号，则分别为 1.07、0.76 个百分点。下游后 16 列上，两类方案的额外可表达收益差均低于 0.01 个百分点。该测量只覆盖这个局部方向族与固定到达历史，真实误差仅用于求解幅值。[受限方向求解](spatial_contrast_projection.py) · [源与开发结果](results/spatial_contrast_projection_summary.csv)

### 同 Simple 容量学习有符号空间更新

令 d 是正式模型两段速度均值差的一半。计算当前 d 相对上一窗 d 的变化，在原模型发布的完整速度上加入一个学习门控后的增量。门控由原网络现有输出联合生成。空间方向使用一个深度可分离的 3×3 卷积，其归一化权重由原输出卷积同一组参数学习，边界取最近格点。两个匹配对照分别使用相同邻域更新的绝对值并从本格恢复符号，或只读取本格变化。每个模型都用原始 3,042 个参数、同一序列和 960 个训练更新独立训练，主干每窗调用四次，之后沿自己的发布滚动 400 帧。首窗的额外记忆为零。[训练与推理](spatial_contrast.py)

| 有符号空间更新相对的对照 | 开发主指标降幅 | 三个额外起点降幅 |
| --- | ---: | ---: |
| 等容量、等预算 Simple | +9.91% | +11.80% |
| 现有双时间均值 | -0.33% | -0.40% |
| 邻域只取幅值 | +0.03% | +0.02% |
| 本格更新 | +0.10% | +0.10% |
| 固定权重、用本格替换邻域 | +0.02% | — |
| 固定权重、逐窗清空对比状态 | -0.18% | — |

邻域符号对照的按文件配对区间为 [+0.02%, +0.04%]。以每个模型实际生成的原生场为基准，先求实测残差和估计残差的窗均值，再比较连续窗的真实变化与预测变化。有符号邻域相对只取幅值的误差降幅为 +0.01% / -0.00%，相对本格为 +0.04% / -0.00%。优化日志保存选定权重、源轨迹调用数与训练有效性。读出核对了 3×3 全部九格向当前点传回的梯度，以及后窗损失对前窗发布与对比状态的非零梯度。[原起点配对](results/spatial_contrast_dev_paired.csv) · [额外起点](results/spatial_contrast_extra_paired.csv) · [实际窗间误差](results/spatial_contrast_paired_changes.csv) · [预算与梯度](results/spatial_contrast_audit.json)

| 模型 | 参数 | 200 帧中位延迟 ms | 增量显存峰值 MiB |
| --- | ---: | ---: | ---: |
| Simple | 3,042 | 67.01 | 7.34 |
| 双时间均值 | 3,042 | 70.21 | 7.57 |
| 有符号空间更新 | 3,042 | 71.81 | 8.21 |
| 邻域仅取幅值 | 3,042 | 72.16 | 8.21 |
| 本格更新 | 3,042 | 70.96 | 8.21 |

A100-SXM4-80GB，批量 1，15 次交错计时。每个模型的浮点参数占 12,168 字节，序列化检查点的不同大小记录在核验文件。[逐次计时](results/spatial_contrast_runtime.csv)

### 相同的六窗前向路径下保留更长梯度

单窗干预后，预测偏移能延续六窗，旧训练主要展开两至三窗。因此从已冻结的原始 Simple 和双时间均值权重出发，各用同一次抽样的连续六窗和 160 次追加更新。在双均值内对比完整反传与第三窗后截断。两者都监督六窗速度、使用同一个优化器和选模规则。Simple 也接受同预算的六窗完整反传。不同模型依据各自闭环历史取得标签。两种子的新增源样本去噪调用均匹配为 20,544 / 20,768。在完全相同的权重与初始历史下，两个双均值训练臂的六窗前向速度逐元素一致。第六窗损失对首窗发布的梯度范数为 9.33e-04 / 9.19e-04，有截断时均为零。[训练和实际推理入口](six_window_feedback.py) · [反传核验](results/six_window_feedback_audit.json)

| 六窗完整梯度相对的对照 | 开发 21–200 帧降幅 | 额外起点 |
| --- | ---: | ---: |
| 六窗训练后的原始 Simple | +11.16% | +13.27% |
| 六窗前向，第三窗后截断 | +0.44% | +0.70% |
| 初始双时间均值冻结权重 | +1.67% | +2.03% |

相对第三窗截断的配对区间为 [+0.08%, +1.45%]。相对截断版，完整梯度的首窗 MSE 增加 1.50%、1.28%，第 161–200 帧降低 0.79%、1.22%，第 201–400 帧降低 1.98%、2.80%。主指标中窗内波动的贡献为 +0.012、−0.017 个百分点。六窗与截断只改训练图，部署推理运行同一个 3,042 参数双时间均值运算。已复核的正式冻结权重仍用于之前公布的历史和外部成绩。[原起点配对](results/six_window_feedback_dev_paired.csv) · [完整分时段/工况](results/six_window_feedback_dev_summary.csv) · [额外起点](results/six_window_feedback_extra_paired.csv)

复现从 `Corrector-no-gt` 目录运行。区域探针每臂只发布自身轨迹，真值形状诊断独立评分。

```bash
source env.sh
for study in spatial_contrast_probe spatial_contrast_projection spatial_contrast_pulse; do
    python -m error_transfer.$study score
    python -m error_transfer.$study summary
done
python -m error_transfer.spatial_contrast fit
python -m error_transfer.spatial_contrast score
python -m error_transfer.spatial_contrast score --extra
python -m error_transfer.spatial_contrast score --arms signed --actions reset identity
python -m error_transfer.spatial_contrast_score pair
python -m error_transfer.spatial_contrast_score pair --extra
python -m error_transfer.spatial_contrast_changes
python -m error_transfer.spatial_contrast_score audit
python -m error_transfer.spatial_contrast_score cost
python -m error_transfer.six_window_feedback train
python -m error_transfer.six_window_feedback score
python -m error_transfer.six_window_feedback score --extra
python -m error_transfer.six_window_score summary
python -m error_transfer.six_window_score summary --extra
python -m error_transfer.six_window_score audit
```

## 相邻帧的形变可迁移性与外部翼型复核 · 2026-12-02

### 依据已结束的片段外推形变

从正式双时间均值模型的实际历史读取当窗完整发布，在物理提前量 21、61、101、161 帧开始的四个 20 帧窗内做同轨迹诊断。每个种子包含 46 个源文件或 12 个开发文件。预测的二维位移由双速度分量共享，在 4×8 格点上拟合，逐方向限制为 1.5 个格点。两种时间自由度的位移分别与同自由度的加法场比较。所用的像素双线性算子在边界复制最近值。每种知道真值的拟合都只使用一半棋盘格空间位置，在另一半评测。两种训练种子的源起点和棋盘格奇偶互换。[固定帧间提前量的测量](deformation_continuity.py) · [逐工况结果](results/deformation_continuity_summary.csv)

若允许在后半窗的交错帧测量，开发留出帧的位移方案可降低 32.62%、32.71% 的 MSE，等参数加法为 31.40%、31.39%。相同位移的正反对称采样作为平滑对照，保留正确方向分别贡献 31.47、31.36 个百分点。若只拟合前十帧，位移趋势在拟合帧改善 32.26%、32.25%，在后半窗留出帧反而使 MSE 增加 4.82%、4.06%。恒定位移在后半窗为 −1.52%、−0.04%，正确方向也未胜过对称采样。用未参与拟合的两个奇数帧作速度差时，前十帧位移趋势使误差增加 0.61%、0.57%。在按同一时距生成的已知位移试例中，同一优化与留出掩码回收了 99.97% 的误差改善。真实流场的差异表明当前位移时间模型未能稳定外推，结束该分支的部署筛选。[已知运动的核对](results/deformation_continuity_known_motion.json)

另做跨窗边界试验。上一窗最后五帧的真实误差用于离线拟合父窗位移，仅用当窗和父窗各自发布的速度场确定网格对应。将父位移通过对应关系移到下一窗，留出的下一窗前五帧 MSE 改善 7.21%、7.97%。原地使用父位移为 6.47%、6.98%，传递同自由度的父窗加法场为 9.58%、10.33%。传递位移对下一窗相邻帧速度差的误差改善为 0.69%、0.58%，原地父位移为 0.69%、0.58%。同样约束下若为当前窗现场拟合位移，留出格点 MSE 可改善 30.96%、30.76%。跨窗传递的收益仍主要来自速度水平，已测得的父误差也未使形变传播优于匹配加法。[跨窗空间对齐](deformation_boundary.py) · [速度误差和变化误差](results/deformation_boundary_summary.csv)

### 外部翼型自身滚动 400 和 960 帧

复核已冻结的正式三组，并加入同容量重训的首窗固定符号与差值绝对值对照。采用已有档案登记的 16 个翼型文件，每个名义 Re 一个。所有文件与本方案的源训练、开发及历史测试文件名分离，来历和采样间隔沿用原档案。空间区域平均至 32×64，时间对齐到 0.02 秒，每个文件从起点提供一次 20 帧真实前缀。档案曾用于旧方法研究，当前 Simple 和 Proposed 的训练与选择权重在此轮评分前已冻结。先运行 H400。看到 H400 的正式对照收益后，将 H960 的推理及统计规则另行冻结并扩展到同一档案。H960 重放与旧档案已存的前缀、实测未来 960 帧哈希完全一致，裸 DiPred 的 768 个逐窗 MSE 完全一致。对两种种子的每个文件，正式发布入口生成的 960 帧与研究评分的速度逐元素相同。[400 帧冻结清单](results/simple_res_external_freeze.json) · [960 帧冻结清单](results/simple_res_external_long_freeze.json) · [输入哈希](results/simple_res_external_long_inputs.csv)

| 第 21–200 帧，原物理 MSE | No Corrector | Simple | Proposed |
| --- | ---: | ---: | ---: |
| 16 个外部翼型文件 | 0.00494661 | 0.00495162 | 0.00142461 |

相对 Simple 的主指标为 **71.23%**，两个模型各有 3,042 参数并使用匹配的 960 次训练更新。以 16 个 Re、文件和两种子成对重采样，降幅为 +71.23% [+69.79%, +72.67%]，两个种子均改善 16/16 个文件。重训对照的主指标中，逐窗更新符号相对固定首窗符号为 +9.35% [+7.61%, +11.43%]，保留符号相对绝对差值为 +45.25% [+43.18%, +47.36%]。逐窗更新相对固定首窗符号，相邻窗平均误差场的变化 MSE 降低 14.47%。总降幅包括全段平均场 +7.79、各窗均值演化 +3.74 及窗内波动 -2.17 个百分点评分项。正式对照的完整 MSE 由各自轨迹产生。[主指标配对](results/simple_res_external_paired.csv) · [逐时段、逐工况与误差分解](results/simple_res_external_summary.csv)

| 时段 | 相对 Simple | 相对固定首窗符号重训 | 相同权重固定首窗符号 | 相对历史校准方法 |
| --- | ---: | ---: | ---: | ---: |
| 1–20 | +71.84% | -1.92% | +0.00% | +71.99% |
| 21–40 | +73.11% | +0.96% | +0.98% | +53.47% |
| 21–200 | +71.23% | +9.35% | +10.28% | -20.43% |
| 161–200 | +71.37% | +15.38% | +17.32% | -81.91% |
| 201–400 | +63.13% | +19.52% | +25.74% | -236.71% |
| 401–600 | +51.82% | +20.36% | +24.20% | -443.52% |
| 601–960 | +40.40% | +16.42% | +16.34% | -639.67% |
| 1–960 | +50.29% | +17.50% | +19.48% | -382.33% |

历史校准方法只作额外竞争比较。其主指标为 0.00118291，Proposed 对该值为 -20.43%。将初始符号在正式模型已经到达的同一历史上做局部替换，第 21–200 帧当窗 MSE 改善 +1.65%，窗内相邻速度差的 MSE 改善 -1.96%。同历史 1–960 帧为 +1.61% 和 -1.79%。同权重独立滚动的差异和这项单步差异共同量化了方向更新与连续反馈的作用。[长时配对](results/simple_res_external_long_paired.csv) · [固定历史的精确干预](results/simple_res_external_long_same_history_summary.csv)

两种种子先前在开发集和原历史测试的正式 MSE 降幅为 10.21%、15.78%。外部档案的 Simple 主指标与无修正结果接近，收益幅度体现该档案的分布。所有外部在线方法仍按原生的 99、66、33、0 四次计算发布一次，反馈自身的速度。形变实验的真值拟合独立运行，没有进入这些在线轨迹。正式推理包和先前实测的参数、延迟及显存开销见已有释放记录。[两种子的正式发布包](simple_res_pool_forecast.py) · [实测成本](results/simple_res_pool_runtime.csv)

在 `Corrector-no-gt` 目录运行以下命令。外部评分使用冻结清单校验实际代码和权重。

```bash
source env.sh
python -m error_transfer.deformation_continuity screen
python -m error_transfer.deformation_continuity summary
python -m error_transfer.deformation_audit
python -m error_transfer.deformation_boundary screen
python -m error_transfer.deformation_boundary summary
for task in freeze score summary; do
    python -m error_transfer.simple_res_external "$task"
done
for task in freeze score summary; do
    python -m error_transfer.simple_res_external_long "$task"
done
```

## 单轨迹末两次去噪能否辨认残差方向 · 2026-12-02

冻结同一个 DiPred，使用原生的 99、66、33、0 四次去噪。从同一条轨迹最后两次调用读取去噪输出层前的空间特征，另取对应的直接速度估计。所有模型接收当窗的二十帧冻结预测摘要、历史摘要和双时间均值基础修正。三组 16 通道读出分别使用最终速度及其内部时间差、标签 33 与 0 的去噪速度，或标签 33 与 0 的 48 通道隐层。附加输入均为两组各 48 张 16×32 特征图，网络容量、源训练计划和选模次数相同。头输出四个完整五帧残差，可改变整个窗口的均值。训练目标来自真实速度和五帧段之间的真实差，闭环阶段连续展开三窗。每个种子 184 条源轨迹、24 条标准开发轨迹，缓存清单保存实际 7,360 / 960 次样本级去噪调用。共同轨迹标签来自实测速度。[单轨迹特征](decoder_residual_data.py) · [监督和对照](decoder_residual.py) · [闭环训练](decoder_residual_closed.py)

同一到达历史上，16 通道隐层读出相对基础双时间均值的 MSE 降幅为 +2.37% / +2.56%，最终速度读出为 +1.26% / +1.24%。32 通道时两组分别为 +2.78% / +3.48% 与 +2.38% / +3.42%。按最终速度读出的 MSE 归一化，16 通道新增收益的窗内波动部分为 -0.011 / +0.006 个百分点。与最终速度所给四段波形正交的修正贡献为 -0.028 / -0.007 个百分点。在相同历史上，将附加特征替换为同文件另一初始起点的特征，保持当窗物理提前量，隐层可解释的主指标收益损失为 +0.56 / +0.39 个百分点。[按均值与波形分解](results/decoder_residual_components_w16_summary.csv) · [宽 32 种子 42](results/decoder_residual_latent_w32_42_dev_summary.csv) · [宽 32 种子 7](results/decoder_residual_latent_w32_7_dev_summary.csv)

在各模型沿自己发布值滚动 400 帧时，直接使用固定历史训练的隐层读出相对同容量最终速度读出为 -0.03%。按各自自主历史闭环训练 240 步后，第 21–200 帧隐层相对最终速度、同次中间去噪速度和双时间均值的合并 MSE 改善分别为 +0.62%、+0.64% 和 +2.24%。隐层相对最终速度的文件配对区间为 [-0.36%, +1.56%]，改善 7/12 文件。三个开发额外起点相对最终速度的收益为 +0.53%。原起点的首窗、第二窗和第 161–200 帧各为 +1.00% / +1.48%、+0.64% / -0.85%、+0.67% / +2.22%。相邻五帧段变化的误差解释率，隐层为 -0.110 / -0.108%，最终速度为 -0.121 / -0.071%。这些解释率的分母为各自实际轨迹上真实残差变化的能量。较宽隐层读出的源数据变化解释率为 0.13% / 0.25%，开发共同历史为 −0.19% / −0.13%。闭环训练后在较大真实变化处，预测与实测符号同向的能量占比为 48.83% / 49.85%。[逐时段与工况](results/decoder_residual_closed_dev_summary.csv) · [额外起点](results/decoder_residual_closed_extra_paired.csv) · [真实变化的误差和大误差信号符号](results/decoder_residual_closed_dev_changes.csv)

### 原 Simple 容量下使用去噪的有符号速度更新

双时间均值模型已有一对卷积输出可学习门控。用这对输出对标签 33 到 0 的原生物理速度更新加权，并保留原本可输出完整残差的读出。三组都能读取这一速度更新的窗均值，分别加入有序的窗内波动、波动的逐分量绝对值、只用窗均值。训练从和正式方案相同的初始化开始，各使用完全相同的 960 步闭环计划、源文件、选择预算和 3,042 参数。第 21–200 帧，有序组相对 Simple 改善 +9.46%，相对双均值为 -0.83%，相比只给更新均值与只给波动绝对值为 -0.39% 与 +0.10%。相对两种匹配对照，在额外起点上为 -0.37% 与 +0.14%。[训练与推理](decoder_stage_message.py) · [主开发配对](results/decoder_stage_message_dev_paired.csv) · [额外起点](results/decoder_stage_message_extra_paired.csv)

在有序模型的实际到达历史上，允许真值用每 4×4 个格点共用的有符号系数，在区间 [−1,1] 选择这条窗内变化的幅值，改善 +1.043 / +1.034 个百分点。允许系数异号相对只用 [0,1] 这一幅值区间增加 +0.565 / +0.544 个百分点。数对顺序为 42、7。该诊断覆盖这条固定速度变化方向及选定的空间范围。[分空间尺度和幅值范围](results/decoder_stage_message_limits_summary.csv)

A100-SXM4-80GB，批量 1，15 次交错运行的 200 帧中位耗时。增量显存在常驻权重分配后计算。末步消息的成本在单独一组计时中测得。所有在线推理路径每窗核验四次原生调用，后窗损失能反传至前窗发布值。[读出梯度](results/decoder_residual_audit_42.json) · [读出计时](results/decoder_residual_runtime.csv) · [原容量消息预算与梯度](results/decoder_stage_message_audit.json) · [原容量计时](results/decoder_stage_message_runtime.csv)

| 模型 | 参数 | 参数字节 | 延迟 ms | 增量显存 MiB |
| --- | ---: | ---: | ---: | ---: |
| Simple | 3,042 | 12,168 | 68.73 | 7.34 |
| 双时间均值 | 3,042 | 12,168 | 72.21 | 7.57 |
| 只读最终速度 | 17,962 | 71,848 | 80.25 | 7.57 |
| 读取两次去噪的速度 | 17,962 | 71,848 | 80.67 | 7.88 |
| 读取两次去噪的隐层 | 17,962 | 71,848 | 79.85 | 7.94 |
| 3,042 参数末步增量 | 3,042 | 12,168 | 73.84 | 9.09 |

在 `Corrector-no-gt` 中执行以下命令。两个历史复核成绩此前已冻结，新候选使用源与开发组。

```bash
source env.sh
python -m error_transfer.decoder_residual_data
python -m error_transfer.decoder_residual
python -m error_transfer.decoder_residual --width 32 --arms final latent
python -m error_transfer.decoder_residual_components
python -m error_transfer.decoder_residual_closed train
python -m error_transfer.decoder_residual_closed score --stage common
python -m error_transfer.decoder_residual_closed score
python -m error_transfer.decoder_residual_closed score --extra
python -m error_transfer.decoder_residual_closed score --arms latent --actions early late mean
python -m error_transfer.decoder_residual_summary --stage common
python -m error_transfer.decoder_residual_summary
python -m error_transfer.decoder_residual_summary --extra
python -m error_transfer.decoder_residual_audit audit
python -m error_transfer.decoder_residual_audit cost
python -m error_transfer.decoder_stage_message train
python -m error_transfer.decoder_stage_message score
python -m error_transfer.decoder_stage_message score --extra
python -m error_transfer.decoder_stage_message score --arms ordered --actions reverse
python -m error_transfer.decoder_stage_score summary
python -m error_transfer.decoder_stage_score summary --extra
python -m error_transfer.decoder_stage_limits
python -m error_transfer.decoder_stage_score audit
python -m error_transfer.decoder_stage_score cost
```

## 初始时序状态与当窗有符号误差变化 · 2026-12-02

正式三组继续使用 No Corrector、原始 Simple 和 3,042 参数的双时间均值 Corrector。开发主指标第 21–200 帧相对 Simple 的闭环降幅为 10.21%，冻结后在以往研究使用过的历史测试集复核为 15.78%。新模型只用 46 个训练文件和 12 个开发文件；另对已冻结的旧方案在历史文件上检验符号更新时间。以下数对均按种子 42、7 排列。源轨迹为每种子 184 个起点，开发为 24 个起点。共同历史的读出仅用实测速度监督，基准轨迹来自当时已固定的双均值模型。[三组正式比较与配对区间](results/simple_res_pool_paired_summary.csv)

### 正式方案在历史文件上是否也需要逐窗更新符号

此次仅复核已经发布的双时间均值模型及先前在开发集上独立训练的初始化符号、初始化完整差值对照。比较定义、两个种子的检查点、四种主次对照、分母、起点、分时段、配对统计和判断条件都在打开本次历史速度场前发布。相同 12 个历史文件此前已用于本项目的其他研究和正式三组复核。两个起点均独立滚动 400 帧。[已提交的冻结清单](results/contrast_evolution_historical_freeze.json) · [核对代码](contrast_evolution_historical.py)

| 第 21–200 帧动态更新相对的对照 | 两个种子的历史 MSE 降幅 |
| --- | ---: |
| 独立重训，仅保留首窗符号 | +1.68% / +2.57% |
| 独立重训，保持首窗完整差值 | +1.09% / +3.23% |
| 相同权重，固定首窗符号 | +1.95% / +2.17% |
| 相同权重，固定首窗完整差值 | +10.62% / +6.07% |

独立重训的符号对照是冻结清单指定的主对照。合并两种子，历史改善 +2.13%，描述性配对区间 [+1.51%, +3.88%]，共有 12/12 个文件改善；开发原起点和额外起点先前为 +1.56% 和 +2.10%。该主对照在两个种子上均为正，文件配对区间下限也为正。三个历史 Re 的合并改善为 10.58%、1.39%、0.73%，分别对应 Re 3,750、13,977、22,926。历史首窗、第二窗和 161–200 帧分别为 -1.17% / +1.14%、-0.24% / +0.16%、+3.85% / +4.51%。历史主指标的时段平均场、窗均值演化与窗内波动三项分别为 +1.58 / +2.24、+0.23 / +0.31 和 -0.13 / +0.02 个百分点，分母均为初始化符号对照的 MSE。合并两种子后，独立发布的相邻窗均值变化误差改善 −0.065%。这一对照支持后续窗更新符号对闭环场的贡献；对真实逐段残差变化的额外预测能力仍需单独证明。[逐工况与误差分解](results/contrast_evolution_historical_summary.csv) · [文件配对](results/contrast_evolution_historical_paired.csv)

### 保留每一帧的初始空间状态

网络分别接收初始 20 帧的均值、末帧相对均值的偏差和完整的 20 个中心化速度场。卷积编码保留网格位置，成对状态分量以可学习的频率与衰减率推进到当前物理时刻，再与当前已发布历史、原生预报、基础修正共同给出四个连续五帧段的有符号剩余误差。四段输出可同时改变窗均值与波动。独立训练的无序对照使用全部空间速度场，以每帧总动能排序后再送入相同网络；末帧及初始均值与有序臂相同。另比较只给末帧和均值、只给均值、固定状态时钟以及只用直接速度损失的版本。增加按文件配对的损失时，两起点来自同一源文件，物理提前量相同，实测误差差与窗内五帧段变化都进入监督。[状态网络、配对监督和共同历史评估](prefix_state.py)

| 共同历史第 21–200 帧，相对原双均值的 MSE 降幅 | 种子 42 | 种子 7 |
| --- | ---: | ---: |
| 有序前缀，宽 12 | −0.45% | +1.17% |
| 完整空间场无序，宽 12 | −0.19% | +0.52% |
| 末帧与均值，宽 12 | −0.40% | +0.88% |
| 只给初始均值，宽 12 | −0.35% | +1.95% |
| 有序前缀，宽 24 | −0.37% | +1.13% |
| 完整空间场无序，宽 24 | −0.43% | +1.56% |

在相同到达历史与固定有序权重下，保留首帧、末帧、各空间位置的均值，只倒转中间 18 帧。正常顺序相对该干预的主指标收益为 −0.014 / −0.327 个双均值 MSE 百分点。若保留同一首末帧和均值，将中间 18 帧的中心化空间场取自同文件另一开发起点，使用正确起点的收益为 −0.071 / −0.020 个百分点。后者只用于离线定位。无序模型在中间 18 帧倒转后指标在数值容差内相同。两个容量档和这两项干预未表明最初窗口的内部顺序能在后窗独立预测新增的误差变化。[匹配干预](prefix_state_order.py) · [种子 42](results/prefix_state_order_w12_42_summary.csv) · [种子 7](results/prefix_state_order_w12_7_summary.csv)

### 相邻时段的条件精度能否改善有符号残差估计

对四个五帧段分别估计相对基础速度的剩余误差 u、相邻段真实剩余误差的有符号变化 b，以及两项的条件精度 a、w。求解使 `Σ aᵢ(rᵢ−uᵢ)² + wᵢ(rᵢ−rᵢ₋₁−bᵢ)²` 最小的四段状态。后一窗接收自己上一窗末段的估计，首窗边界为零。训练对真实误差和真实变化使用两个高斯边缘损失，最终发布直接接受速度监督。局部对照把相邻段固定在各自的直接估计上，仍读取两侧的变化及其精度。常数精度对照训练相同的两个有符号估计器。概率量由单轨迹 Corrector 估计。[可微四段求解与变精度学习](error_chain.py)

在原双均值的共同轨迹上，联合求解相对双均值改善 0.138% / 0.085%，相对它自己的直接误差估计为 −0.006 / −0.032 个百分点。用真值提供各段的完整误差变化可使联合求解再改善 33.84 / 33.17 个百分点。只提供方向，并保留估计的大小，额外改善 0.60 / 0.48 个百分点；只提供真实大小并保留估计方向，额外改善 −11.79 / −11.87 个百分点。若让真值逐格选择五种相对精度中的最优值，额外改善 1.95 / 1.64 个百分点。每项均固定同一条真实部署可达的父历史和同一入窗估计，后三类结果只用于诊断。[真值干预与可选精度集合](error_chain_diagnose.py) · [种子 42](results/error_chain_diagnose_w12_42_dev_summary.csv) · [种子 7](results/error_chain_diagnose_w12_7_dev_summary.csv)

改变相邻段权重可能同时改变波形与幅值。将一条四段波形的额外幅值限制为源残差 RMS 的 25%，并要求幅值与相对精度在同一速度分量的 4×4 网格内共用。即使用真值为固定波形选择最优的有符号幅值，四种精度产生的波形仍有 2.79 / 3.06 个百分点的额外可表达收益。幅值限制为源 RMS 的 5% 时，额外可表达收益为 1.23 / 1.17 个百分点。该结果衡量这一组固定预测方向上的真值最佳选择。[有限幅值、空间共用的测量](error_chain_limits.py) · [种子 42](results/error_chain_limits_42_summary.csv) · [种子 7](results/error_chain_limits_7_summary.csv)

据此训练两个等容量读出。一个预测连续的相对精度与有符号幅值，另一个只能调节原联合估计方向的幅值。另训练只调精度的对照。主开发共同轨迹上，允许改变波形的版本相对双均值改善 0.96% / 1.32%，只调幅版为 0.43% / 1.64%。把预测更新在四段时间轴上分解为平行、正交于原波形两项，实际正交分量贡献 0.44 / 0.03 个百分点。涉及真值的选取结果均未进入这三个读出的输入。[从合法实时输入学习精度与幅值](error_chain_shape.py) · [种子 42](results/error_chain_shape_shape_42_dev_normal_summary.csv) · [种子 7](results/error_chain_shape_shape_7_dev_normal_summary.csv)

### 各自发布 400 帧与全局精度对照

所有实验性读出在每窗从冻结原 DiPred 取一条原生轨迹。初始时序读出做 640 步共同历史训练后，再用相同计划做 320 步三窗闭环训练。条件精度与全局精度读出各做 480 步共同训练和 160 步三窗闭环训练。闭环标签随当前实际发布更新，真实父窗误差只进入训练损失。波形选择器在固定基准的源轨迹上训练 480 步，再接入自己的反馈。两种子每组都有一个容量和预算匹配的机制对照。表中相对 Simple 和双均值的整体数字包含额外的容量与训练；正式公平对比仍使用 3,042 参数的原三组。[初始状态闭环训练](prefix_state_closed.py) · [条件精度闭环训练](error_chain_closed.py) · [波形发布](error_chain_shape_replay.py)

| 模型 | 相对原 Simple | 相对双均值 | 相对匹配机制对照 |
| --- | ---: | ---: | ---: |
| 有序初始状态 | +9.29% / +10.46% | -1.67% / +0.91% | -0.16% / +0.33% |
| 按输入估计精度的联合求解 | +10.76% / +9.79% | -0.02% / +0.17% | -0.21% / -0.06% |
| 全局精度的联合求解 | +11.38% / +12.84% | +0.67% / +3.55% | +0.08% / +0.15% |
| 按输入选择四段波形 | -6.08% / +8.45% | -18.90% / -1.31% | -8.21% / -1.40% |

主指标为各自轨迹第 21–200 帧的 MSE，数对按种子 42、7 排列。各行匹配对照依次为用全体无序空间帧编码初始状态、相同输入条件精度下只做局部融合、相同全局精度下只做局部融合、只调原波形的有符号幅值。相对无序对照，有序初始状态在原起点两种子合并为 +0.08%（配对区间 [-1.74%, +0.62%]），额外三个起点为 +0.07%。[原起点配对](results/prefix_state_closed_dev_paired.csv) · [额外起点](results/prefix_state_closed_extra_paired.csv) · [输入条件精度对照](results/error_chain_closed_dev_release_summary.csv) · [波形选择对照](results/error_chain_shape_common_dev_release_summary.csv)

在最初三组精度读出中，每个速度分量共享一组可学习精度取得更小的开发 MSE。为区分精度的简化与真正的跨段消息，补训了两个同预算对照。一个保留双向局部更新但在相邻位置用直接估计作为参照，另一个仍监督全部段变化和精度、仅将直接估计加入速度场。全局精度的联合求解比局部对照合并改善 +0.12%（[+0.01%, +0.27%]），比仅发布直接读出的模型为 -1.23% / +1.35%；在额外起点上分别为 +0.45% / +0.64% 和 -1.57% / +1.60%。[三组全局精度对照](error_chain_constant.py) · [逐工况和逐时段](results/error_chain_constant_release_summary.csv) · [按文件配对](results/error_chain_constant_paired.csv)

随后仅改变直接读出的辅助标签。两个模型都只发布直接估计，两个输出头都有速度监督，辅助头分别学习相邻五帧段的真实残差变化、同一段的真实残差水平。共同训练、闭环训练、容量与开发检查次数均匹配。使用真实变化标签的主开发收益为 -0.13% / -0.26%，按文件合并为 -0.20%（[-0.87%, +0.03%]）；三个额外起点为 -0.22%。[辅助标签对照](results/error_chain_auxiliary_summary.csv) · [配对区间](results/error_chain_auxiliary_paired.csv)

直接双精度矩阵求解独立核对四段正规方程，最大差异低于 1e−12。用第 21–40 帧误差反传，初始时序状态、上一窗发布以及上一窗估计误差均有非零梯度。所有在线读出每窗实际去噪调用顺序均为 99、66、33、0。A100-SXM4-80GB、批量 1，单进程交错计时 15 次，中位延迟为完整 200 帧；增量显存从扣除各模型常驻分配后计算。检查点附优化器、学习率调度、随机状态、训练样本计划摘要和源码校验值。[梯度核验种子 42](results/error_chain_audit_42.json) · [种子 7](results/error_chain_audit_7.json) · [逐次计时](results/error_chain_runtime.csv)

| 发布方案 | Corrector 参数 | 参数字节 | 200 帧延迟 ms | 增量显存 MiB |
| --- | ---: | ---: | ---: | ---: |
| 原始 Simple | 3,042 | 12,168 | 68.47 | 7.34 |
| 双均值 | 3,042 | 12,168 | 71.56 | 7.57 |
| 双均值加初始时序状态 | 19,232 | 76,928 | 89.41 | 7.66 |
| 双均值加输入条件精度 | 12,246 | 48,984 | 82.78 | 8.57 |
| 双均值加全局精度 | 12,246 | 48,984 | 82.90 | 8.57 |
| 全局精度，仅发布直接读出 | 12,246 | 48,984 | 77.68 | 8.50 |
| 双均值加可学习波形 | 24,154 | 96,616 | 86.67 | 7.88 |

在 `Corrector-no-gt` 目录加载 `env.sh` 后，先运行 `python -m error_transfer.residual_change_data` 构建可复用源轨迹，随后按以下顺序复现。历史复核在清单冻结后运行。

```bash
python -m error_transfer.prefix_state
python -m error_transfer.prefix_state --width 24 --arms ordered unordered
python -m error_transfer.prefix_state_order
python -m error_transfer.prefix_state_closed train
python -m error_transfer.error_chain
python -m error_transfer.error_chain --arms constant_local constant_direct constant_repeat
python -m error_transfer.error_chain_closed train
python -m error_transfer.error_chain_closed train --arms constant_local constant_direct constant_repeat
python -m error_transfer.error_chain_diagnose
python -m error_transfer.error_chain_direction
python -m error_transfer.error_chain_limits
python -m error_transfer.error_chain_shape
for study in prefix_state_closed error_chain_closed; do
    python -m error_transfer.$study score --stage common
    python -m error_transfer.$study score
    python -m error_transfer.$study score --extra
done
python -m error_transfer.prefix_state_closed score --arms ordered --actions reverse mean_release
python -m error_transfer.error_chain_closed score --arms joint --actions local global clear reverse_change
for opt in '' '--extra'; do
    python -m error_transfer.error_chain_closed score --arms constant_local constant_direct constant_repeat $opt
done
python -m error_transfer.error_chain_closed score --arms constant --actions local direct clear reverse_change
python -m error_transfer.error_chain_shape_replay
python -m error_transfer.prefix_state_summary
python -m error_transfer.error_chain_constant
python -m error_transfer.error_chain_audit audit
python -m error_transfer.error_chain_audit cost
python -m error_transfer.contrast_evolution_historical freeze
python -m error_transfer.contrast_evolution_historical score
python -m error_transfer.contrast_evolution_historical summary
```

## 用单轨迹信息判断残差方向 · 2026-12-02

正式三组仍为 No Corrector、原始 Simple 和已冻结的双时间均值模型。主指标为每个模型沿自身轨迹预测第 21–200 帧的物理 MSE。以两个训练种子按文件配对、三个 Re 等权计算，相对 Simple，已发布方案在开发原起点改善 **10.21%**，在同文件的三个额外起点改善 **12.15%**，在历史测试文件改善 **15.78%**。历史测试三个 Re 的收益差异较大。开发相对原始 Simple 的总降幅中，整个评价时段平均误差场贡献 9.29 / 7.86 个百分点，逐窗均值变化贡献 1.08 / 1.35 个百分点，窗内波动贡献 0.41 / 0.43 个百分点。以下探索沿用种子 42、7 的顺序，均只使用训练和开发文件。[正式三组与逐时段结果](results/simple_res_correspondence_long_summary.csv) · [两种子配对估计](results/simple_res_pool_paired_summary.csv)

下表将两个训练种子的 MSE 合并后计算相对降幅，单位为物理速度 MSE × 10⁻⁴。按文件在各 Re 内配对重采样的开发 95% 区间为 [6.90%, 19.77%]，历史区间为 [11.98%, 25.83%]；起点复测使用相同开发文件。历史划分曾用于以往研究，本轮冻结权重后用于复核。

| 第 21–200 帧 | No Corrector | Simple | 双时间均值 | 相对 Simple 降幅 |
| --- | ---: | ---: | ---: | ---: |
| 开发原起点 | 3.7621 | 3.6663 | 3.2921 | 10.21% |
| 开发额外起点 | 3.9851 | 3.8712 | 3.4009 | 12.15% |
| 历史测试 | 2.9542 | 2.8055 | 2.3627 | 15.78% |

### 上一窗和当窗的修正方向发生冲突时

当两个时间均值差的符号与上一窗相反时，分别训练允许翻转符号、仅允许缩小幅值的两个等容量模型。其余位置保留原发布。先冻结双均值模型，用当窗实测速度计算每个格点、速度分量和连续五帧内任意权重带来的精确 MSE 变化。即便用真值选择权重，有符号选择比最优幅值调节额外改善也只有 0.29 / 0.19 个百分点。该测量只覆盖这条特定的冲突消息和这些既有轨迹。[条件、输入和监督量](direction_trust_data.py) · [实测上限与学习读出](direction_trust.py)

再用原 3,042 个参数，从相同初始权重、抽样、训练预算和选模机会，分别进行 960 步闭环训练。每个模型反馈自己的速度。相对同预算 Simple，有符号版改善 10.42% / 9.82%。直接比较能否翻转方向，比只许调整幅值的重训对照改善 −0.031% / 0.000%，相对原双均值模型为 −0.41% / +0.20%。另外三个起点上，翻转相对仅调幅为 −0.039% / 0.000%。没有观察到给这条消息选择旧符号所带来的独立收益。[完整训练](direction_trust_joint.py) · [实际开发成绩](results/direction_trust_dev_summary.csv) · [额外起点](results/direction_trust_extra_summary.csv)

### 从已观测前缀测量短程预测误差

用三段连续五帧的速度均值预测第四段，两种时间顺序共用一个网络。它在开发集上预测后一段比沿用最近一段速度的 MSE 低 42.38% / 43.18%。在同一个前缀内，前向误差与反向误差的半和、半差分别保留对时间翻转对称和反对称的分量。训练另一个空间网络读初始前缀和当前已发布前缀，估计当窗四个五帧分段的实际剩余误差。附加头只估计窗内变化，正式双均值模型的原始修正可以有任意窗均值。[短程预测器](prefix_innovation.py) · [读出与直接速度对照](prefix_innovation_wave.py)

在原双均值模型到达的相同历史上，合法有符号读出在首窗改善 0.50% / 0.51%，第二窗为 −0.35% / −0.50%，主指标为 −0.030% / +0.012%。直接读速度变化的等宽对照为 +0.118% / +0.097%。将宽度由 16 增至 32 后，有符号版主指标仍为 +0.046% / −0.003%。独立诊断在每一窗只为读出提供该窗之前刚结束的 20 帧**真值**构造短程误差，输入主干的历史仍取原自主轨迹。此时宽 16 的结果为 +2.96% / +3.43%，去掉时间反对称分量的符号后为 +0.76% / +1.33%；宽 32 的有符号结果为 +5.26% / +4.92%。后续前缀中的真实短程误差具有信息，合法闭环前缀尚未恢复这种信息。测得的诊断增益仅用于解释信息缺口。[额外测量的构造与边界](prefix_innovation_measured.py) · [种子 42 合法读出](results/prefix_innovation_wave_signed_w32_42_dev_normal_summary.csv) · [种子 42 实测对照](results/prefix_innovation_wave_measured_signed_w32_42_dev_normal_summary.csv) · [种子 7 实测对照](results/prefix_innovation_wave_measured_signed_w32_7_dev_normal_summary.csv)

将合法短程误差读出接入闭环，各自预测 400 帧。有符号读出的主指标相对双均值模型为 +0.48% / −1.68%，相对相同输入但只给方向差幅值的读出为 −0.005% / −1.17%。两个模型的总体优势主要来自共同的双均值修正。在这些训练预算和数据下，短程预测误差尚未转为稳定的额外帧间收益。[各自滚动的评分实现](segment_propagation_score.py) · [闭环分时段结果](results/prefix_innovation_replay_dev_summary.csv)

### 直接传递上一段实际发布的五帧修正

每个 20 帧窗口按物理时间等分为四段。对下一段的每个对应位置，模型同时读取上一段五帧的估计修正、上一段的原生速度和当段原生速度。第一段使用实测前缀末五帧的速度及零修正，后续段只传自己的估计。设当前直接估计为 D，当前原生预测为 P，上一段的两项为 C_prev 与 P_prev。新修正为 `C = D + K × (C_prev + a × (P_prev − P) − D)`。a 和 K 都从已有的分组卷积输出学习。其中直接估计保留完整时空输出，传递的修正与速度场同单位。[训练和发布实现](segment_propagation.py)

主比较和机制对照均有 3,042 个参数，每个种子与原 Simple 使用同一个 960 步抽样计划、2–3 窗展开阶段和六次开发检查。训练时起始单窗阶段同样匹配。每个臂的源训练样本去噪调用数为 84,384 / 84,944。下表为有序传播相对各行对照的第 21–200 帧闭环 MSE 降幅，种子顺序为 42、7。

| 比较对象 | 开发原起点 | 同文件三个额外起点 |
| --- | ---: | ---: |
| 原始 Simple | +10.39% / +9.40% | +12.35% / +11.44% |
| 已发布的双时间均值 | -0.44% / -0.26% | -0.34% / -0.26% |
| 重训并清除上一段修正 | +0.46% / +0.03% | +0.48% / +0.10% |
| 重训并只保留上一段修正的均值 | -0.09% / -0.02% | -0.14% / -0.03% |
| 固定权重，将上一段修正取时间均值 | -0.02% / +0.05% | -0.06% / +0.06% |
| 固定权重，将上一段修正按五帧倒序 | -0.001% / -0.007% | -0.04% / +0.05% |
| 固定权重，仅在窗边界清除上一段修正 | -0.07% / +0.28% | -0.10% / +0.40% |

有序传播相对 Simple，在首窗为 -8.21% / -6.43%，在 161–200 帧为 +14.29% / +14.29%，在 201–400 帧为 +24.93% / +22.66%。在各自实际输入上，用真值速度减去原生速度，得到相隔五帧的真实残差，再与模型预测的残差变化比较。相对只传均值的独立训练模型，有序状态在全部五帧段上的变化 MSE 降幅为 +0.02% / +0.05%，在跨窗边界为 -0.01% / +0.10%。在有序模型自己的同一历史上，其相对本模型直接读出 D 的变化误差改善为 -0.002% / +0.041%。此实验未观察到完整有序状态可靠胜过仅传均值的整体优势，保留原双时间均值模型为正式方案。[分窗口开发结果](results/segment_propagation_dev_summary.csv) · [额外起点](results/segment_propagation_extra_summary.csv) · [五帧变化与边界](results/segment_propagation_changes.csv)

全程从同一冻结 DiPred 取一个样本，每窗实际四次去噪。对第二窗实测速度损失求导，上一窗发布和估计修正的梯度范数在两个种子均非零。跨段携带状态的逻辑大小为 160 KiB，五帧视图所在张量的实际存储合计为 400 KiB。A100-SXM4-80GB、批量 1、每臂 15 次交错计时，表中为 200 帧端到端中位数和扣除常驻分配后的显存峰值。短程误差模型额外训练短程预测器和读出各 640 步，冻结符号读出额外训练 480 步。两者的源主干缓存开销和各次训练时间分别随缓存清单、训练曲线保存。[种子 42 梯度与公式核对](results/segment_propagation_audit_42.json) · [种子 7](results/segment_propagation_audit_7.json) · [逐次计时](results/segment_propagation_runtime.csv)

| 模型 | Corrector 参数 | 权重字节 | 200 帧延迟 ms | 增量显存 MiB |
| --- | ---: | ---: | ---: | ---: |
| Simple | 3,042 | 12,168 | 69.29 | 7.34 |
| 双均值 | 3,042 | 12,168 | 72.59 | 7.57 |
| 逐段传播 | 3,042 | 12,168 | 76.03 | 9.52 |
| 联合训练的符号选择 | 3,042 | 12,168 | 74.41 | 9.14 |
| 冻结双均值加符号读出 | 7,828 | 31,312 | 78.93 | 8.83 |
| 双均值加短程误差读出 | 31,896 | 127,584 | 86.46 | 7.63 |

以下命令在项目的 `Corrector-no-gt` 目录运行。评估读取各自完成训练的检查点；实测输入对照只用于离线诊断。

```bash
source env.sh
python -m error_transfer.direction_trust_data
python -m error_transfer.direction_trust
python -m error_transfer.direction_trust_joint
for opt in '' '--extra'; do
    python -m error_transfer.direction_trust_score score $opt
    python -m error_transfer.direction_trust_score summary $opt
done
python -m error_transfer.residual_change_data
python -m error_transfer.prefix_innovation
python -m error_transfer.prefix_innovation_wave
python -m error_transfer.prefix_innovation_measured
python -m error_transfer.segment_propagation_score score prefix
python -m error_transfer.segment_propagation_score summary prefix
python -m error_transfer.segment_propagation
for opt in '' '--extra'; do
    python -m error_transfer.segment_propagation_score score segment $opt
    python -m error_transfer.segment_propagation_score summary segment $opt
done
python -m error_transfer.segment_propagation_changes
python -m error_transfer.segment_propagation_audit audit
python -m error_transfer.segment_propagation_audit cost
```

## 用后续窗口更新有符号误差 · 2026-12-02

正式主基线沿用原始 Simple。已发布的双时间均值模型与 Simple 各有 3,042 个参数。以下新实验只使用训练与开发划分，数对依次为训练种子 42、7。先检验已经有效的带符号速度差是否需要随时间更新，再检验能否预测尚未观测到的残差变化。

### 已发布模型需要在后续窗口重新读取什么

每个格点、每个速度分量有两个可用时段的均值。两者的半差为 `d = (M4 − M20) / 2`，进入原模型的有符号项为 `(g4 − g20) d`。所有对照均保留当前共同均值、当前逐帧门控和直接残差项，并在首窗发布完全相同的结果（固定权重时）。固定符号只用首窗的符号乘当前绝对值，固定完整差值沿用首窗的符号及大小。每个窗口仍产生一个原始 DiPred 样本。[干预与匹配训练](contrast_evolution.py) · [完整轨迹与同历史测量](contrast_evolution_score.py)

| 相对哪一种对照 | 权重 | 开发原起点 MSE 降幅 | 同文件另外三个起点 |
| --- | --- | ---: | ---: |
| 固定首窗符号 | 原模型固定权重 | 3.00% / 2.28% | 2.69% / 2.37% |
| 固定首窗符号 | 独立重训 960 步 | 2.24% / 0.89% | 2.88% / 1.32% |
| 固定首窗完整差值 | 原模型固定权重 | 11.78% / 7.51% | 12.19% / 9.41% |
| 固定首窗完整差值 | 独立重训 960 步 | 3.34% / 2.01% | 3.87% / 2.75% |

每个模型独立反馈自己的发布。重训组匹配原模型的两个样本序列、每次展开、梯度预算、六次开发选模与优化器设置。比较分母为各行对照。在原模型到达的相同历史上，使用当前符号比使用首窗符号的单步 MSE 低  0.52% / 0.36%。固定权重时，自主反馈放大了一步差异。

重训后的固定符号对照中，主指标差异分解为共同的时间平均场 1.97 / 0.56、变化的窗均值 0.30 / 0.32、窗内波动 -0.04 / 0.01 个百分点。两种独立发布的相邻窗均值变化误差相差 0.14% / 0.82%（正数表示动态来源更准）。[逐条件结果](results/contrast_evolution_dev_summary.csv) · [额外起点](results/contrast_evolution_extra_summary.csv) · [文件配对区间](results/contrast_evolution_paired.csv)

### 从实测剩余误差学习更新

先固定双时间均值模型，在它自己的轨迹上用四个连续五帧均值表示每窗的剩余误差。读出接收已发布历史、当窗原生预测与双均值模型的修正，用真实速度监督误差水平和相对上一段末端的有符号变化。每窗只传递模型估计的四段误差。三个等容量重训对照分别直接读出误差、清空状态、只传递上一窗状态的均值。另在诊断中提供真实父窗误差。每个种子有 184 条源轨迹和 24 条开发轨迹。[源轨迹与观测量](residual_change_data.py) · [读出训练](residual_change.py)

仅沿固定轨迹评估时，递推读出的主指标改善 2.82% / 4.83%，五帧段之间的剩余误差变化很难恢复。相隔 80 帧的窗均值误差变化，在两个端点都已经生成时，递推读出解释 4.18% / 6.94% 的变化能量。将宽度从 12 增至 24，完整同轨迹读出的窗内收益仍为 0.01 / -0.05 个百分点。把实测父窗误差交给直接读出时，总体 MSE 可改善 6.58% / 7.97%，取实测父窗的均值已经能改善 8.51% / 9.83%。这些数字来自给定历史的局部测量。[按时距拆解](results/residual_change_scales_w12_summary.csv) · [两个容量档](results/residual_change_common_summary.csv)

将只用固定轨迹训练的递推头真正接入反馈后，主指标相对原双均值模型的改善变为 -20.16% / -90.31%。于是给每个读出相同的 320 步三窗闭环训练，标签对应各自实际输入与单次主干输出。反传核验了后窗损失对前窗发布和估计状态均有非零梯度。[闭环训练与发布](residual_change_closed.py) · [梯度及采样核验](results/residual_change_audit.json)

| 闭环递推读出相对的对照 | 第 21–200 帧 MSE 降幅 |
| --- | ---: |
| 原双时间均值发布，额外容量与训练有差异 | 2.69% / 4.66% |
| 同预算直接读出，读取上一窗状态 | -0.15% / 0.29% |
| 同预算清空状态 | 0.19% / 0.95% |
| 同预算仅传递上一窗状态均值 | -0.39% / -0.17% |
| 同权重仅发布新增修正的窗均值 | 0.22% / 0.01% |

相对仅传递状态均值的匹配读出，四段状态在相隔 20、40、80 帧的误差变化上分别改善 -0.82% / -0.62%，-0.87% / -0.28%，-0.76% / 0.62%。这里按两个独立发布的速度场与实测速度直接计算误差，再取窗均值并求跨窗差。[完整分时段与逐工况比较](results/residual_change_release_summary.csv) · [实际轨迹的变化误差](results/residual_change_paths_summary.csv)

### 在目标窗口生成前发出误差变化预测

从第 3–6 个已发布窗口分别预报 20、40、80 帧后的窗均值剩余误差相对当前的变化。输入止于发出时刻，预测器在 46 个源文件训练。四个同容量对照分别读入已发布速度变化及修正变化的有符号值、两者逐分量绝对值、仅当窗信息，以及离线额外提供实测误差变化。目标时刻到达后，检验这个早先发出的预测能否对该时刻的直接估计提供新信息。融合系数只用源文件学习，对照允许重新组合先前与当期的估计。[前瞻实验](residual_change_anticipation.py) · [到达时刻增量验证](residual_change_delayed.py)

| 提前量 | 有符号输入的变化解释率 | 只用当窗的解释率 | 有符号预测在到达时对 MSE 的独立降幅 |
| --- | ---: | ---: | ---: |
| 20 帧 | -0.81% / 0.68% | -0.43% / 0.02% | −0.027% / −0.0002% |
| 40 帧 | 1.47% / 2.05% | 2.13% / 1.83% | 0.36% / -0.04% |
| 80 帧 | 3.17% / 3.62% | 3.90% / 3.58% | 0.16% / -0.04% |

这里的解释率以“未来误差等于当前误差”的变化损失作分母，到达时降幅则使用配对速度 MSE。后者来自同历史诊断。原始绝对速度数值、同历史拟合与各自闭环成绩保留独立记录。[种子 42 的到达时结果](results/residual_change_delayed_42_summary.csv) · [种子 7 的到达时结果](results/residual_change_delayed_7_summary.csv)

正式的双时间均值候选与两个时间对照均有 3,042 个参数。实验性闭环读出另有 12,938 个参数和每条轨迹 65,536 字节状态，总计 15,980 个参数。A100 单卡批量 1 交错计时，预测 200 帧的中位耗时为 Simple 64.40 ms、双时间均值 67.38 ms、双时间均值加递推读出 72.42 ms；相应滚动时增量显存峰值为 7.34、7.57、7.63 MiB。所有在线臂每窗仍调用四次相同去噪器。公共轨迹训练使用缓存中的实测标签，闭环训练的源去噪调用及实际耗时另存训练曲线。[实测成本](results/residual_change_runtime.csv)

复现命令在 `Corrector-no-gt` 目录下执行。汇总两种容量时使用各自的已训练对照。

```bash
source env.sh
python -m error_transfer.contrast_evolution
for opt in '' '--extra'; do
    python -m error_transfer.contrast_evolution_score score $opt
    python -m error_transfer.contrast_evolution_score summary $opt
done
python -m error_transfer.contrast_evolution_pairs
python -m error_transfer.residual_change_data
python -m error_transfer.residual_change
python -m error_transfer.residual_change --width 24 --arms evolve reset oracle_direct
python -m error_transfer.residual_change_scales
python -m error_transfer.residual_change_scales --width 24 --arms evolve reset oracle_direct
python -m error_transfer.residual_change_closed fit
python -m error_transfer.residual_change_closed score --stage common
python -m error_transfer.residual_change_closed score
python -m error_transfer.residual_change_closed score --arms evolve --actions clear unordered mean_release
python -m error_transfer.residual_change_summary
python -m error_transfer.residual_change_paths
python -m error_transfer.residual_change_anticipation
python -m error_transfer.residual_change_delayed
python -m error_transfer.residual_change_audit audit
python -m error_transfer.residual_change_audit cost
```

## 从两个时间段读取速度的 Corrector · 2026-12-02

在原始 Simple 的输入、3,042 个参数和单轨迹主干预算下，网络可以为每个未来帧分别学习两个速度差的有符号权重。一个来源是最近历史 20 帧的均值，另一个是历史末 4 帧和当窗原生预测前 16 帧的均值。两者都来自当前轨迹。记这两个场为 `M20`、`M4`，第 t 帧发布值为 `P_t + direct_t + g4_t (M4 − P_t) + g20_t (M20 − P_t)`。权重由同一个 3D CNN 从可用历史和预测生成，训练只读原始速度监督。直接残差项保留完整输出能力。这一版本称为 `pool_fixed`，两个速度差都在当前位置计算。[预测实现](simple_res_velocity.py) · [自主训练](simple_res_correspondence.py)

### 960 次匹配更新与冻结后的历史测试复核

正式发布使用原始 Simple 结构及同格双均值头，各 3,042 个参数。同一种子下，每一组使用相同的 46 个训练文件、抽样顺序和开发选模次数。初始 480 次更新后，两组从各自末步参数及优化器状态出发，再做 480 次更新，训练时展开两个或三个连续窗口。从六次开发检查选权重。每个种子下 Simple 与 Proposed 使用的训练去噪样本调用数完全一致，分别为 84,384 和 84,944。训练耗时保存在各臂曲线中。[续训实现](simple_res_pool_long.py) · [开发主结果](results/simple_res_correspondence_long_summary.csv)

第 21–200 帧的物理 MSE 先在文件内平均，再对同一 Re 内的文件取平均，最后各 Re 等权。每列数对依次为种子 42、7。历史文件与训练、开发文件无重叠，旧研究使用过该测试集。本次先固定候选、对照、权重与统计口径再打开历史数据，历史得分未参与选模。[冻结清单](results/simple_res_pool_historical_freeze.json) · [历史逐工况结果](results/simple_res_pool_historical_summary.csv)

| 数据 | No Corrector | Simple | 双时间均值 Corrector | 相对 Simple 降幅 | 改善的文件 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发，原两个起点 | 0.00037621 | 0.00036550、0.00036777 | 0.00032608、0.00033233 | 10.78%、9.63% | 12/12、12/12 |
| 开发，同文件另外三个起点 | 0.00039851 | 0.00038526、0.00038899 | 0.00033656、0.00034362 | 12.64%、11.66% | 12/12、12/12 |
| 历史测试，两个起点 | 0.00029542 | 0.00027892、0.00028219 | 0.00023582、0.00023671 | 15.45%、16.11% | 12/12、12/12 |

正数表示相对 Simple 的 MSE 下降。每行采用同一已选权重，直接滚动 400 帧。

| 预测时段 | 开发降幅，两个种子 | 历史测试降幅，两个种子 |
| --- | ---: | ---: |
| 1–20 | -7.51%、-7.83% | -5.92%、-4.58% |
| 21–40 | 1.46%、1.34% | 5.41%、5.78% |
| 41–80 | 5.45%、4.56% | 8.47%、9.10% |
| 161–200 | 14.70%、14.35% | 24.15%、24.73% |
| 201–400 | 25.40%、23.03% | 28.67%、30.01% |
| 1–400 | 19.42%、17.54% | 23.08%、24.31% |

按文件先合并两个训练种子，历史测试主指标降幅 15.78%。固定三个 Re，在各 Re 内按文件成对有放回抽样 10,000 次，描述性 95% 区间为 [11.98%, 25.83%]。同一文件的多个起点和两个种子一起进入重采样。[各组配对汇总](results/simple_res_pool_paired_summary.csv) · [开发新起点](results/simple_res_pool_origins_long_summary.csv)

### 长训练下的收益来源

在同数据、同预算下重新训练每个机制对照。表中改善率的分母为该行对照自身的 MSE。‘仅窗均值’约束的是新增消息，原始直接残差头仍然能随帧变化。‘共同参照’将两个时间段的均值取平均，‘差值大小’保留两者共同均值及其逐分量差值绝对值。

| 双时间均值相对的对照 | 开发，原起点 | 开发，新增起点 | 历史测试 |
| --- | ---: | ---: | ---: |
| 仅把附加消息的窗均值加回 | 4.033%、0.003% | 5.23%、0.07% | 0.12%、-0.46% |
| 只给共同参照 | 2.67%、1.26% | 3.56%、1.94% | 3.68%、2.76% |
| 共同参照及差值大小 | 2.45%、2.17% | 3.07%、2.47% | 4.74%、1.83% |

冻结权重复核表明，保留两个时间段速度差的符号在两个历史种子上均优于只提供共同参照和只提供差值大小。每个历史 Re 上主指标均好于 Simple，Re 3,750 改善 54.92%、54.05%，Re 13,977 改善 5.80%、7.82%，Re 22,926 改善 4.40%、5.12%。改善幅度有明确的工况差异。相对仅把附加修正的窗均值加回的对照，历史主指标的变化方向随种子改变，支持重点研究怎样预测剩余的逐帧误差。

在原开发起点，第 21–200 帧降幅分为整个时段的平均误差场、各窗均值随时间的变化、窗内波动三项。种子 42 的三项贡献依次为 9.290、1.079、0.415 个百分点，种子 7 为 7.856、1.349、0.429 个百分点。各项均按 Simple 的总 MSE 归一化。这是对两种闭环输出误差的分解，机制的独立作用由上表的重训对照检验。[误差分量](results/simple_res_correspondence_long_components.csv) · [对照运算](simple_res_velocity.py)

在一张 A100-SXM4-80GB 上，批量 1，交错次序各计时 15 次。200 帧端到端中位耗时为 Simple 64.12 ms、Proposed 65.52 ms，变化 +2.2%。扣除各模型常驻分配后，滚动期间增量显存峰值分别为 7.34、7.57 MiB。两者的可训练参数各占 12,168 字节。两个正式部署包分别为 15,411 和 15,402 字节，每个包只含一个头及少量元数据。实测 400 帧中每窗原主干去噪调用恰为四次，下一窗只读上一窗发布的场。默认推理入口使用 960 步候选。[计时原始值](results/simple_res_pool_runtime.csv) · [推理入口](simple_res_pool_forecast.py) · [种子 42 重放](results/simple_res_pool_release_960_42.json) · [种子 7 重放](results/simple_res_pool_release_960_7.json)

复现正式比较时，先训练并锁定开发权重，再运行历史评分。

```bash
source env.sh
python -m error_transfer.simple_res_dynamics --arms simple
python -m error_transfer.simple_res_correspondence
python -m error_transfer.simple_res_pool_long
python -m error_transfer.simple_res_correspondence_score score
python -m error_transfer.simple_res_correspondence_score summary
python -m error_transfer.simple_res_pool_origins score
python -m error_transfer.simple_res_pool_origins summary
python -m error_transfer.simple_res_correspondence_score score --extended
python -m error_transfer.simple_res_correspondence_score summary --extended
python -m error_transfer.simple_res_pool_origins score --extended
python -m error_transfer.simple_res_pool_origins summary --extended
python -m error_transfer.simple_res_pool_historical freeze
python -m error_transfer.simple_res_pool_historical score
python -m error_transfer.simple_res_pool_paired --historical
python -m error_transfer.simple_res_pool_runtime
python -m error_transfer.simple_res_pool_release --budgets 960
```

### 480 次匹配更新

开发集 3 个 Re、12 个文件，每个文件从 0、400 两处自主预测 400 帧。表内是第 21–200 帧物理 MSE。每组使用相同初始化、起点、输入字段、主干调用数、优化器和三次开发选模机会。所有数对按种子 42、7 排列。[完整三组结果及逐工况](results/simple_res_correspondence_summary.csv)

| 方法 | 种子 42 | 种子 7 | 分别较 Simple 的 MSE 降幅 |
| --- | ---: | ---: | ---: |
| No Corrector | 0.00037621 | 0.00037621 | −1.59%、−1.52% |
| Simple | 0.00037034 | 0.00037060 | 基线 |
| 同格双均值 `pool_fixed` | 0.00035291 | 0.00034488 | 4.71%、6.94% |

同格双均值改善了 11/12、12/12 个文件，两个种子在全部三个 Re 上均改善。第 1–20 帧分别恶化 1.46%、4.66%；第 21–40 帧改善 1.36%、1.30%，第 161–200 帧改善 5.66%、9.85%，第 201–400 帧改善 9.28%、14.14%。相对 Simple 的主指标增益中，分别有 4.082、5.510 个百分点来自九个窗口共有的平均误差场，0.322、1.078 来自窗均值随时间的变化，0.300、0.350 来自窗内波动。[独立发布的误差分解](results/simple_res_correspondence_components.csv)

读取实际错开 4 帧和 20 帧的逐帧速度时，只在本格传递比同时学习二维位移更好。将各自源序列先取均值后，保留位移的读出改善 4.71%、5.45%。固定训练权重后置换源时间、反向位移和对称插值均单独滚动评分。训练时改为取有符号的前后半段变化，未显示相对于只用变化幅度的稳定大幅优势。[对照与干预](results/simple_res_correspondence_summary.csv)

为检验时间关系的独立贡献，重新训练三个精确对照。第一个只让附加消息改变窗均值；第二个合并两个来源，只提供共同参照；第三个保留两来源差的大小。各组的完整直接残差头和可训练自由度保持一致。在原开发起点上，`pool_fixed` 相对仅发窗均值的匹配版本改善 −0.784%、+0.691%，相对共同参照为 −1.030%、+0.735%，相对只给差值大小为 −1.104%、+1.740%。这三个对照的优势方向均随种子变化。双精度数值检查验证，合并参照只移除 `(g4−g20)(M4−M20)/2`，仅发窗均值只移除该消息的时变部分。[代数核验](results/simple_res_pool_algebra.json) · [配对结果](results/simple_res_correspondence_summary.csv)

已导出可直接调用的同格双均值模型。输入是 CUDA float32 的 `[batch, 2, 20, 32, 64]` 初始历史。发布入口仅加载原 DiPred 和一个选定修正头。逐帧核验了 400 帧反馈、各窗四次去噪、预测 MSE 与评测表的一致性。[推理入口](simple_res_pool_forecast.py) · [种子 42 重放](results/simple_res_pool_release_480_42.json) · [种子 7 重放](results/simple_res_pool_release_480_7.json)

```python
from error_transfer.simple_res_pool_forecast import Forecast

model = Forecast(seed=42, budget=480)
velocity = model(initial_velocity, horizon=400)
```

## 自主历史训练下的 Simple 与帧间状态 · 2026-12-02

**当前匹配主基线仍是原始 3,042 参数的 Simple 架构。** 给 Simple 和候选相同的自主历史训练机会后，Simple 在两个训练种子上的开发主指标为 0.00037034、0.00037060，较原单窗训练 Simple 降低 3.72%、3.65%，较 No Corrector 降低 1.56%、1.49%。差分监督和有符号递推都未给出可重复的 1% 独立改善。下文数对依次为种子 42、7。[两组逐工况配对](results/simple_res_dynamics_summary.csv) · [原单窗权重的同协议重放](results/simple_res_dynamics_original_simple_0_windows.csv.gz)

| 自主预测方法 | 种子 42，第 21–200 帧 MSE | 种子 7，第 21–200 帧 MSE | 分别较匹配 Simple 的降幅 |
| --- | ---: | ---: | ---: |
| No Corrector | 0.00037621 | 0.00037621 | −1.587%、−1.515% |
| Simple | 0.00037034 | 0.00037060 | 基线 |
| Simple 加相邻残差差分监督 | 0.00037059 | 0.00037066 | −0.069%、−0.016% |
| Proposed，有符号残差记忆 | 0.00036880 | 0.00037071 | +0.414%、−0.030% |
| 同结构重训，仅用当前帧的输入项 | 0.00037079 | 0.00036970 | −0.122%、+0.244% |

### 同一预算下分别重建自主历史

四组均以最近 20 帧历史及当窗 20 帧原生预测为输入。每个种子共享初始化、起点、训练文件、更新数、学习率、展开长度和三次开发选模机会。46 个源文件按 Re 平衡抽样。480 次更新、batch 4，前 60 次训练首窗，此后从自身生成的历史连续展开两窗，允许最多八窗自主预滚。目标由该次实际预测和同一时刻实测速度形成。两组种子的每臂训练去噪样本调用为 35,824、36,768，三次开发选模另有 2,880 次。原 Simple-2000 用于重放历史基线。这次同时变更了训练历史、优化日程和选模指标，原权重到新权重的差距属于整个训练方案。[训练与可恢复检查点入口](simple_res_dynamics.py) · [Simple 训练曲线](results/simple_res_dynamics_simple_42_curve.csv) · [递推训练曲线](results/simple_res_dynamics_recurrent_7_curve.csv)

递推版复用 Simple 的八个隐通道，条件化地估计两个速度分量的保留系数、有符号输入与交叉分量，以及输出系数。每个物理帧更新两分量空间状态，并传入下一窗。用同一网络重新训练即时对照，保留当帧门控并切断前帧状态。模型均为 3,042 参数，一窗一条零噪声轨迹。逐窗核对原生去噪标签 99、66、33、0。双精度并行递推与逐帧递推最大差为 4.45×10⁻¹⁶；第二窗损失对前窗发布值和边界状态的梯度范数分别为 0.0151 和 5.51×10⁻⁷。[数值检查](results/simple_res_dynamics_audit.json) · [自主发布和延迟测量](simple_res_dynamics_score.py)

所有开发比较使用 3 个 Re、12 个文件，每文件起点 0 和 400，单样本自主预测 400 帧。相对即时重训对照，递推的主指标改善 +0.536%、−0.274%。对已训练递推模型只在每窗开始清空状态，相对 Simple 的改善仍为 +0.385%、−0.035%。完整递推在第 1–20 帧改善 +0.187%、+0.006%，第 21–40 帧为 −0.069%、−0.078%，第 161–200 帧为 +0.901%、+0.090%，第 201–400 帧为 +1.160%、−1.210%。种子 42 的主指标收益由 Re 26761 驱动，其余两个 Re 均恶化。两种子均仅有 5/12 个文件优于匹配 Simple。[第一组逐窗轨迹](results/simple_res_dynamics_recurrent_42_windows.csv.gz) · [第二组逐窗轨迹](results/simple_res_dynamics_recurrent_7_windows.csv.gz)

单张 A100、单样本 H200 正式测时，两个种子的 Simple 中位耗时为 64.18、64.01 ms，递推为 73.69、72.92 ms。二者可训练张量均为 12,168 字节。PyTorch 峰值已分配显存分别为 25,555,456 和 25,883,136 字节。递推窗末的两分量状态含 16 KiB 数值；当前切片实现保留了 320 KiB 的整窗底层存储。每臂 480 个开发窗口共 1,920 次去噪调用。[Simple 成本](results/simple_res_dynamics_simple_42_cost.csv) · [递推成本](results/simple_res_dynamics_recurrent_42_cost.csv)

沿各自真实发布轨迹，将第 21–200 帧的物理 MSE 正交分解为三个部分。依次为九窗整体平均误差场的能量、九个窗均值围绕它的变化、各窗内部的速度波动。相对匹配 Simple，递推对三项的改善分别为 +0.388、+0.045、−0.020 个百分点（种子 42）和 −0.100、+0.073、−0.003 个百分点（种子 7）。这次微小但同向的变化出现在窗均值的演化项。另测相邻窗均值变化的预测误差，两组一差一好。暂停该递推和差分监督的调参。[独立重放与逐项分解](results/simple_res_window_changes_summary.csv)

### 在 Simple 自己的历史上重新定位局部信号

使用已训练 Simple 的各自发布，独立拟合一个源数据读出。目标为每窗晚十帧的低阶时空速度误差波动。源拟合和开发评分分别使用 46 和 12 个不同文件。共同可用输入含上一窗末两帧与本窗第 9 到第 10 帧已发布增量、原生与修正后增量之差。读出仅用于机制检验。把中段和下游第 9 到第 10 帧的真实剩余误差增量交给读出，相对共同可用输入，第 21–200 帧全场 MSE 额外下降 4.68%、5.03%；计入共同读出本身的退步，相对原样发布 Simple 的净收益为 3.83%、3.80%。在 Re 26761 上净收益为 4.90%、4.86%，另外两个 Re 的净收益均为负。换为同一文件另一起点的误差、只给出幅值，或用 Simple 的隐特征估计，均未复现这项收益。[种子 42 的区域和信息干预](results/simple_res_local_signal_42_summary.csv) · [种子 7 的区域和信息干预](results/simple_res_local_signal_7_summary.csv)

进一步检验是否仅因相位偏移而错过可用的有符号增量。将当前时间轴向前或向后平移最多六帧。用实测的第 2 至第 7 帧增量选择偏移，预测未参加选择的第 9 到第 10 帧增量，再修正晚段。采用本轨迹时额外改善 0.483%、0.412%，换成同文件另一起点为 0.304%、0.348%。即使直接按第 10 帧目标挑选偏移，本轨迹也只改善 0.985%、0.880%；用完全测得的有符号增量，在该固定读出和单独定标口径下为 5.06%、5.34%。实际用同窗原生预测的早段选择偏移时，两次均约 −0.021%。这些结果限定在所测的平移范围和低阶波动目标，现阶段停止搜索这一整体时间偏移。[已知早段、已知目标及错起点](results/simple_res_timing_42_summary.csv) · [独立训练种子](results/simple_res_timing_7_summary.csv)

从 `Corrector-no-gt` 运行下列命令。训练自动接续上次完整写入的步点。正式三组在各自轨迹上评分，局部增量与时间偏移实验单列为共同历史诊断。

```bash
source env.sh
python -m error_transfer.simple_res_dynamics
python -m error_transfer.simple_res_dynamics_score score
python -m error_transfer.simple_res_dynamics_score summary
python -m error_transfer.simple_res_window_changes
python -m error_transfer.simple_res_local_signal
python -m error_transfer.simple_res_timing
```

## 正式三组对照 · 2026-12-02

**主基线为冻结原 DiPred 加最初的 Simple Res Corrector。** 原始 `SimpleCorrector` 将最近 20 帧历史与同一条 DiPred 轨迹的未来 20 帧沿通道拼接，经三层 3×3×3 卷积（4→8→8→2，SiLU，3,042 个参数）直接输出物理残差。历史和预测都按原 DiPred 的通道统计量标准化，输出乘训练残差的公共 RMS 0.01260445，修正系数固定为 1。其原冻结开发最优为第 2,000 步，权重 SHA-256 以 `d8ff1d3b7df5` 开头；用原开发 24 窗复算 MSE 为 0.000153778544，与归档值相符。[原网络](../../research/corrector_simple_baseline/model.py) · [原训练协议](../../results/corrector_simple_baseline/PROTOCOL.md) · [冻结选择](../../results/corrector_simple_baseline/FROZEN.json)

本次 Proposed 只在原始残差 MSE 上加一项相邻物理帧残差变化的 MSE，系数固定为 0.5。训练目标使用实测速度和同一历史的 DiPred 预测；推理仍用原网络。两组共享第零步参数、46 个训练文件的 822 窗、完整抽样顺序、batch 8、seed 42、2,000 次 AdamW 更新、学习率与梯度裁剪，以及九个开发检查点。两组均按原单窗开发规则选到第 2,000 步。此次训练沿用原 Simple 的实测历史单窗监督。未来检验自主历史训练时需要为两组各自重算历史和标签。[训练与评分代码](simple_res_comparison.py) · [批次、权重及主干校验](results/simple_res_comparison_protocol.json) · [选模曲线](results/simple_res_comparison_curve.csv)

开发集取 3 个 Re 的 12 个文件，每个文件用起点 0、400。每次只提供最初 20 帧实测速度，各组以自身发布的速度连续滚动 400 帧；每窗 batch 1，核对零起始噪声和标签 99、66、33、0。在相同文件和起点配对，先在文件内平均，再等权平均各 Re。下表为物理 MSE。[逐窗与逐帧结果](results/simple_res_comparison_windows.csv.gz) · [逐 Re 汇总](results/simple_res_comparison_summary.csv)

| 预测帧 | No Corrector | Simple Res Corrector | Proposed（相邻帧残差变化监督） | Proposed 相对 Simple 的 MSE 降幅 |
| --- | ---: | ---: | ---: | ---: |
| 1–20 | 0.00020009 | 0.00020017 | 0.00020013 | 0.023% |
| 21–40 | 0.00031346 | 0.00031500 | 0.00031465 | 0.111% |
| **21–200** | **0.00037621** | **0.00038466** | **0.00038423** | **0.110%** |
| 161–200 | 0.00045322 | 0.00046891 | 0.00046836 | 0.117% |
| 201–400 | 0.00059584 | 0.00063089 | 0.00062900 | 0.299% |

第 21–200 帧上，Proposed 比 Simple 在 11/12 个文件改善，Re 6306、7585、26761 的降幅分别为 0.307%、0.245%、0.072%。总改善 0.110 个百分点中，0.092 来自窗均值，0.018 来自窗内波动。同期 No Corrector 的 MSE 比 Simple 低 2.195%。单种子的结果支持小幅相对改善，尚不足以证明有实质性的帧间独立收益。三组各评测 480 窗、执行 1,920 次原生去噪。Simple 和 Proposed 的修正头 GPU 中位耗时均约 0.27 ms，实测 PyTorch 进程峰值分配均为 26,567,168 字节；候选训练循环耗时约 30 秒。[逐时段分解](results/simple_res_comparison_summary.csv) · [成本记录](results/simple_res_comparison_cost.csv)

### 按新主基线重读已有结果

- 历史 32 通道直接监督网络在自己的开发轨迹上，逐帧版 MSE 为 0.00031107，加入帧间交互后为 0.00030913。后者比本次原始 Simple 低约 19.6%；旧实验同时改变容量、可用输入、训练日程和训练展开。能归于同一实验内帧间交互的配对差为 +0.623%，64 通道同样配对为 −0.208%。值得保留的是直接监督网络在闭环中的表现，下一轮可把自主历史训练同时用于 Simple 与 Proposed。[同容量配对](results/full_residual_dev_400_contrasts.csv) · [原自主结果](results/full_residual_dev_400_summary.csv)
- 历史 Strong 自主 MSE 为 0.00029023，单列为额外竞争结果。其共同历史上的中下游真实误差实验仍支持一个具体假设：相邻的两帧包含晚段误差信息。3.86%、3.47% 只适用于当时给入真实误差的诊断；需要在 Simple 自己的轨迹上重新测量信号并检验合法输入能恢复多少。[共同历史实测方向](results/full_residual_local_drivers_s42_summary.csv) · [第二组起点](results/full_residual_local_drivers_s7_summary.csv)

复现正式三组时，从 `Corrector-no-gt` 使用原训练数据及 Simple 的归档开发环境运行。该命令核对原始检查点、初始权重、抽样顺序和归一化，重训候选并评测开发自主轨迹。

```bash
source env.sh
python -m error_transfer.simple_res_comparison
```

## 历史 Strong 作为竞争方法的实验记录 · 2026-12-02

**这一组历史实验使用有序源模态、速度与提前量定标的 Strong 作为对照，其开发第 21–200 帧 MSE 为 0.00029023。** 在此前直接替代强参照的完整残差模型中，32 通道解码特征网络采用时间重采样和初始波动幅度归一化后最低，为 0.00030529，高 5.19%。评测涵盖 12 个开发文件、3 个 Re，每文件两个起点，各模型沿自己的发布轨迹滚动。新模型在 2 个文件领先，三个 Re 的平均误差均高于强参照。训练权重选自固定的四次开发检查，当前数据属于开发结果。[逐工况、首窗与末段](results/full_residual_dev_400_summary.csv) · [匹配训练对照](results/full_residual_dev_400_contrasts.csv)

固定强模型，从它的实际输出上学习可跨窗反传的递推修正。两次训练的开发主指标降低 0.51%、0.34%；同结构切断后窗梯度降低 0.51%、0.58%。本轮最低值为 0.00028856（仅当窗梯度，种子 7）。改善主要来自窗均值，保留跨窗梯度未呈现可重复的独立收益。预留工况尚未用于本轮选择。[完整闭环与记忆重置](results/full_residual_feedback_risk_delayed_42_summary.csv) · [同容量当窗梯度对照](results/full_residual_feedback_risk_local_7_summary.csv)

最近的机制检验发现，离线给出上一窗真正的误差波动，用冻结 DiPred 的历史导数传播，第二窗全场 MSE 可降低 17%–18%，第三、五窗仍有收益。只提供已发布历史训练误差方向估计器后，两组训练种子的自主闭环 MSE 反而增加 0.30%、0.69%。据此把后续问题收窄到单条轨迹的误差状态能否被观测或估计。[实测误差的离线检验](results/full_residual_tangent_state_summary.csv) · [可部署输入的实际闭环](results/full_residual_learned_rollout_summary_42.csv)

进一步将上一窗晚十帧的大尺度误差按实际流向传播，在三个开发 Re 上均优于原位时间外推。离线已知过去误差时，两种源拟合的第 21–200 帧全场 MSE 分别降低 3.66%、3.65%，原位对照为 2.43%、2.45%。直接从真实初始 20 帧反演运动状态再自主发布，只改善 0.090%、0.041%，每窗从自身发布重新估计还略好。默认强模型继续作为参照。训练监督均来自实测速度。[方向对照](results/full_residual_weak_propagation_shared_summary.csv) · [有观测起点的实际闭环](results/full_residual_observed_rotation_closed_summary_42.csv)

最新的源数据检查把有用的误差定位在流场中段和下游。在初始 20 帧后紧邻的十帧，全视野条件模型可以解释 45.54% 的区域速度波动；隔十帧降至 4.34%。在第二窗中将该估计加入强 Corrector 已有的波动方向，两个独立源读出的全场 MSE 均增加约 0.13 个百分点。离线换成实测波形则额外改善 14.89–15.01 个百分点。该结果解释了为什么能预测部分物理运动，却没有得到可部署的剩余误差收益。[源工况上的配对结果](results/full_residual_regional_dynamics_summary.csv)

局部旋转波形的短程可预测性未转化为后窗修正。两个训练种子在留出源 Re 上都能解释约 49% 的紧邻波动，隔十帧约为 12%。只用初始观测时，它给已有方向增加的第 21–200 帧全场收益至多为 0.002 个百分点。另一个实验使用同期实测细尺度速度，其跨频率相位关系能解释部分粗尺度剩余误差；换用同次主干的细尺度预测后，两组起点均恶化。这两项实验均在强模型已经发布的轨迹上评分。[相位传播](results/full_residual_phase_distance_ordered_42_summary.csv) · [跨尺度误差](results/full_residual_frequency_interactions_42_summary.csv)

在同一后窗内，早十帧误差的有符号波动能解释晚十帧误差。用源数据按对晚段误差的贡献选出 16 个早段坐标，在三个留出源 Re 上，离线提供真实坐标使第 21–200 帧全场 MSE 额外降低 5.22%、4.94%。只保留正确符号时为 3.09%、3.21%。只从单轨迹估计这些坐标，神经读出的增益为 +0.010、−0.015 个百分点。当前可部署模型仍使用原强 Corrector。[逐坐标数和逐工况](results/full_residual_predictive_coordinates_s42_summary.csv) · [第二组起点](results/full_residual_predictive_coordinates_s7_summary.csv)

两组源起点均将有用的有符号信号定位在流场中段和下游。固定强模型的轨迹，离线提供窗内第 9 到第 10 帧的真实误差变化，晚十帧的修正可使第 21–200 帧全场 MSE 额外降低 3.86%、3.47%。从模型自己发布的速度估计这个信号后，沿流向传播的两组 MSE 分别增加 0.155%、0.135%。该组结果记录在原强模型的轨迹上。[局部误差对照](results/full_residual_local_drivers_s42_summary.csv) · [传播对照](results/full_residual_defect_transport_s7_summary.csv)

旧试验在 `7d8727d` 封存。该试验通过闭式矩阵求解拟合，没有优化器或持续更新的随机数流。清单保存了五组权重、完整写出的逐窗结果、实际抽到的源起点、独立随机键和代码哈希。新模型使用冻结 DiPred、初始 20 帧和自己发布的历史，直接输出完整两分量、20 帧速度修正。源监督来自真实未来速度。推理入口为 `full_residual.Forecast`。[旧实验状态](results/increment_transition_checkpoint.json) · [完整残差网络](full_residual.py)

首轮在 46 个源文件训练，12 个开发文件（3 个 Re，每文件起点 0 和 400）评测。首个 32 通道时间独立模型在 160、320、480、640 步的第 21–200 帧开发 MSE 依次为 0.00032751、0.00031656、0.00031316、0.00031107。固定 46 个源文件的起点 0 做在线训练曲线监测，源曲线从 0.00030422 降至 0.00029121。两者仍在下降。按原始单轨迹独立滚动，开发主指标的强参照约 0.00029023；该网络 MSE 高 7.18%，其中窗均值误差贡献 6.68 个百分点、窗内波动贡献 0.50 个百分点。`flat` 先用检索得到的背景和分阶段系数修正，再将学习头和背景修正各取一半，其 MSE 比强参照高 3.17%。普通完整监督头未读取这两种参照的权重或输出。[训练曲线](results/full_residual_w32_independent_direct_s42_curve.csv) · [逐工况比较](results/full_residual_dev_400_summary.csv)

用原生去噪器调用钩子核对连续两窗，均为 99、66、33、0。允许输入求导时得到的物理输出与冻结入口逐元素相同，后窗物理损失对前窗发布值的梯度范数约 3.55×10⁻⁴。改变第八个未来帧的主干输出后，时间独立版对其余帧的修正变化为零，具有时间交互的同宽网络有非零响应。训练先滚到本次自主历史，在该处重算输入与标签，再对后续连续窗口反传。每次训练保存模型、优化器、学习率、CPU/CUDA 与抽样器随机状态，按固定的四次开发检查选择发布权重。[数值核验](results/full_residual_audit.json) · [训练入口](full_residual_train.py)

```bash
source env.sh
python -m error_transfer.full_residual_train --width 32 --interaction independent
python -m error_transfer.full_residual_audit
python -m error_transfer.full_residual_score score --arms native flat corrected 32-independent-direct-42
python -m error_transfer.full_residual_score summary
```

### 容量、物理帧交互与辅助分解

在相同的 640 次参数更新、相同源起点和相同的实际主干预算下，32 通道逐帧版／交互版第 21–200 帧 MSE 分别为 0.00031107／0.00030913，64 通道为 0.00030724／0.00030788。逐帧版使用当前未来帧和共同的初始／历史场，交互版额外混合相邻未来帧。两个宽度中，加入物理帧交互的效果方向不同。64 通道逐帧版有 244,132 个参数，相对旧强参照 MSE 高 5.86%，其中 5.59 个百分点来自窗均值差距。第 1–20 帧与 161–200 帧分别高 1.82%、6.10%。主实验使用相同参数布局，逐帧版的部分线性通道变换可合并；这些数据不足以把微小差异归因到帧序。[独立 H400 闭环和逐工况分解](results/full_residual_dev_400_summary.csv)

32 通道交互网络使用同一个双读出，分别训练总残差监督与辅助分解。两者开发 MSE 为 0.00030913／0.00030935。开发集在发布完整轨迹后核对分解标签，额外使用 864 次离线样本级去噪器调用，恒等式最大误差为 2.98×10⁻⁸。辅助版的模型误差、历史误差及它们的二倍内积分别为 2.052×10⁻⁴、1.466×10⁻⁴、−3.472×10⁻⁵，预测两项的二倍内积却为 +3.194×10⁻⁶。两项真实误差存在抵消，分开监督后总场精度没有提高。停止扩展该损失。[分解核验](results/full_residual_split_diagnostic.json) · [训练计算和源标签缓存](results/full_residual_training_cost.csv)

### 位移能解释的误差与合法输入能预测的位移

选取第 21–40、81–100、161–180 帧，使用 4×8 空间网格及五个时间结点拟合两分量共享位移，每方向不超过两个格点。每窗只在偶数物理帧的一半格点拟合，用奇数帧的另一半格点评价。边缘使用就近边界值，另外测量去掉两格边缘的内部区域。对照包括固定整窗位移、等参数粗网格加法、幅值拟合及同一位移正反方向平均。真值只用于此处的可表达性实验，不向部署网络提供拟合结果。

开发集的裸 DiPred、32 通道完整加法模型及强 Corrector，在留出点上的位移拟合分别降低自身 MSE 40.80%、38.56%、36.97%。对强 Corrector，正反插值平均与正向位移相差 36.42 个百分点；去边缘后正向改善 38.06%。这说明这些速度场容许明显的有向位移修正，能否从发布前信息估计它仍需单独检验。当前环境的 CUDA 网格采样梯度未通过有限差分，最终数字使用显式像素双线性权重重新计算。零位移恒等、已知 +1 格位移以及 CPU/CUDA 双精度梯度均通过独立核验。[受限位移逐工况数据](results/full_deformation_oracle_summary.csv) · [数值核验](results/full_deformation_gradient.json)

独立部署网络接收初始、历史和当窗原始主干输出，以实测未来速度端到端训练位移、幅值与完整数值补偿。32 通道模型开发主指标为 0.00030827，旧强参照为 0.00029023。同历史冻结权重后，清空位移、正反平均、固定整窗位移的当前窗 MSE 分别为 0.00030834、0.00030832、0.00030830。推理估计的位移均方根为 0.063 格，其中随帧变化的部分为 0.016 格；强参照的真值拟合位移均方根为 1.46 格。尚无稳定的帧间形变贡献。[位移的同历史干预](results/full_residual_warp_same_history_s42.csv.gz)

64 通道逐帧模型在两个固定源片段上继续训练 240 步后，这两个片段的第 21–200 帧 MSE 下降 31.83%，其中窗内波动误差下降 19.40%。换成同文件、相隔 400 帧的两个起点，MSE 上升 12.63%。这一小样本检查证明容量足以进一步拟合这两个片段，也直接显示拟合改善未迁移到另一时间段。[固定起点拟合检查](results/full_residual_two_episode_fit.csv)

```bash
source env.sh
for width in 32 64; do
    for kind in independent temporal; do
        python -m error_transfer.full_residual_train --width "$width" --interaction "$kind"
    done
done
python -m error_transfer.full_residual_train --width 32 --interaction temporal --objective split
python -m error_transfer.full_residual_decomposition
python -m error_transfer.field_warp_audit
python -m error_transfer.full_residual_deformation --role source
python -m error_transfer.full_residual_deformation --role dev --arms native 32-independent-direct-42 corrected
python -m error_transfer.full_residual_deformation --summary
python -m error_transfer.full_residual_train --width 32 --interaction temporal --objective warp
python -m error_transfer.full_residual_score score --arms 64-independent-direct-42 32-temporal-direct-42 64-temporal-direct-42 32-temporal-split-42 32-temporal-warp-42 32-temporal-warp-42@clear 32-temporal-warp-42@symmetric 32-temporal-warp-42@static 32-temporal-warp-42@reverse
python -m error_transfer.full_residual_warp_effect
python -m error_transfer.full_residual_fit_check
python -m error_transfer.full_residual_score summary
python -m error_transfer.full_residual_checkpoints
```

### 独立重复、展开长度与运行成本

64 通道逐帧模型第二次独立训练（种子 7）的主指标为 0.00031143，比分组等权的强参照高 7.31%，第一次高 5.86%。在种子 42 的相同更新次数下，把最多 1 窗的反传逐步增加至 3 窗，主指标相对单窗版改善 2.49%。两者的样本级训练去噪调用分别是 57,220 与 67,420。把整个学习率和展开日程按比例延长至 1,600 步，误差反而比 640 步版本高 5.45%。这项对照同时改变了在各训练阶段停留的时间，不能据此单独归因学习率或过拟合。[配对对照](results/full_residual_dev_400_contrasts.csv) · [源训练成本](results/full_residual_training_cost.csv)

单样本 A100 上连续 200 帧的统一计时，裸 DiPred／64 通道完整逐帧网络／冻结强参照的端到端中位延迟为 59.1／78.1／94.9 毫秒，峰值已分配显存为 20.65／47.56／59.18 MiB。64 通道读出有 244,132 个可训练参数，部署权重文件为 985,452 字节。部署入口实际只加载原始 DiPred 和该读出，十窗内逐次核对了 40 次去噪器输入与自己的上一窗发布值。训练的模型、优化器、学习率和随机状态按每 40 步原子保存。命令行输入可采用 float32 的单个或批量初始速度场。[实测成本](results/full_residual_cost.json) · [发布依赖与反馈核验](results/full_residual_release.json)

形变先行版前 160 步只训练位移，之后开放幅值和完整数值补偿。主指标 0.00030829，联合训练为 0.00030827。位移的均方根增至 0.084 格，时间变化部分为 0.020 格。固定权重把每窗位移改为其 20 帧平均值，闭环主指标仍略好于逐帧位移。该位移编码尚未提供独立帧间收益。全域空间对照将初始、上一窗、当窗主干的空间块送入共享注意力模块，结果比强参照高 6.48%。扩大空间可见范围同样未弥补完整模型的差距。保留原强参照作为默认，继续按主指标判断。[形变先行的同历史检查](results/full_residual_warpfirst_same_history_s42.csv.gz) · [分工况结果](results/full_residual_dev_400_summary.csv)

```bash
source env.sh
python -m error_transfer.full_residual_train --width 64 --interaction independent --seed 7
python -m error_transfer.full_residual_train --width 64 --interaction independent --max-unroll 1 --variant one
python -m error_transfer.full_residual_train --width 64 --interaction independent --steps 1600 --validate 400 --variant long
python -m error_transfer.full_residual_train --width 32 --interaction temporal --objective warpfirst
python -m error_transfer.full_residual_train --width 32 --interaction temporal --architecture patch
python -m error_transfer.full_residual_score score --arms 64-independent-direct-7 64-independent-direct-42-one 64-independent-direct-42-long 32-temporal-warpfirst-42 32-temporal-warpfirst-42@clear 32-temporal-warpfirst-42@static 32-temporal-direct-42-patch
python -m error_transfer.full_residual_warp_effect --objective warpfirst
python -m error_transfer.full_residual_release
python -m error_transfer.full_residual_score summary
python -m error_transfer.full_residual --width 64 --interaction independent --horizon 200 prefix.npy forecast.npy
```

### 单次去噪解码特征、完整残差与直接预测未来

两组相同的 77,588 参数读出使用相同源轨迹和选模日程。实验组取最后一次原生去噪输出头之前的 48 张空间特征图，对照组从已发布速度和合法历史构造 48 张空间图。解码版只比速度图版降低 0.123% 的主指标，在三个开发 Re 中两组改善、一组恶化。相对旧强参照，解码版三个 Re 的 MSE 分别高 18.57%、13.79%、3.57%；第 161–200 和 201–400 帧分别高 6.44%、5.89%。其相对强参照的总差距 5.58 个百分点中，5.56 个百分点来自窗口均值，窗内波动约占 0.03 个百分点。其他完整网络同样沿自己的历史发布。零噪声实际运行再次核对每窗四次原生去噪，模型和对照训练均只用实测来源。A100 单例 H200，解码读出／速度图读出／强参照中位延迟为 78.9／79.3／98.7 毫秒，解码读出峰值已分配显存 33.3 MiB、附加权重文件 320,567 字节。分次计时有运行波动。[补充计时](results/full_residual_cost_inputs.json) · [解码模型实际加载与反馈](results/full_residual_release_decoder.json) · [相同采样与容量核验](results/full_residual_audit.json)

另一个算子只在初始实测的 20 帧内估计每个流场局部的多提前量增量关系，用它与后续实际主干场的差作为新特征，完整输出保持可学习，主指标为 0.00030961。为检验神经网络是否只是另训预测器，还在 64 通道、相同更新数和采样预算下重新训练直接未来场对照。直接预测未来时，能看见本次主干的 MSE 为 0.00031528；用自己上一窗替代主干输入为 0.00033295。前者相对后者改善 5.31%。相同宽度下，按主干的完整残差输出仍优于直接未来场输出。直接预测模型只作为对照，全部正式结果保持冻结原 DiPred 和自主反馈。[分段比较](results/full_residual_dev_400_contrasts.csv) · [局部初始关系](full_residual_support.py)

最后用相互不重叠的同源起点筛选新的训练方向。对冻结解码网络的自主剩余误差，在 31 个源文件拟合有符号缩放，在另 15 个源文件检验，将同文件另一时段的真实剩余误差用于离线方向诊断。两个时段都未向发布路径提供真实误差。三个源 Re 只对缩放系数留出，完整网络此前在全部源文件训练过。迁移另一时段的窗均值时直接改善 0.128%，迁移窗内同序波形则使 MSE 增加 0.132%。两个时段共享文件身份仍不足以对齐动态误差，未据此训练跨窗记忆。[源内判别记录](results/full_residual_origin_probe.csv.gz)

```bash
source env.sh
for architecture in support issued decoder; do
    python -m error_transfer.full_residual_train --width 32 --interaction temporal --architecture "$architecture"
    python -m error_transfer.full_residual_score score --arms "32-temporal-direct-42-$architecture"
done
for objective in future blindfuture; do
    python -m error_transfer.full_residual_train --width 64 --interaction independent --objective "$objective"
    python -m error_transfer.full_residual_score score --arms "64-independent-$objective-42"
done
python -m error_transfer.full_residual_origin_probe
python -m error_transfer.full_residual_release --width 32 --interaction temporal --variant decoder
python -m error_transfer.full_residual_score summary
python -m error_transfer.full_residual --width 32 --interaction temporal --variant decoder --horizon 200 prefix.npy forecast.npy
```

### 能否在发布前判断局部位移的正负

冻结上述按物理 MSE 训练的解码网络，把它从第 21 帧起的每个发布窗口切成 5 帧 × 8 × 8 格的小块。每块允许保持原位、沿两个坐标轴向任一侧移动一格，共五个动作。用实测速度计算动作的实际 MSE。两个同容量读出分别基于当窗匹配量、增加初始与上一窗的匹配量，学习各动作相对保持原位的有符号收益。两次拟合都用 31 个源文件，留出另外 15 个文件、3 个 Re 检验读出，更换源起点与拟合种子。冻结的解码网络曾在全部 46 个源文件训练。结果衡量相同已发布历史上的一步动作。[源内逐工况对照](results/full_shift_choice_source_summary.csv) · [读出与取样](full_residual_shift_choice.py)

| 相对保持原位的 MSE 降低 | 种子 42 | 种子 7 |
| --- | ---: | ---: |
| 离线使用实测速度逐块择优 | +22.00% | +21.85% |
| 只按当窗信息选动作 | −20.39% | −3.07% |
| 加入初始与上一窗选动作 | −8.52% | −4.49% |

历史版允许选择保持原位，实际在 50.1% 和 70.4% 的小块移动；按每个已发布窗统计，在被移动的小块上选中方向优于反向的比例平均为 51.8% 和 50.8%。与同轴正反平均比较，有方向的选择仍落后。当前匹配特征不足以在新源工况选出降低 MSE 的位移，至此暂停这一读出。

### 训练时的幅值权重与物理误差

在 46 个源文件各取四个均匀间隔的起点，仅测初始 20 帧波动。按文件内、同 Re 内平均后，波动功率最小和最大 Re 相差 11.58 倍。保持 32 通道解码网络、种子 42、数据抽样、640 步更新及渐增闭环展开相同，仅将每例训练 MSE 除以初始波动方差（波动均方根下限 0.005）。开发选模和最终评分继续用三个 Re 等权的物理速度 MSE。[源前缀测量](results/full_residual_prefix_scales.csv) · [训练曲线](results/full_residual_w32_temporal_direct_s42_decoderunits_curve.csv)

归一化后主指标从 0.00030643 降到 0.00030535，相对改善 0.354%。窗均值贡献 +0.660 个百分点，窗内波动贡献 −0.306 个百分点。与原强 Corrector 相比，首窗、第 161–200 帧和第 201–400 帧的 MSE 分别高 2.99%、5.29%、5.43%。主指标在 Re 6306、7585、26761 上分别高 18.23%、10.69%、3.50%。据此结束归一化对照。A100 上单例 200 帧中位耗时，新模型 77.1 毫秒，强参照 97.0 毫秒，裸 DiPred 60.1 毫秒。新模型增加 77,588 个参数，部署权重 320,820 字节，实测总峰值已分配显存 33.3 MiB。实际运行只加载原 DiPred 与这一读出，10 个窗口逐次核对自主历史和全部 40 次去噪器输入。[部署核验](results/full_residual_release_decoderunits.json) · [同机计时](results/full_residual_cost_prefixunits.json) · [训练成本与权重哈希](results/full_residual_training_cost.csv)

下一项判别可以固定物理目标时段，改变最后一段真实历史到目标的距离，在源文件上分别测第二窗与更晚窗口的有符号误差。每次从自己的 20 帧前缀独立起跑，用同源、配对的未来段区分初始状态已缺少可辨信息和自主发布过程中逐窗丢失信息。这项诊断不向部署模型提供额外观测。当前跨窗记忆的独立收益仍待检验。

```bash
source env.sh
python -m error_transfer.full_residual_shift_choice --seed 42
python -m error_transfer.full_residual_shift_choice --seed 7
python -m error_transfer.full_residual_source_summary
python -m error_transfer.full_residual_train --width 32 --interaction temporal --architecture decoder --loss-units prefix
python -m error_transfer.full_residual_score score --arms 32-temporal-direct-42-decoderunits
python -m error_transfer.full_residual_score summary
python -m error_transfer.full_residual_checkpoints
python -m error_transfer.full_residual_release --width 32 --interaction temporal --variant decoderunits
python -m error_transfer.full_residual_score cost --arms 32-temporal-direct-42-decoderunits corrected native --cost-suffix prefixunits
```

### 固定同一物理目标，改变最后实测历史的距离

在 46 个源文件、10 个 Re 上选择 184 个真实目标窗口。针对每个目标，分别从第一、二、三、五和十窗所需的 20 帧实测前缀独立启动，每条轨迹只反馈自己的发布。所有年龄比较同一实测速度场。在源文件运行旧强参照时，其检索排除本条记录所属的整组，按实际使用的供体索引核验。完整神经网络曾在这 46 个文件训练。每个性能比例都先平均本文件起点、再平均同 Re 文件、最后等权平均 Re 的误差或功率后计算。[源配对实验](full_residual_matched_age.py) · [逐目标结果](results/full_residual_matched_age_source.csv.gz)

下表给出三个模型在未来窗口中预测有符号波动相对零波动降低的 MSE 百分比。每个预测和目标先各自减去该窗时间均值。相同目标另从临近时刻独立启动所得到的优势只用于定位信息随提前量的变化。[逐工况结果与反序对照](results/full_residual_matched_age_summary.csv)

| 目标位于第几窗 | 1 | 2 | 3 | 5 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 裸 DiPred | 40.53% | 7.41% | −5.61% | −3.40% | −3.97% |
| 现有强 Corrector | 41.58% | 9.83% | −1.08% | −0.15% | −0.37% |
| 按前缀幅值归一化的完整网络 | 40.26% | 8.40% | −1.42% | −1.26% | −0.87% |

第二窗强参照的波动在 10 个源 Re 均有正收益，第三窗有 6 个，第五窗有 1 个。把同一文件中两个完整 220 帧片段的目标窗均值相减，可消去该文件的固定空间均值。在 160 个相互配对的非重叠片段对上，强参照对窗均值之差的预测与实测的相关系数依次为 0.642、0.252、0.150、−0.075、0.038。第二窗虽然仍有有符号信息，强参照相比始终预测两起点均值相同仅改善 1.83%，完整网络则恶化 10.35%。第五窗强参照恶化 18.98%，完整网络恶化 27.44%。这些数字衡量已有模型保留下来的信号。第二窗值得检验相位相关的损失；第五窗以后沿用上一窗状态需要新的实验证据。[同文件时段差异](results/full_residual_origin_contrasts_summary.csv) · [原始配对](results/full_residual_origin_contrasts_source.csv.gz)

重新从原始源文件运行完整脚本后，2,760 条同目标预测的逐例 MSE 与已发布数值的最大绝对差为 5.83×10⁻¹⁰。四表所有工况的波动与均值差技能分数重跑差异均小于 0.000051 个百分点。逐行标识和目标窗口一致。[重跑逐列差异](results/full_residual_matched_age_replay.json)

```bash
source env.sh
python -m error_transfer.full_residual_matched_age
```

### 在每个物理帧更新完整残差的空间状态

为检验第二窗的有符号波动能否由因果递推改善，在每个空间位置学习成对隐通道的衰减、旋转与新输入。每个 20 帧窗口从其合法历史编码初始化，带状态版在相邻物理帧之间传递更新值，独立版在每帧重新使用同一历史编码。两者共享原生解码图和完整速度读出，均从头用实测速度监督。独立版同样训练旋转与衰减参数。显式逐帧求解与并行计算的双精度最大输出差为 8.89×10⁻¹⁶，梯度差为 7.58×10⁻¹⁸。干预第八帧只在递推版影响后续帧，两组对先前帧均无影响。[递推实现](full_residual_recurrence.py) · [数值和因果核验](results/full_residual_recurrence_audit.json)

在相同 640 步和 98,196 个参数下，带状态版／独立版的开发主指标分别为 0.00031353／0.00030612。带状态版比独立版高 2.42%，其中 2.10 个百分点来自窗均值，0.31 个百分点来自窗内波动。与强参照相比，带状态版主指标高 8.03%，第二窗高 10.19%，第 161–200 帧高 9.16%，第 201–400 帧高 8.17%。两组均在第 640 步取得本轮最低开发主指标。A100 单例预测 200 帧分别耗时 85.6／79.9 毫秒，实测峰值已分配显存均为 33.4 MiB，主干均调用 40 次。没有将该状态延长到下一窗口。[配对结果](results/full_residual_dev_400_contrasts.csv) · [推理计时](results/full_residual_cost_recurrence.json) · [部署输入与权重](results/full_residual_release_recurrenceunits.json)

```bash
source env.sh
python -m error_transfer.full_residual_recurrence_audit
for interaction in temporal independent; do
    python -m error_transfer.full_residual_train --architecture recurrence --loss-units prefix --interaction "$interaction"
    python -m error_transfer.full_residual_score score --arms "32-$interaction-direct-42-recurrenceunits"
done
python -m error_transfer.full_residual_score summary
python -m error_transfer.full_residual_checkpoints
python -m error_transfer.full_residual_score cost --arms 32-temporal-direct-42-recurrenceunits 32-independent-direct-42-recurrenceunits corrected --cost-suffix recurrence
python -m error_transfer.full_residual_release --width 32 --interaction temporal --variant recurrenceunits
```

### 监督实测前缀平移五帧引起的未来速度变化

每次随机抽取两个源文件样本，每个样本都配一个晚五帧开始的观测前缀。两条预测各自从 20 帧实测速度出发，用自己的 DiPred 轨迹预测各自时段的真实速度。令同一提前量上两条发布误差为 e₁、e₂，取 m = (e₁ + e₂)/2、d = (e₂ − e₁)/2。两个模型使用相同的配对尺度、每批四条轨迹和闭环展开。对照损失为 ‖m‖² + ‖d‖²，在同一对的共同尺度下等于两条轨迹各自物理场 MSE 的平均值。实验损失为 0.5‖m‖² + 1.5‖d‖²，提高对真实目标变化的权重。两条预测均从这一直接监督得到梯度。部署仍只需一个前缀。[配对抽样与监督](full_residual_phase_pairs.py) · [训练入口](full_residual_train.py)

开发主指标由 0.00030906 降到 0.00030757，相对同配对普通监督改善 0.482%。窗均值贡献 0.474 个百分点，窗内波动贡献 0.007 个百分点。三个开发 Re 依次变化 −0.673%、−0.085%、+0.660%（正为改善），12 个文件中有 6 个改善。加权版相对强参照的主指标仍高 5.97%，首窗、第二窗、第 161–200 帧与第 201–400 帧分别高 2.22%、8.86%、6.12% 与 6.32%。源训练中的两个模型起点与主干预算相同。[开发自主闭环](results/full_residual_dev_400_contrasts.csv) · [分段及逐工况结果](results/full_residual_dev_400_summary.csv)

直接核对相隔五帧的起点能否诱导正确的预测变化。开发首窗相对始终预测零变化，普通监督／变化加权的速度差 MSE 改善 19.81%／20.85%。到第二窗，同一指标为 −1.99%／−2.27%；第 21–200 帧为 −2.00%／−1.57%，预测变化与真实变化的相关为 0.0159／0.0153，旧强参照为 0.0202。单独比较窗内波动，普通监督／变化加权在第 21–200 帧分别为 +0.050%／−0.014%。这次加权减小了窗均值变化的误差，后窗动态方向没有改善。停止调整这一损失。上述比较只改变真实起点，发布时没有读到另一条轨迹。在三个开发配对上，单独反转另一条输入前缀，固定成员的 200 帧输出逐元素不变。核对了 640 步的学习率、展开及 2,560 个源起点，两个训练的最终抽样器状态完全相同。[实测变化的源及开发对照](results/full_residual_phase_response_summary.csv) · [输入独立性](results/full_residual_phase_partner_audit.json) · [抽样与损失核验](results/full_residual_phase_pair_audit.json)

两组各用 55,136 次样本级优化去噪调用和 11,200 次选模去噪调用。变化加权版为 77,588 个附加参数，部署权重 322,745 字节。A100 单例 H200 的中位耗时为 82.0 毫秒，同次计时强参照为 103.3 毫秒，变化加权版峰值已分配显存为 33.3 MiB。10 个窗口和全部 40 次去噪调用均核对自己的反馈历史。[实测成本](results/full_residual_cost_phasepairs.json) · [部署核验](results/full_residual_release_decoderphasechangeprefix.json)

第二窗内的有符号波动和对真实起点平移五帧的响应是两个不同预测量。先前源实验在前者看到可重复的信号，变化监督在后者的开发检验失败。下一项源内判别聚焦同一条自主轨迹的第二窗，检验当前主干场的有序速度增量在不同空间尺度上与强 Corrector 的剩余波动误差是否同向。只在部分源 Re 学习方向，其他源 Re 比较同输入的逆序对照和强参照。出现可迁移的直接误差改善后，再选择端到端网络的空间传播方式。

```bash
source env.sh
for supervision in absolute change; do
    python -m error_transfer.full_residual_train --architecture decoder --interaction temporal --loss-units prefix --phase-pairs "$supervision" --batch 4
    python -m error_transfer.full_residual_score score --arms "32-temporal-direct-42-decoderphase${supervision}prefix"
done
python -m error_transfer.full_residual_score summary
python -m error_transfer.full_residual_checkpoints
python -m error_transfer.full_residual_score cost --arms 32-temporal-direct-42-decoderphasechangeprefix 32-temporal-direct-42-decoderphaseabsoluteprefix corrected --cost-suffix phasepairs
python -m error_transfer.full_residual_release --width 32 --interaction temporal --variant decoderphasechangeprefix
python -m error_transfer.full_residual_phase_response
```

### 主干有序增量能否解释第二窗的剩余波动

在已使用的 46 个源文件、10 个 Re 上，每个源起点种子抽 184 条轨迹。强参照逐窗反馈自己的发布，检索排除当条记录所属组，钩子核对每窗原生去噪时间标签为 99、66、33、0。在第一、二、三、五窗，对真实速度减去该窗强预测后的残差做诊断。先逐像素去掉窗时间均值，再作三项正交空间分解（4×4 块均值、2×2 到 4×4 的细节、原网格到 2×2 的细节）。每次留出两个源 Re，在其余八个 Re 拟合读出，使全部十个 Re 各被留出一次。[采样与拟合](full_residual_ordered_bands.py) · [逐文件逐起点](results/full_residual_ordered_bands_source.csv.gz)

有序读出在本帧的原始及修正速度波动上，加入同一原始轨迹中前后 1、4 帧的速度增量，以及前一帧增量在左右两格的位置。反序版逐特征反转新增量的物理帧顺序后重训，保留每项的能量和原始两种速度；另训练只使用当前速度波动的版本。第二窗相对强参照的全场 MSE 降低百分比如下。每个种子是同一批文件的另一组源起点。[不同空间尺度与逐 Re](results/full_residual_ordered_bands_summary.csv)

| 源起点种子 | 当前速度 | 增量反序 | 增量有序 | 有序在十个 Re 中改善数 |
| --- | ---: | ---: | ---: | ---: |
| 42 | −0.066% | −0.076% | −0.046% | 6 |
| 7 | −0.170% | −0.073% | +0.399% | 6 |

有序读出与第二窗实测剩余波动的余弦分别为 0.033、0.083，均高于反序的 0.005、0.016。总 MSE 的变化主要集中在 4×4 粗尺度，第三与第五窗的有序读出在两个种子下均增加 MSE。这是固定历史上的直接效应，结果不足以扩展这组局部增量算子。

### 不同流速下的有符号时间关系

源训练 Re 范围为 8863–25482，三个既有开发 Re 为 6306、7585、26761。用相同迎角、不同源 Re 的两条测量记录做跨流速判别，从捐献文件的一半估计时空相关，用另一文件的另一半检验。用各半段的平面速度均方根之比换算时滞，在名义速率 0.75／1.25 的配对中，方向性空间相关（上游与下游之差）的预测 MSE 分别降低 51.58%／66.08%。迎角和半段速度只参与这项源机制检验。[源时空相关](results/full_residual_rate_law_summary.csv) · [配对与时滞计算](full_residual_rate_law.py)

另用源捐献记录的实测速度拟合从初始 20 帧到三个未来窗口的时空线性映射，在另一个 Re 的真实前缀上预测四个五帧段、4×4 空间块的有符号波动。第二窗中，时间换算将预测与真值的相关从 −0.047 提高到 0.160（0.75），从 −0.036 提高到 0.095（1.25）。原幅值映射的 MSE 仍高于零波动预测。仅在其他源工况定标一个标量，并同时排除留出 Re 作为定标样本的捐献者，第二窗的波动 MSE 相对零分别改善 2.52%／0.79%，固定时滞为 0.10%／0.07%。该指标衡量源工况间可迁移的动态，分母是五帧粗尺度波动能量。独立于强 Corrector 的贡献需在其实际剩余误差上另测。[实测速度迁移](full_residual_rate_transfer.py) · [分窗、逐 Re 与定标对照](results/full_residual_rate_transfer_summary.csv)

```bash
source env.sh
python -m error_transfer.full_residual_ordered_bands
python -m error_transfer.full_residual_rate_law
python -m error_transfer.full_residual_rate_transfer
```

### 用实测序列的时间尺度训练完整 Corrector

三组完整残差网络共享 77,588 个参数的架构、种子 42、同一次 DiPred 解码特征、相同的 3,200 个源起点抽样和 640 次更新。每次抽样的速率、滚到第几窗开始监督、反传的窗数均可从训练状态回放。原速率对照直接读取原始记录。时间重采样组把连续 15、20 或 25 个实测速度场按时间区间重叠量平均为 20 帧，相邻窗口使用互不重叠的观测。时间与速度联动组再将速度幅值乘以对应速率。三组均直接用各自的实测目标序列监督，开发评测全部使用原始 0.02 秒间隔。[抽样与时间边界核验](results/full_residual_rate_audit.json) · [逐次训练与检查点成本](results/full_residual_training_cost.csv)

| 自主滚动方法 | 第 21–200 帧 MSE，Re 等权 | 相对强参照的 MSE 增幅 |
| --- | ---: | ---: |
| 当前强 Corrector | 0.00029023 | 基准 |
| 原速率匹配对照 | 0.00030602 | 5.44% |
| 仅时间重采样 | 0.00030529 | 5.19% |
| 时间与速度联动 | 0.00030683 | 5.72% |

仅时间重采样比原速率对照降低 0.241% 的 MSE，联动组比原速率对照增加 0.262%。仅时间重采样在 12 个开发文件中有 2 个优于强参照，按 Re 分别比强参照高 15.47%、5.48%、4.29%（6306、7585、26761）。该模型首窗、第二窗、161–200 帧与 201–400 帧分别高 4.49%、7.12%、6.51%、6.20%。第 21–200 帧内，窗均值误差使差距增加 5.359 个百分点，窗内波动使差距减少 0.171 个百分点。两者来自各模型自己的历史。[逐工况滚动结果](results/full_residual_dev_400_summary.csv) · [同训练预算对照](results/full_residual_dev_400_contrasts.csv)

单张 A100、单样本预测 200 帧，仅时间重采样模型端到端中位耗时 77.7 毫秒，强参照为 96.3 毫秒，峰值已分配显存分别为 33.34 和 59.18 MiB。前者加载原 DiPred 和 321,326 字节的修正器权重，核对了十窗全部 40 次去噪调用和自己的发布反馈。三组各有 65,900 次训练去噪样本调用与 11,200 次选模验证调用，额外标签调用为零。[同机计时](results/full_residual_cost_ratetiming.json) · [部署输入与加载权重](results/full_residual_release_decoderratetimingprefix.json)

### 第二窗的物理时间关系能解释多少剩余误差

固定强参照的自主历史，在源记录的每个时间半段抽三个初始窗口，两个种子各 276 条轨迹。用其他 Re、同迎角的记录拟合从初始波动到未来三个窗的速度映射，再在留出 Re 上检验它和强参照已发布波动的线性组合，拟合组合系数时排除留出 Re 充当目标或捐献方。在第二窗，速率 0.75／1.25 下相对强参照的全场 MSE 降低量分别为 −0.024%／−0.180%（种子 42）和 +0.007%／−0.046%（种子 7）。跨流速的规律帮助预测实测速度波动，但在强参照的剩余误差上效果接近零。[源工况逐轨迹对照](results/full_residual_rate_remainder_source.csv.gz) · [分窗汇总](results/full_residual_rate_remainder_summary.csv)

在全部 24 条开发轨迹上，另将强参照和三个独立训练的网络放在完全相同的已发布历史上，共用同一次原 DiPred 输出和解码特征。保留强参照的窗均值，把候选网络给出的窗内速度变化分解为沿强预测波形的幅值变化和与之正交的有符号方向。两项按轨迹、按速度分量正交，单位幅值下可直接相加。只在 184 条源轨迹上按阶段定标，再把系数原样用于开发。[同历史计算](full_residual_shared_wave.py) · [分解与反序对照](results/full_residual_shared_wave_summary.csv)

| 仅时间重采样网络对强参照的独立 MSE 降低 | 第二窗，源定标 | 第 21–200 帧，源定标 | 第 21–200 帧，单位幅值 |
| --- | ---: | ---: | ---: |
| 整体替换窗内波动 | +0.319% | −0.023% | −0.481% |
| 仅沿已有波形调整幅值 | +0.314% | +0.102% | +0.121% |
| 仅增添正交方向 | +0.093% | −0.006% | −0.602% |
| 正交方向按物理帧反序 | +0.036% | +0.008% | −0.570% |

表中各行单独使用源数据定标，其定标后收益不能相加。第二窗的局部改善尚未延伸至后续窗口。另一项诊断用粗尺度速度与细节速度在前后 1、4 帧的乘积构造通量梯度，比较时间对称、有序、反序和原线性对照。两个源起点种子的第二窗全场结果，有序组为 −0.078%、+0.339%，线性对照为 −0.046%、+0.399%，反序组为 −0.072%、+0.353%。暂停这一组通量特征和时间缩放消融。[通量读出](full_residual_cross_scale.py) · [逐尺度结果](results/full_residual_cross_scale_summary.csv)

### 初始流场能否提供可识别的条件

46 个源文件各取四段真实前缀，留出整组 Re，用初始 20 帧速度的归一化空间均值和波动预测迎角。按文件、Re 依次等权，绝对误差为 0.61°，训练均值对照为 5.87°。再固定捐献文件的 Re，比较相同迎角、相差 5° 和相差至少 10° 的动力学映射，只保留三类捐献方皆有的目标样本。第二窗实测粗尺度波动对同迎角映射的相关为 0.149／0.095（速率 0.75／1.25），相差 5° 时为 0.017／−0.012，相差至少 10° 时接近零。相同迎角组按原幅值发布时仍使第二窗粗尺度波动 MSE 比预测零波动高 2.76%／4.10%。这组物理现象支持下一次直接检验初始流态能否区分强参照后续误差的方向，尚不足以训练跨窗记忆或启用预留工况。[初始角度估计](results/full_residual_flow_state_prefix.csv) · [控制捐献 Re 的波动对照](results/full_residual_flow_state_summary.csv)

```bash
source env.sh
for mode in matched coupled timing; do
    python -m error_transfer.full_residual_train --architecture decoder --interaction temporal --loss-units prefix --rate-mode "$mode"
    python -m error_transfer.full_residual_score score --arms "32-temporal-direct-42-decoderrate${mode}prefix"
done
python -m error_transfer.full_residual_score summary
python -m error_transfer.full_residual_checkpoints
python -m error_transfer.full_residual_rate_audit
python -m error_transfer.full_residual_score cost --arms 32-temporal-direct-42-decoderratetimingprefix 32-temporal-direct-42-decoderratematchedprefix corrected --cost-suffix ratetiming
python -m error_transfer.full_residual_release --width 32 --interaction temporal --variant decoderratetimingprefix
python -m error_transfer.full_residual_rate_remainder
python -m error_transfer.full_residual_shared_wave
python -m error_transfer.full_residual_cross_scale
python -m error_transfer.full_residual_flow_state_probe
```

### 直接用初始流态调节强参照的误差方向

重新采集两个种子各 184 条强参照自主轨迹。在每个留出两个 Re 的折内，仅用其余八个 Re 的实测初始 20 帧拟合连续迎角，再让每个空间尺度的有序速度增量系数随该估计线性变化。对照包括所有样本共用系数、同一 Re 内打乱文件间的迎角估计、直接给出真实迎角，以及将增量按物理帧反序后重训。打乱只用于机制对照，保留每个 Re 的四起点估计分布。真实迎角只用于源内判别。相同强历史上，实测误差减去修正前后的平方差给出直接全场 MSE 降低量。[各折估计与实测条件](results/full_residual_conditioned_order_angles.csv.gz) · [按窗口、尺度和 Re 的误差](results/full_residual_conditioned_order_summary.csv)

| 第二窗，源 Re 等权 | 种子 42 | 种子 7 |
| --- | ---: | ---: |
| 共用系数，有序 | −0.046% | +0.399% |
| 由初始流态调节，有序 | −0.046% | +0.301% |
| 打乱流态，有序 | −0.169% | +0.408% |
| 直接给出真实迎角，有序 | −0.041% | +0.280% |
| 由初始流态调节，反序 | −0.138% | 约 0.000% |

留出源工况的迎角绝对误差在两个种子分别为 0.595°、0.628°。第三窗和第五窗的流态调节有序版在两个种子上均增加 MSE。由此可以区分迎角估计精度与误差方向可迁移性。真实迎角也未让该读出稳定胜过共用系数，结束按迎角线性调节增量的试验。后续优先检验随当前预测而变的内部特征。[运行入口](full_residual_conditioned_order.py)

```bash
source env.sh
python -m error_transfer.full_residual_conditioned_order
```

### 最后一次去噪的局部特征是否含有可迁移的误差方向

过去的解码状态实验把输出限制在三个时间余弦系数。本次直接预测两种速度在全部 20 个物理帧上的窗内剩余波动。原 DiPred 最后一层每格用 40×432 卷积矩阵预测 40 个数。该矩阵秩为 40，局部零空间有 392 维。实测两组轨迹中，行空间重建最后一层输出的最大绝对差为 0.0000033。相邻格点的输出仍可能包含同一局部特征的信息。[分解及数值核验](results/full_residual_head_space_audit.json)

固定强参照自己的发布历史和同一次 DiPred 调用。共同输入为初始波动尺度、当前主干与强预测相对初始均值的场，以及本格可从输出层恢复的 40 个坐标。分别加入相邻四格的可见坐标或本格零空间。每个交叉拟合折内先从新增输入中回归已有输入，再按剩余方差选择 40 个方向；另检验全部 392 个零空间方向，以及匹配的 80 个近邻方向与 40 个近邻加 40 个零空间方向。训练目标直接取实测速度减强预测后去时间均值。每个源种子使用 46 个文件的 184 个起点，按 10 个 Re 每次留两个。独立开发含 12 个文件、24 个起点，用全部源数据拟合的读出评价，两种源起点使用同一开发集。两个源种子都实际核对了每窗四次去噪和强参照的自身反馈。[源拟合和逐轨迹评测](full_residual_head_space.py)

| 同历史下第二窗全场 MSE 降低 | 种子 42 | 种子 7 |
| --- | ---: | ---: |
| 开发，仅局部可见信息 | −0.065% | −0.995% |
| 开发，加入 40 个近邻方向 | −0.594% | −1.123% |
| 开发，加入 40 个零空间方向 | −0.444% | −1.108% |
| 开发，加入全部 392 个零空间方向 | −2.380% | −3.231% |
| 源拟合样本上，加入全部 392 个方向，五折训练收益平均 | +3.943% | +4.568% |

全部 392 维在留出源 Re 的第二窗同样增加约 3.00%、3.32% 的 MSE。用交叉拟合的源留出预测为每个阶段独立估计幅值，再固定用于开发：第 21–200 帧全维读出的相对强参照收益为 +0.068%、−0.019%，仅局部可见信息为 +0.119%、+0.014%。放开零空间维数与物理时间读出仍没有稳定超过可见对照，暂停这一局部线性读出。源内拟合能力与跨工况迁移在此有明显差距。[种子 42](results/full_residual_head_space_summary_42.csv) · [种子 7](results/full_residual_head_space_summary_7.csv) · [只用源留出样本定标](results/full_residual_head_space_calibrated.csv)

```bash
source env.sh
python -m error_transfer.full_residual_head_space
python -m error_transfer.full_residual_head_scale
```

### 从整窗到单帧训练完整的速度残差

三组各 98,836 个参数，分别在 20、10、5、1 帧尺度更新空间状态，最后逐帧输出完整残差。各层使用相同的初始观测、发布历史与本次主干速度。有序版在各区间计算均值与带符号的时间一阶矩；无序版把后者换成相对均值的平均绝对偏差；逐帧版各层只看本物理帧和共同历史。三组共享源起点、640 次优化、最多三窗的反向展开和 67,420 次原生去噪样本调用。干预第 17 个未来物理帧在有序与无序版均会影响最早五帧，在逐帧版影响为零。互换同一五帧区间中的两帧只明显改变有序版的远端响应。[尺度传递实现](full_residual_resolution.py) · [顺序和训练核验](results/full_residual_resolution_audit.json)

| 自主模型 | 开发第 21–200 帧 MSE | 高于强参照 |
| --- | ---: | ---: |
| 逐帧独立 | 0.00031045 | 6.97% |
| 无序幅度 | 0.00030749 | 5.95% |
| 有序时间趋势 | 0.00030934 | 6.59% |

有序相对逐帧版降低 0.356% 的 MSE，相对无序幅度版增加 0.603%。无序版的首窗、161–200 和 201–400 帧 MSE 分别比强参照高 1.09%、6.31%、6.06%，三个开发 Re 的主指标分别高 17.87%、10.32%、4.45%。A100 单例 H200 有序、无序、逐帧、强参照端到端中位耗时分别为 83.0、87.9、78.0、105.2 毫秒。前三组峰值已分配显存均为 33.52 MiB，开发只需原 DiPred 和各自的完整残差权重。[自主对照](results/full_residual_dev_400_contrasts.csv) · [端到端时间](results/full_residual_cost_resolution.json) · [原生调用和发布路径](results/full_residual_release_resolutionunits.json)

把每条轨迹第 21–200 帧的实测误差精确分解为五个正交时间分量。强参照误差中，整段时间均值占 9.93%，各 20 帧窗均值相对整段均值的变化占 21.74%，10 帧和 5 帧的细节占 20.27% 和 25.22%，剩余逐帧细节占 22.85%。每例均核对各项之和重建物理 MSE。有序版沿自己的轨迹发布时，窗间均值变化相对强参照改善 0.077 个总 MSE 百分点，但整段时间均值差距达 6.406 个百分点。在同一强历史上重新预测，该版的窗间均值变化反而增加 0.272 个总 MSE 百分点。完整模型的时序设计仍未获得可重复的独立收益。[同历史与各自滚动的分解](results/full_residual_resolution_effect_summary.csv)

另在同一文件取相隔至少 220 帧的两个起点，目标是两条轨迹上“误差如何随时间变化”的差。过去与未来各取两个互不重叠的十帧或二十帧段，避免目标与过去变化共用观测端点。源种子分别有 160、153 对轨迹，开发有 12 对。把真实过去变化加入可见历史后，第二窗开发十帧变化对比的 MSE 降低 3.81%、1.35%；留出源 Re 分别为 −0.21%、−0.69%。这里分母是强参照在起点间时间差上的误差功率。这个读出没有给出源／开发一致的窗间变化规律。[跨起点与不重叠时间段](results/full_residual_disjoint_drift_summary.csv)

```bash
source env.sh
python -m error_transfer.full_residual_train --architecture resolution --interaction temporal --loss-units prefix
python -m error_transfer.full_residual_train --architecture resolutionbag --interaction temporal --loss-units prefix
python -m error_transfer.full_residual_train --architecture resolution --interaction independent --loss-units prefix
python -m error_transfer.full_residual_score score --arms 32-temporal-direct-42-resolutionunits 32-temporal-direct-42-resolutionbagunits 32-independent-direct-42-resolutionunits
python -m error_transfer.full_residual_score summary
python -m error_transfer.full_residual_checkpoints
python -m error_transfer.full_residual_resolution_audit
python -m error_transfer.full_residual_resolution_effect
python -m error_transfer.full_residual_score cost --arms 32-temporal-direct-42-resolutionunits 32-temporal-direct-42-resolutionbagunits 32-independent-direct-42-resolutionunits corrected --cost-suffix resolution
python -m error_transfer.full_residual_release --width 32 --interaction temporal --variant resolutionunits
python -m error_transfer.full_residual_release --width 32 --interaction temporal --variant resolutionbagunits
python -m error_transfer.full_residual_disjoint_drift
```

### 用 DiPred 对发布历史的导数传播上一窗的误差

记当前强参照输入为上一窗完整发布值 h，原 DiPred 的单轨迹输出为 B(h)。在原始四次去噪中，沿一个给定的过去速度扰动 d 计算方向导数 J(h)d。它给出各物理帧的速度变化。一次正向自动微分可同时得到原始速度场与这一导数，需要额外的算术。本节直接使用实测残差监督读出，各窗口都用实际的强轨迹。[算子与物理顺序对照](full_residual_native_tangent.py)

先测试部署时可见的方向：上一窗强发布减去同次原始主干输出，再逐像素减去窗时间均值。用当前预测、有序历史和经过导数传播的方向拟合下一窗实测剩余波动。控制实验在完全相同的输入 h 上将上一窗扰动物理帧反序，另测输出反序。46 个源文件每个种子 184 个起点，按 Re 交叉拟合；12 个开发文件 24 个起点。两组源种子在开发第 21–200 帧的同历史收益为 +0.117%、+0.057%，同模型去掉导数后为 +0.102%、+0.063%。第二窗加导数后分别为 −0.312%、−0.644%。已知的过去修正没有稳定提供可传播的剩余误差。[逐窗结果](results/full_residual_native_tangent_summary.csv) · [相同输入和调用数](results/full_residual_native_tangent_paths.json)

随后固定并先完整发布五窗强轨迹，之后才在快照上计算实测上一窗误差 e。对 e 的时间波动与窗均值分别作一次方向微分。额外的过去真值与导数只进入离线诊断。392 个起点共 1,960 个原始发布窗口和 2,352 个额外离线导数窗口。两条导数路径的原始输出均与各自快照逐元素相等。下表为只加入过去实测误差波动的导数，相对强参照的全场 MSE 降低百分比。源结果为整个 Re 留出的交叉拟合，两个种子更换同一批文件的源起点。[实测误差诊断与原始调用](results/full_residual_tangent_state_audit.json) · [按 Re、窗口和对照的结果](results/full_residual_tangent_state_summary.csv)

| 固定强历史上的直接效应 | 第二窗 | 第三窗 | 第五窗 |
| --- | ---: | ---: | ---: |
| 源留出 Re，种子 42 | +19.76% | +19.86% | +17.70% |
| 源留出 Re，种子 7 | +18.03% | +18.54% | +19.27% |
| 开发，种子 42 | +17.96% | +16.10% | +15.33% |
| 开发，种子 7 | +17.15% | +15.61% | +15.97% |

第二窗三个开发 Re 分别改善 11.20%、14.07%、18.86%（种子 42），另一组为 10.66%、13.43%、18.00%。给出相同的过去实测误差波动并直接按对应帧读出，第二窗只有 +0.128%、−0.450%。同时传播过去波动和均值可达 +18.34%、+17.82%，将两项的子窗物理帧反序后只有 +0.55%、−0.08%。这组结果表明过去误差中确实有能传播到未来正确方向的信息。已知的过去修正与真正剩余误差的波动在第二窗前的三个开发 Re 上余弦仅约 0.087、0.105、0.022。部署成绩取决于从合法输入估计这一状态的能力。上述百分比均来自固定历史上的、使用额外实测信息的机制检验。[逐轨迹测量](results/full_residual_tangent_state_records.csv.gz)

```bash
source env.sh
python -m error_transfer.full_residual_native_tangent
python -m error_transfer.full_residual_tangent_state
```

### 传播收益来自哪一条轨迹的信息

固定前一节的离线实测误差波动。在按 Re 划分的源数据上，分别学习同格完整 20 帧的线性滤波、3×3 邻域全部物理帧的时空卷积，以及原 DiPred 导数后的完整时间读出。各组还看到相同的当窗强发布和原生速度。完整时间读出会混合不同物理帧，因此其数值与前一节逐帧共享系数的读出略有差异。开发第二窗的时空卷积使全场 MSE 降低 9.29%、7.53%，原 DiPred 导数为 18.94%、17.70%。把导数的求值历史换成同文件另一个起点，重新拟合读出后为 19.62%、17.87%。局部卷积已能传播一部分实测信号。[时空卷积与导数](results/full_residual_tangent_context_summary.csv)

再冻结按正确配对训练的读出权重，在开发每个文件的起点 0 和 400 之间只交换一个输入。交换导数求值历史，保留原时段的过去误差时，第二窗改善 19.65%、17.81%；保留原历史而交换实测过去误差时，MSE 增加 24.18%、20.92%。第五窗交换过去误差也失去收益。这个检验支持传播依赖当前段的真实误差方向。在同一文件的两个起点之间，尚未观察到必须在正确历史上重新线性化。[固定权重互换对照](results/full_residual_tangent_origin_summary.csv)

在真实强参照的第二、五窗，沿它实际发布的修正作两种步长的双侧有限差分，导数相对差为 0.025%–0.075%。单条 H200 路径加入正向微分后仍是 40 次去噪，强参照输出的最大绝对差为 2.24×10⁻⁷。A100 单例 H200 仅计算原强参照的中位耗时为 104.4 毫秒，额外计算九窗导数后为 457.5 毫秒。微分的额外计算在当前实现中较大。[导数与额外时间成本](results/full_residual_tangent_audit.json)

### 能否从发布前可用的量估计过去误差

在 7 个源 Re 的 34 个文件直接用实测速度训练同一结构的 72,536 参数网络，用另外 3 个源 Re 的 12 个文件选择步数与幅值。每例只输入真实初始 20 帧、进入上一窗之前的历史、上一窗原 DiPred 输出与上一窗实际发布。比较三种目标：直接估计上一窗误差后传播；通过 DiPred 导数对下一窗实测速度误差反传，直接训练输入方向；相同输入直接估计下一窗的波动修正。初始窗都沿用强参照。训练固定强历史以定位状态估计，另从初始观测起进行自主 400 帧发布。各组 400 次更新、每批 8 例，相同训练种子下读取相同源案例。通过导数训练的组额外计算了 3,200 个样本级原生导数窗口，选模另有 864 个。[直接实测监督](full_residual_learned_tangent.py) · [自主发布入口](full_residual_learned_release.py)

| 自主开发第 21–200 帧，网络种子 42 | MSE | 相对强参照降低 |
| --- | ---: | ---: |
| 原强参照 | 0.000290229 | 基准 |
| 直接估当前窗，源定标 | 0.000290152 | +0.027% |
| 直接估过去误差后传播，源定标 | 0.000290893 | −0.229% |
| 按传播后的实测损失训练，源定标 | 0.000291093 | −0.297% |
| 同一传播模型，单位幅值 | 0.000293192 | −1.021% |

传播损失模型的第 161–200、201–400 帧 MSE 分别增加 0.532%、0.008%；第 21–200 帧三个开发 Re 的收益为 +0.009%、+0.247%、−0.385%。额外状态网络与导数都在每窗自己的反馈路径上运行，未向发布输入过去真误差。A100、单例 H200，强参照／直接估计／估计后传播的中位耗时分别为 104.2／116.7／480.7 毫秒，峰值已分配显存分别为 59.37／58.85／62.72 MiB。三个版本实际去噪调用数均为 40。这组闭环结果尚不足以替换默认强参照。[逐工况及分窗闭环](results/full_residual_learned_rollout_summary_42.csv) · [同机成本](results/full_residual_learned_cost_42.json)


另用优化种子 7 重训同一传播损失模型。开发第 21–200 帧，源定标后自主 MSE 增加 0.693%，单位幅值增加 1.659%。两次训练均未显示独立闭环增益。种子 42 的单位幅值模型在训练工况子集、源留出、开发的共同历史上分别增加 0.048%、0.059%、0.867%。已核对所用训练梯度与直接计算的伴随导数，相对差为 1.31×10⁻⁷。[重复闭环](results/full_residual_learned_rollout_summary_7.csv) · [训练／留出／开发比较](results/full_residual_learned_shared_summary_42.csv) · [检查点及梯度核验](results/full_residual_learned_audit_42.json)

限定到两个源文件、每文件同一起点的第二窗，重复优化 320 步后可降低这两个样本的物理 MSE 48.46%；保持权重，在同一文件另一个相隔 400 帧的起点，MSE 反而增加 30.68%。这次定点拟合只用真实下一窗误差反传。它区分了数值优化能否改变物理输出与所学方向能否跨时段复现。[固定样本拟合曲线](results/full_residual_tangent_fitcheck.csv)

```bash
source env.sh
python -m error_transfer.full_residual_tangent_context
python -m error_transfer.full_residual_tangent_origin
python -m error_transfer.full_residual_tangent_audit
python -m error_transfer.full_residual_learned_tangent --modes tangent parent direct
python -m error_transfer.full_residual_learned_release
python -m error_transfer.full_residual_learned_summary
python -m error_transfer.full_residual_learned_release --cost
python -m error_transfer.full_residual_learned_tangent --seed 7 --modes tangent
python -m error_transfer.full_residual_learned_release --seed 7 --modes tangent
python -m error_transfer.full_residual_tangent_fitcheck
```

### 速度能预测到什么，以及过去误差的哪一段重要

另外检验了一个只用实测速度拟合的短时预测器。将初始 20 帧切成四个五帧段，根据有符号的速度变化与附近七个空间位置，直接预测未来整窗波形。公共滤波器在 7 个源 Re 上训练。对三个留出源 Re 另做有利于动力学识别的诊断，允许用同一文件的另一半、与目标时段完全分开的数据来估计滤波器。第二窗开始前，公共滤波器对上一窗实测波动的 MSE 相对预测零波动可降低 6.23%、8.03%，同文件滤波器为 5.45%、13.08%。但减去强参照上一窗的波形后，公共估计与真正剩余波动的余弦仅为 −0.0003、0.0090，同文件条件为 −0.0032、0.0286。将公共估计沿 DiPred 传播，开发第二窗全场 MSE 增加 0.27%、0.43%。测试同一初始前缀和随窗更新的已发布历史均未获得持续改善。[从真实速度拟合的物理滤波与分窗诊断](results/full_residual_measured_driver_summary.csv)

再将过去实测误差的窗内波动分成三个可相加的场：前十帧内部的变化、后十帧内部的变化、两半均值之差。冻结此前只在源数据拟合的完整时间读出，逐项计算导数并核对三项之和重建整段导数。只给出后十帧内部的真实变化，两个源拟合在开发第二窗可降低 17.47%、16.00% 的强参照 MSE，第五窗为 13.48%、13.23%。拿掉后十帧内部变化，第二窗仅为 +0.42%、−0.33%。只给前十帧内部变化，第二窗误差增加 1.57%、2.42%。这些是真实过去误差的分段干预，使用开发真值仅作诊断。[时间段干预](results/full_residual_tangent_span_summary.csv)

共同历史上，使用公共物理滤波器估计过去最后十帧误差的线性时间趋势，经导数与固定读出后，开发第二窗改善 3.33%、2.36%，第五窗为 +0.11%、−0.59%。固定读出曾在源实测过去误差上拟合，独立闭环需要仅用合法估计方向重新拟合并实际反馈。此处没有把第二窗的数字外推到 21–200 帧。[各起点、趋势与更细的时间对照](results/full_residual_tangent_span_records.csv.gz)

```bash
source env.sh
python -m error_transfer.full_residual_measured_driver
python -m error_transfer.full_residual_tangent_span
```

### 仅用合法的后十帧趋势重新拟合和自主发布

每次发布前，用从真实源速度拟合的公共空间滤波器预测上一窗的波动，减去已经发布的波形，再只取末十个物理帧的线性趋势。第一窗后的每个新窗口都从其实际发布历史重新形成状态。固定该估计方式后，分别用两组源起点的 46 个文件重新拟合读出。目标直接取下一窗的实测速度减去当时的强预测。训练和部署的状态输入均来自同一条轨迹的合法历史。对照包括只读当前强发布与原生速度、直接读趋势的空间邻域，以及把相同能量的趋势移到父窗最早十帧再传播。实际部署只加载一个公共物理滤波器和对应各阶段的读出。[估计、拟合和自主发布](full_residual_trend_release.py)

| 第 21–200 帧自主 MSE 相对强参照降低 | 源起点种子 42 | 源起点种子 7 |
| --- | ---: | ---: |
| 只读当前窗口 | +0.218% | −0.273% |
| 直接读趋势的空间邻域 | +0.187% | −4.706% |
| 将趋势放在父窗早十帧传播 | +0.068% | −0.465% |
| 将趋势放在父窗实际晚十帧传播 | +0.027% | −0.611% |

晚十帧传播在第二窗分别为 −0.140%、−2.887%，在 161–200 帧为 −0.848%、−0.476%，在 201–400 帧为 −0.155%、−0.168%。同历史筛选中的第二窗改善未转化为独立发布收益。种子 7 的直接空间读出还在部分长轨迹上失稳：文件 `26700_15.h5`、起点 400 的最后 20 帧物理 MSE 为 866.36，另以单样本从头滚动复现为 866.25。逐轨迹与汇总均保留这些结果。晚十帧传播单独使用 16,640 个额外标量系数，H200 仍调用 40 次原生去噪并额外计算九个方向导数。[种子 42 的分窗与逐 Re](results/full_residual_trend_summary_42.csv) · [种子 7](results/full_residual_trend_summary_7.csv) · [失稳轨迹复算](results/full_residual_trend_replay.json) · [同机成本](results/full_residual_trend_cost.json)

```bash
source env.sh
python -m error_transfer.full_residual_trend_release
python -m error_transfer.full_residual_trend_release --cost
```

### 观测离上一窗末十帧有多远，会影响哪些误差方向

先让强 Corrector 独立滚动五窗，固定所有发布，再估计同一段晚十帧的误差。用 7 个源 Re 的实测速度训练线性预测器，输入为连续 20 帧，输出为目标十帧相对段均值的速度波动。输入末端与目标相隔 0、5、10、30 或 70 帧，按实际可用历史取值。每个距离同时检验实测前缀与已发布前缀。间隔为零时前缀紧邻目标，两者无重叠。第五窗的 70 帧间隔恰好对应唯一可用的初始实测历史。三个留出源 Re 共 12 个文件、48 个起点，三个开发 Re 共 12 个文件、24 个起点。两类前缀在恰好等于初始历史时，288 组逐起点配对的数值完全一致。[逐轨迹和各观测距离](results/full_residual_state_age_records.csv.gz)

第五窗开发集上，将实测前缀从相隔 70 帧移到紧邻目标，预测波动相对零波动的 MSE 改善由 0.21% 升至 16.51%，估计误差与真实上一窗误差的余弦由 0.072 升至 0.410。换成同样紧邻的已发布前缀，余弦只有 0.034。沿 DiPred 传播后，与真正过去误差所产生方向的余弦从 0.143、0.156 升至 0.414、0.404（两组源拟合）。然而，允许用这段邻近实测速度，再用留出源工况定标传播幅值，两组拟合的第五窗全场 MSE 相对强参照分别降低 0.50%、升高 0.27%。第二窗也未一致改善。邻近实测有助于恢复部分波形，但用当前线性预测器得到的分量仍不足以稳定改善下一窗。这些逐窗诊断全部在固定轨迹上完成。[按 Re 和观测距离汇总](results/full_residual_state_age_summary.csv)

```bash
source env.sh
python -m error_transfer.full_residual_state_age
```

### 上一窗晚十帧的哪些空间尺度值得估计

在第二和第五窗，把上一窗晚十帧内的实测误差按二维正交余弦基的空间波长切成四段。边界作偶延拓，波长以当前 32×64 网格的格距计。强 Corrector 的五窗轨迹先完整发布，所有分量始终在同一历史、同一 DiPred 导数和同一源拟合读出上比较。对每个频带分别测只保留它、以及从全部方向中移除它的效应。四段的输入能量相加，导数响应也相加，MSE 收益受响应间的内积影响。[实现](full_residual_spatial_response.py) · [按窗口、Re 与频带](results/full_residual_spatial_response_summary.csv)

| 第二窗开发集实测父窗误差分量 | 父窗波动能量占比 | 只用该分量时全场 MSE 降低，源拟合 42 / 7 | 去掉该分量后全场 MSE 降低，42 / 7 |
| --- | ---: | ---: | ---: |
| 至少 16 格 | 30.40% | 11.24% / 9.53% | 8.32% / 7.35% |
| 8 至不足 16 格 | 40.90% | 7.75% / 6.64% | 12.33% / 10.68% |
| 4 至不足 8 格 | 19.56% | 1.07% / 0.10% | 16.89% / 15.36% |
| 不足 4 格 | 9.14% | 0.35% / −0.70% | 17.33% / 15.85% |
| 全部 | 100% | 17.47% / 16.00% | 0.25% / −0.83% |

三个留出源 Re 上，仅保留至少 16 格的实测分量也降低第二窗 MSE 11.48%、10.87%；第五窗开发集分别降低 8.78%、8.61%。合法初始前缀的线性滤波估计在这些频带内仍有明显偏差。开发与源工况共享的是实测大尺度方向的传播价值。[逐轨迹对照](results/full_residual_spatial_response_records.csv.gz)

```bash
source env.sh
python -m error_transfer.full_residual_spatial_response
```

### 从全场联合变化估计上一窗的粗尺度误差

用初始 20 帧在波长至少 8 格的 222 个速度系数上的联合变化估计 96 个振荡模态的相位、频率与衰减。模态读出覆盖整个平面。模型以实测速度波形为训练标签，每次随机抽取源时段、预报距离和未来 10 或 20 帧。相同容量的对照先独立排序每个空间系数的 20 个值，保留分布、抹去物理帧顺序。每个模型有 252,160 个参数，用 34 个文件、7 个源 Re 训练 1,200 次，每批 96 个前缀，用另外 12 个文件、3 个源 Re 的实测波形误差选检查点。源内固定时段上，相隔 10 帧时，有序模型相对预测零波动降低 16.55%、18.50% 的大尺度 MSE，无序对照降低 7.21%、6.53%；相隔 70 帧时四组均无正收益。源工况参与了选模。[实测波形训练](full_residual_wave_observer.py) · [权重、配对训练与顺序核验](results/full_residual_wave_observer_audit.json)

每到新的发布时间，用初始相位推进到当前时间，再用最近可用历史独立估计一次相位。只在上述 7 个源 Re 上学习如何把两者和已经发布的波形组合成父窗晚十帧的有符号误差，随后按该估计计算原生 DiPred 的方向导数。另做直接修正当前窗口、两项联合、以及只读实际发布波形的控制。两组训练独立更换神经网络种子及后续读出使用的源起点。所有发布模型均沿自己的速度场滚动至 400 帧。[实际估计与发布实现](full_residual_wave_assimilation.py)

| 开发第 21–200 帧相对强参照的全场 MSE 降低 | 种子 42 | 种子 7 |
| --- | ---: | ---: |
| 有序估计，直接修正当前波形 | −0.541% | −1.229% |
| 有序估计，沿原生导数传播 | −0.146% | −0.773% |
| 有序估计，直接修正与传播合用 | −0.614% | −1.410% |
| 无序估计，沿导数传播 | −0.001% | +0.007% |
| 仅用已发布波形估计，沿导数传播 | +0.069% | +0.097% |

有序传播两次在三个开发 Re 的主指标均落后强参照。只在第 21–40 帧看，MSE 分别增加 0.20%、7.26%；第 161–200 帧的降低为 +0.003%、−0.033%。同机 A100 单例 H200 均调用 40 次去噪，强参照耗时 96.6 ms，有序直接修正 107.8 ms，有序传播 440.4 ms，合用 452.4 ms。对应峰值已分配显存 58.57、60.23、64.19、63.33 MiB。学习型辅助资产约 1.02 MB。实测速度的短距离可预测性确实受时间顺序影响，这次有序模型仍未估准强参照的剩余误差。[种子 42 分窗与逐 Re](results/full_residual_wave_assimilation_ordered_42_closed_summary.csv) · [种子 7](results/full_residual_wave_assimilation_ordered_7_closed_summary.csv) · [实测成本](results/full_residual_wave_assimilation_cost_42.json)

另在三个源 Re 上，允许线性预测器提前获得同一文件另一半的动力学信息。拟合半段与评测的每个观测前缀及标签区间均不重叠。用另外两个源 Re 定标幅值，相隔 10 帧时，专用映射相对零波动降低 4.94% 的大尺度物理 MSE，只保留 12 个输入方向时为 4.11%，公共映射为 0.83%。相隔 70 帧时均未改善。这是有额外工况信息的源内对照。两种专用映射均未在固定强历史上产生有用的第二窗有符号传播。[独立半段的实测速度预测](results/full_residual_record_law_dense_summary.csv) · [父窗误差方向与下一窗效应](results/full_residual_record_law_actions_summary.csv)

```bash
source env.sh
for seed in 42 7; do
    python -m error_transfer.full_residual_wave_observer --seed "$seed"
    python -m error_transfer.full_residual_wave_assimilation --seed "$seed"
done
python -m error_transfer.full_residual_wave_assimilation --cost
python -m error_transfer.full_residual_wave_audit
python -m error_transfer.full_residual_record_law
```

### 误差符号未知时，两段波动的联合非线性响应是否仍有用

所有强轨迹先独立发布五窗。在完全相同的历史和强 Corrector 初始状态上，向过去最后十帧加入波长至少 8 格的扰动，按前五帧与后五帧组成四种正负配对。只用同号的正负两条，可以分出换总符号时反向的奇响应和保持方向的偶响应。四种配对等权时，两段各自的空间分布、幅值和段内时间关系完全相同，跨两段的经验协方差为零。同号偶响应与该四配平均之差衡量两段符号配对的贡献。对每次重算同时保存原生 DiPred 输出与完整强 Corrector 发布。所有零扰动复算逐元素重现原轨迹。392 条源和开发轨迹共 1,960 个自主窗口、1,568 次离线零扰动复算、12,544 次离线扰动窗口，每窗四次去噪。额外计算均用于机制检验。[四种物理扰动与分组拟合](full_residual_joint_response.py) · [复算核对](results/full_residual_joint_response_audit.json)

下列数字是相对只读当窗原生场及强预测的匹配读出，新增响应带来的全场 MSE 变化，单位为强参照 MSE 的百分点。第二窗开发集上，加入同一时段实测过去误差的原生奇响应改善 15.48、15.28 个百分点，完整强发布的奇响应改善 16.00、15.76 个百分点。去掉与当前强预测波动平行的方向后，原生奇响应仍改善 13.10、12.75 个百分点。第五窗，原生与完整强发布的奇响应分别改善 11.81、12.17 及 5.89、6.10 个百分点。后期完整修正改变了实际反馈的响应强度。[按窗口、投影、Re 和响应类型](results/full_residual_joint_response_summary.csv)

使用真实过去误差时，第二窗原生偶响应只改善 0.55、0.48 个百分点，两段符号配对单独贡献为 −0.05、−0.19 个百分点。用初始实测波动代替未知误差，偶响应为 −0.079、−0.076 个百分点；用已发布波动或同文件另一起点的误差也均未改善。这个实验只检验指定空间尺度和两段时间划分的有限幅值响应。现有证据支持估计有符号状态，暂停用这项无符号非线性响应构造部署版。[逐次拟合和逐轨迹数据](results/full_residual_joint_response_records.csv.gz)

```bash
source env.sh
python -m error_transfer.full_residual_joint_response
```

### 从实际速度的局部动量变化估计剩余误差

在测量平面内部构造紧支撑、离散无散度的速度试函数，将每个物理帧投影到这些有符号空间分量。离散压力梯度对每个试函数的内积应为零。用真实的网格间距及采样间隔，把两个速度分量的平方与乘积转换为弱形式的对流通量，再比较相隔四帧、十帧的速度系数变化与该通量的时间积分。半径 5 和 9 格分别保留 126 和 27 个正交空间方向。真实流动还有未测得的三维运动等作用，源数据上直接检验这个二维关系的精度。[实现](full_residual_momentum.py) · [46 个源文件的网格、压力消去与重建核验](results/full_residual_momentum_audit.json)

第二至第十窗，半径 5 格的实测通量与真实四帧、十帧动量变化的开发余弦为 0.681、0.629。用强参照自身发布的速度算同样的通量，只有 0.012、0.021。半径 9 格的对应数值为 0.763、0.727 及 0.026、0.031。在相同强历史上，允许用评测期实测速率计算通量，源拟合读出可降低约 7.1% 的全场 MSE。这里读取了与预测期重合的实测场，只能说明这条动量关系对目标有信息。[实测与已发布通量](results/full_residual_momentum_balance_summary.csv) · [各读出的共同历史结果](results/full_residual_momentum_shared_summary.csv)

实际部署每窗用原生预报与强预测计算通量，同一轨迹反馈自己的修正。半径 5 格的有序积分在开发第 21–200 帧相对强参照改善 0.206%、0.095%，只读速度与速度变化为 0.176%、0.070%，将累计通量的物理时间反序重训为 0.180%、0.089%。有序积分在 161–200 帧退化 0.059%、0.111%，201–400 帧退化 0.034%、0.054%。低、中、高三个开发 Re 的主指标改善分别为 0.625%、1.491%、0.025% 及 0.718%、1.447%、−0.110%。加入动量通量相对运动学对照的独立贡献约 0.03 个百分点，暂停这一直接读出。半径 5 格有序版有 30 个学习系数，固定空间算子占 5.16 MB。A100 单例 H200 有序版／强参照耗时中位 118.4／103.5 ms，均为 40 次去噪。该有序版的第 90 百分位达 709.9 ms，计时存在长尾。[种子 42 逐工况与时段](results/full_residual_momentum_closed_summary_42.csv) · [种子 7](results/full_residual_momentum_closed_summary_7.csv) · [成本](results/full_residual_momentum_audit.json)

进一步固定发布速度 p，将同一时刻的实际速度写成 p+e。真实动量通量相比已发布通量的改变，精确分解成依赖误差正负的混合项与误差平方、通道乘积项。双精度核对两个源起点组及开发的最大恒等误差均低于 9×10⁻¹⁶。允许读取当前窗真实 e，混合项相对匹配当前读出可改善第 21–200 帧 7.66、7.70 个强参照 MSE 百分点。二次项只有 0.093、0.086 个百分点；平方与两个通道乘积分开拟合后为 0.232、0.227 个百分点。即使用实测误差给出当前整窗平均二阶矩，也只有 0.015、0.013 个百分点。用初始实测波动和已发布波动的协方差估计时贡献接近零。实时输入无法提供这组实测 e，因而 7.7 个百分点属于使用同窗信息的诊断。此次判断只适用于这些空间试函数及相应的时间积分。[二阶项、符号项与可用协方差](results/full_residual_momentum_stress_summary.csv) · [数值恒等式与采样账目](results/full_residual_momentum_stress_audit.json)

```bash
source env.sh
python -m error_transfer.full_residual_momentum
python -m error_transfer.full_residual_momentum_audit
python -m error_transfer.full_residual_momentum_stress
```

### 只从上一窗出发的动量传播

以提出的当窗平均速度为参考场，对二维动量通量作线性化，投影到半径 5 格的 126 个无散度空间方向。保留生成矩阵的反对称部分，用保持能量的离散时间推进。将上一窗晚十帧的每个有符号误差分别推进至下一窗各时刻。源数据上的时间读出可以给每一输入时刻不同权重。正向、逆向和空间上保持原位的读出分别重训，使用完全相同的输入、时间自由度和当前窗口。对合成行波，正确方向的相对重建 MSE 为 1.35×10⁻²⁹，原位为 1.0，逆向为 2.05。实测样本上推进矩阵的最大正交性偏差为 2.89×10⁻¹⁵。[算子与反向对照](full_residual_weak_propagation.py) · [方向核验与成本](results/full_residual_weak_propagation_cost.json)

| 固定历史，已知过去晚十帧实测误差，第 21–200 帧全场 MSE 降低 | 源 Re 留出，42 / 7 | 开发，42 / 7 |
| --- | ---: | ---: |
| 正向空间传播 | 5.17% / 5.18% | 3.66% / 3.65% |
| 只拟合时间关系，空间位置固定 | 3.75% / 3.70% | 2.43% / 2.45% |
| 逆向空间传播 | 1.95% / 1.93% | 1.33% / 1.31% |

在三个开发 Re 各自的第 21–200 帧上，正向传播均优于这两项匹配对照；只看第五窗时，保持原位略优于正向。把父窗误差换成同文件另一起点，第 21–200 帧的正向收益仅为 0.02%、0.07%。对目标时刻使用的实测信息全部来自上一窗，这项实验直接检验了帧间传播方向。[每个窗口、Re 与输入](results/full_residual_weak_propagation_shared_summary.csv)

实际闭环改用前述全场有序模型估计父窗误差，正向版本两次的主指标变为 −0.012%、−0.249%。改用上一窗发出的修正作为误差估计，则为 −0.032%、+0.033%。有序估计配合正向传播在 161–200 帧退化 0.118%、0.091%，201–400 帧退化 0.063%、0.052%。A100 单例 H200，正向传播在使用已发修正／全场网络估计时分别耗时 119.0／129.7 ms，强参照为 105.6 ms，实测均为 40 次去噪。只用已发修正的版本有 186 个学习系数，双精度空间基、通量导数基和时间基合计 10.32 MB。这个算子比原生方向微分轻，但其可部署效果仍取决于过去误差的估计质量。[种子 42 自主 400 帧](results/full_residual_weak_propagation_closed_summary_42.csv) · [种子 7](results/full_residual_weak_propagation_closed_summary_7.csv)

```bash
source env.sh
python -m error_transfer.full_residual_weak_propagation
python -m error_transfer.full_residual_weak_cost
```

### 从已观测的二十帧反演运动状态

固定动量传播算子，从真实初始 20 帧同时估计各空间分量的常量与可旋转的有符号状态。每个发布窗根据当前强预测的平均流速推进该状态，并用其对上一窗晚十帧的估计减去当时实际发布的波形；新的物理误差估计随正在运行的轨迹更新。比较保持初始化状态、把初始时序颠倒后重训、以及每窗只从自己的最近发布重新反演。前三个训练阶段各有一组直接用实测速度拟合的读出。用严格满足该运动规律的已知波形加任意固定空间偏置，降低仅用于数值核验的正则后，未来波形的相对重建误差为 4.93×10⁻⁶。[可观测状态反演及自主发布](full_residual_observed_rotation.py)

第 21–200 帧，保留初始运动状态并合用直接修正与父窗传播，开发 MSE 降低 0.090%、0.041%；每窗从自身发布重新反演为 0.108%、0.054%；颠倒初始时序后为 0.016%、0.011%。两组只用当窗的匹配读出为 0.042%、0.031%。保留状态在第 161–200 帧分别退化 0.139%、0.096%，在第 201–400 帧退化 0.083%、0.049%。同一强历史上的父窗误差方向余弦从第二窗 0.138 降至第五窗 0.025。实验给出了保留有序观测与打乱观测的区别，但没有显示持续携带该状态优于从已发布速度重新估计。[逐窗的状态与目标方向](results/full_residual_observed_rotation_shared_summary.csv) · [种子 42 的自主发布](results/full_residual_observed_rotation_closed_summary_42.csv) · [种子 7](results/full_residual_observed_rotation_closed_summary_7.csv)

初始反演版本有 189 个源拟合系数及固定的解析空间算子。A100 单例 200 帧，强参照、携带状态、逐窗重新反演分别为 98.9、118.2、134.9 ms，均只有 40 次原生去噪。相同进程、相同常驻数据下，携带状态与逐窗反演相对强参照的峰值已分配显存分别增加 10.30、10.59 MiB。上述所有部署分数来自 12 个既有开发文件的 24 条自主轨迹，独立确认工况保留。[成本与合成波形核验](results/full_residual_observed_rotation_audit.json)

```bash
source env.sh
python -m error_transfer.full_residual_observed_rotation
```

### 父窗误差来自哪里，初始画面能读出多少

冻结强 Corrector，在 46 个源文件、10 个 Re 上各抽两组 184 个起点。让强模型自主发布五窗，随后只在同一历史处给出父窗晚十帧的真实时间波动。把流向 64 列分为上游 0–20、中段 21–42、下游 43–63。每次只将一个区域送进原 DiPred 的历史导数，并使用排除该源 Re 的读出。分区响应相加与直接传播全场的最大绝对差为 2.01×10⁻⁷ 以内。表内单位是强模型同窗全场 MSE 的百分点，三项相加等于全误差传播相对仅用当窗特征的改善。每项按所有加入顺序平均分担交互项。[逐工况与目标区域](results/full_residual_streamwise_region_summary.csv) · [计算核对](results/full_residual_streamwise_region_audit.json)

| 目标窗 | 源起点种子 | 上游 | 中段 | 下游 |
|---|---:|---:|---:|---:|
| 2 | 42 | 0.61 | 10.21 | 6.10 |
| 2 | 7 | 0.49 | 8.46 | 6.45 |
| 5 | 42 | 0.48 | 9.55 | 6.31 |
| 5 | 7 | 0.49 | 10.03 | 5.00 |

这定位了当前视野内对下一窗最有用的误差方向。也测了初始速度能否恢复这些方向。对 7 个源 Re 训练区域注意力网络，另留 3 个源 Re 检查。测量相隔十帧的中段波动，初始 20 帧全视野版相对零波动增加 0.86%、0.65% 误差；额外给历史的 100 帧版增加 0.07%、0.06%。长历史版在这一设置下接近输出零，不能据此判断更早观测的信息量。两种种子的训练曲线和逐起点数据均随代码保存。[区域网络和训练入口](full_residual_strip_history.py)

另在留出的 12 个源文件取互不相交的两半，用其中一半估计四个频率及其空间模态，在另一半的 4 个起点拟合幅值和相位，再交换两半，共 96 个起点。这种同文件谱信息仅用于诊断。第五窗中，使用实测父窗提供相位、仅用初始 20 帧估计幅值，传播后全场 MSE 相对强模型降低 7.58%、6.95%（两套已有源读出）；同时给出实测幅值后降低 10.03%、9.47%。只给实测幅值却增加 11.15%、11.06%。第二窗中，只给真实相位仅降低 0.08%、0.67%，同时给出相位和幅值降低 4.06%、4.09%。未看父窗实测波形时，全视野 20 帧的相位外推在两窗都恶化，即便额外给更早 80 帧，第五窗仍恶化约 4.5%–4.7%。这些是固定历史下的干预，不计作可部署收益。默认强模型及开发主指标保持 0.00029023。[频率与相位的逐项干预](results/full_residual_strip_modes_summary.csv) · [逐起点结果](results/full_residual_strip_modes_records.csv.gz)

```bash
source env.sh
python -m error_transfer.full_residual_streamwise_regions
python -m error_transfer.full_residual_strip_history
python -m error_transfer.full_residual_strip_modes
```

### 同一个起点能预测多少独立于已发布速度的运动

固定同一强 Corrector 的五窗轨迹，在 12 个源文件、3 个源 Re 上分别取两个不相交的半段，每半段 8 个起点，共 192 个。对相隔 0、10、30、70 帧的目标分别拟合，以实测十帧速度去掉该段时间均值后的波形为监督。局部版读取本区；全视野版联合读取三个区域；条件版再以初始平均流场的三个源训练主成分调节预测权重。各空间基底、全视野预测器和 DiPred 导数的读出均在另外 7 个源 Re 的 34 个文件上拟合。诊断用的更早 80 帧与同文件另一半的时序参数单列。全部附加估计均在源数据内评价。[区域模型、拟合与评测](full_residual_regional_dynamics.py)

| 预测器 | 紧邻十帧的波动 MSE 降幅 | 间隔十帧 | 间隔三十帧 | 间隔七十帧 |
|---|---:|---:|---:|---:|
| 仅本区最初 20 帧 | 30.63% | 1.35% | −0.98% | −0.86% |
| 全视野最初 20 帧 | 36.27% | 3.25% | −1.58% | −2.39% |
| 以初始平均流场调节，全视野 20 帧 | 45.54% | 4.34% | −5.27% | −6.54% |
| 全视野 100 帧，同一末端（离线） | 37.93% | 3.74% | −6.94% | −5.84% |

上表比较三个区域表示中相对零波动的误差。对真正需要修正的中段单独计分，条件模型相隔十帧的波动误差反而增加 0.93%。进一步固定传播与当窗读出，在其已知的父窗发布波形方向上拟合一个系数，再加入初始历史预测的波形方向。两个系数只在另外两个源 Re 上定标，对第三个源 Re 算增量。第二窗条件版的独立贡献分别为 −0.131、−0.133 个全场 MSE 百分点；第五窗为 +0.001、−0.020。两个读出以不同源起点拟合。同一位置替换为真正的父窗波形后，第二窗的独立贡献为 +15.01、+14.89，第五窗为 +17.77、+17.74。同文件另一半拟合和更长的真历史也没有带来稳定的子窗改善。冻结该类全局波形外推，保留它作为前缀预测的阳性对照。[逐工况汇总](results/full_residual_regional_dynamics_summary.csv) · [逐起点配对](results/full_residual_regional_dynamics_records.csv.gz)

输入核对中，改变额外 80 帧对三种短历史版本的最大输出差为零。在四个已知频率的行波上，按时间顺序拟合的相对预测误差为 0.000595，反序输入为 1.008。环境强制 TF32 矩阵乘，区域投影与双精度参考之间的差异在实测十帧波动中的相对 MSE 为 2.38×10⁻⁶。此阶段附加导数均属离线对照；默认强 Corrector 的单轨迹部署路径与主干调用预算保持原设置。[数值与时间范围核对](results/full_residual_regional_audit.json)

```bash
source env.sh
python -m error_transfer.full_residual_regional_dynamics
python -m error_transfer.full_residual_regional_audit
```

### 从本窗的单次去噪轨迹反推父窗状态

冻结强 Corrector，从 46 个源文件各取四组起点，自主发布十窗。每窗保存原始速度预测、实际发布和第四次去噪的解码特征，程序逐窗核对去噪时刻 99、66、33、0。34 个文件的前三组起点训练，第四组起点定标；另 12 个文件的 3 个源 Re 仅用于本实验检验。新增监督均来自实测速度。输入 20 帧后没有实测数据回填。[数据生成](full_residual_smoother_data.py)

在 2×2 平均网格的中段（原图第 22–41 列，从 0 计）估计上一窗晚十帧的有符号误差。解码使用八个时间余弦分量，固定传播器在另外七个源 Re 学习该误差对本窗二十帧的影响。只给同一网格位置或同时给 15 个邻近位置，源留出第 21–200 帧相对强参照的全场 MSE 分别降低 1.83%、5.11%；这两项离线比较给出了实测父窗误差。去掉当前已知的发布、原生波形和父窗已发布波形可以解释的部分后，带空间传递的独立收益为 5.10 个百分点。[空间传播与原位对照](results/full_residual_smoother_summary.csv)

在实际发布前，同容量的卷积估计器分别使用先前历史、当前原生速度、重排当前物理帧、同次推理的最后解码特征。另比较直接估计本窗误差、同时优化父窗与子窗损失。网络均固定训练 800 步。下表是相对上述已知方向的独立贡献，单位为留出源 Re 的全场 MSE 百分点。同一强轨迹上的读出只作机制检验。[估计器与传播器](full_residual_smoother.py) · [定标与逐工况计算](full_residual_smoother_scores.py)

| 估计方式 | 种子 42 | 种子 7 |
|---|---:|---:|
| 仅先前历史 | −0.001 | +0.005 |
| 加入本窗原生速度 | −0.009 | +0.002 |
| 重排本窗物理帧 | −0.004 | +0.002 |
| 再给出本窗解码特征 | −0.005 | +0.005 |
| 直接估计本窗误差 | +0.015 | +0.014 |
| 联合父窗和子窗损失 | −0.019 | −0.040 |

另取七个源文件各一个固定起点，共 63 个亲子窗配对，同一网络继续从随机初始化拟合 1200 步。在这些配对上，父窗误差 MSE 降低 85.39%；在每个文件换到至少相隔 220 帧的另一起点，MSE 增加 62.26%。传播到子窗的全场收益分别为 +0.51%、−2.21%。这组实验能区分对具体轨迹的拟合能力与对其他时间段的预测能力。停止扩展这种父窗误差反推网络。[固定与更换起点的训练过程](results/full_residual_smoother_fitcheck_summary.csv)

```bash
source env.sh
python -m error_transfer.full_residual_smoother_data
python -m error_transfer.full_residual_smoother
python -m error_transfer.full_residual_smoother_scores
python -m error_transfer.full_residual_smoother_fitcheck
```

### 直接用后窗损失训练强模型上的发布修正

把新读出初始化为零，在强 Corrector 的实际发布上训练。空间状态每五个物理帧更新一次，下一窗根据新提案重新调节旧状态。网络可同时改变窗均值与波动，训练标签为实测未来速度。两种优化规则使用相同初始化、源起点、三个连续窗口和 360 次更新。每组均从自己的初始 20 帧滚到当前输入。局部版在窗与窗之间切断发布与记忆的梯度；完整反传版保留真实的强模型、原生 DiPred 和记忆的计算图。测后窗物理损失对前窗发布的梯度范数为 1.39×10⁻⁴，中心差分与解析方向导数同号；切断后该梯度为空。零初始化时十窗与原入口的最大绝对差为 1.64×10⁻⁷。[梯度核验](results/full_residual_feedback_risk_gradient.json) · [训练与发布入口](full_residual_feedback_risk.py)

| 优化规则 | 种子 | 开发 21–200 MSE | 相对强模型改善 | 其中窗内波动贡献（百分点） | 推理时每窗清空记忆后的改善 |
|---|---:|---:|---:|---:|---:|
| 完整跨窗反传 | 42 | 0.00028875 | 0.509% | +0.052 | 0.472% |
| 完整跨窗反传 | 7 | 0.00028924 | 0.339% | −0.025 | 0.304% |
| 仅当窗梯度 | 42 | 0.00028876 | 0.505% | +0.018 | 0.425% |
| 仅当窗梯度 | 7 | 0.00028856 | 0.576% | +0.018 | 0.527% |

各组按 120、240、360 步三次开发集检查选权重。较低误差不是确认集成绩。完整反传的两种子在首窗分别改善 0.186%、0.182%，在第 161–200 帧改善 0.192%、0.264%，在第 201–400 帧改善 0.287%、0.272%。第 21–200 帧两个种子在 Re 6306 均恶化；Re 7585 的方向不一致。维持强参照为默认部署。A100 单例 H200，强模型与新增递推模型均调用 40 次去噪，中位耗时 102.8 与 153.1 ms，峰值已分配显存 58.57 与 59.40 MiB。新增 37,234 个参数，参数占 148,936 字节。种子 42、7 每个版本的优化分别使用 46,460、46,500 次样本级去噪，开发选模各另用 2,880 次。结束该网络的窗口数与记忆微调。[单轨迹成本](results/full_residual_feedback_risk_cost.json) · [种子 7 的独立滚动](results/full_residual_feedback_risk_delayed_7_summary.csv)

```bash
source env.sh
python -m error_transfer.full_residual_feedback_risk
python -m error_transfer.full_residual_feedback_audit
python -m error_transfer.full_residual_feedback_audit --cost
```

### 源自初始视野的路径与可用的环量约束

在 12 个留出源文件的 192 个起点上，对中段父窗晚十帧逐格回溯。使用随物理帧变化的二维速度，积分步长 0.02 秒。仅检查最外层矩形时，按实测速度判定仍连接初始视野的区域，占第二、五、九窗父窗误差能量的 98.08%、77.61%、71.39%。但初始 20 帧有一部分原始网格的两分量始终为零，HDF5 没有另附区域标记。只要回溯取样的非恒零像素权重低于 99% 就单列为接触恒零区，以上比例降至 92.20%、48.88%、25.49%；取 50% 时分别为 97.26%、70.82%、62.06%。第九窗采用严格口径时，13.8% 的中段网格全程连到初始观测；有 58.92% 的误差能量位于曾接触恒零区的路径。这个分类依赖二维速度、插值和支持阈值。[阈值敏感性与逐工况结果](results/full_residual_material_origin_summary.csv) · [匀速流方向与路径加和核验](results/full_residual_material_origin_audit.json)

进一步在固定的闭合曲线上比较已发布速度、沿路径取回的初始速度，以及在变形后的曲线上积分所得的初始环量。均在七个源 Re 以实测速度拟合，在另外三个源 Re 评价。仿射流数值对照能区分两种计算。实际源记录上，要求曲线各节点全程支持且相邻节点间距至多两个粗格，强模型轨迹在第二窗只有 5.35%–5.60% 的曲线合格，第五窗低于 0.18%，第九窗接近零。其增量没有稳定改善强模型。晚窗结果主要受可测曲线数量限制，不足以检验整个真实流场的环量演化。[支持率和正对照](results/full_residual_material_loops_summary.csv) · [仿射速度场核验](results/full_residual_material_loops_audit.json)

在恒零区下游第一列完整粗网格设置截面，并沿已发布速度确定与下游父窗的过线位置和时间。在两个源起点种子上分别比较实际较早的截面剩余误差、同文件远起点的截面误差、已发布修正与速度。三种时滞及三个横向位置组成 18 个两分量直连／交换特征；读出分别在七个源 Re 拟合。所有截面样本均早于父窗晚十帧目标的起点，程序检验过线时刻、横向插值及改写后续数据的零影响。第九窗有约 45% 的中段网格满足条件，含父窗波动误差能量的约 69%–70%。离线给出该位置真正的父窗误差，可降低子窗全场 MSE 2.24%、2.81%。只给较早截面上的真实误差，子窗 MSE 增加 0.10%、0.24%，这一局部线性读出没有恢复所需方向。[截面到中段的配对检验](results/full_residual_section_source_summary.csv)

```bash
source env.sh
python -m error_transfer.full_residual_material_origin
python -m error_transfer.full_residual_material_loops
python -m error_transfer.full_residual_section_source
```

### 有用的误差方向是否属于梯度场

在初始 20 帧确定的非恒零区域构造标量势的离散梯度。分别投影到内部势自由度、增加边界势以后扩展的空间、两者的正交补。把剩余格点单列。先对整个父窗速度场分解，再截取中段送入同一空间传播器。该分解只描述速度方向；这些源记录未提供独立的压力观测。在严格有效网格上，离线给出真正的父窗误差后，正交补在两组起点的第二、五、九窗均贡献最多。用实际较早的已发布修正驱动相同算子，各部分没有稳定恢复该量级的收益。[逐起点与阈值汇总](results/full_residual_gradient_subspaces_summary.csv) · [分量加和与正交核验](results/full_residual_gradient_subspaces_audit.json)

| 子窗 | 源起点种子 | 内部梯度（百分点） | 边界梯度（百分点） | 正交补（百分点） |
|---|---:|---:|---:|---:|
| 2 | 42 | 1.56 | 0.32 | 3.94 |
| 2 | 7 | 0.96 | -0.01 | 2.70 |
| 5 | 42 | 0.66 | 0.17 | 3.81 |
| 5 | 7 | 0.80 | 0.03 | 3.93 |
| 9 | 42 | 1.29 | -0.00 | 3.44 |
| 9 | 7 | 0.56 | 0.22 | 3.88 |

```bash
source env.sh
python -m error_transfer.full_residual_gradient_subspaces
```

### 局部旋转波形能预测多远

在 16×32 粗网格上，用两个波长、三个方向的空间滤波器提取局部旋转波形。给模型连续 20 帧实测波形，用实测速度监督其预测随后的十帧窗内波动。两次训练均使用 7 个源 Re 的 34 个文件，直接在另外 3 个源 Re 的 12 个文件上评分。表中的降幅以预测零波动为基准，按 Re 等权计算。对照模型在训练和评分时均打乱输入的 20 帧，所有距离的降幅绝对值都低于 0.03%。[实现](full_residual_local_phase.py) · [种子 42 逐起点结果](results/full_residual_local_phase_ordered_42_records.csv.gz) · [种子 7 逐起点结果](results/full_residual_local_phase_ordered_7_records.csv.gz)

| 实测历史与目标之间的空隔 | 种子 42 | 种子 7 |
|---|---:|---:|
| 0 帧 | 48.51% | 48.76% |
| 5 帧 | 24.32% | 24.58% |
| 10 帧 | 11.91% | 12.05% |
| 30 帧 | 0.87% | 0.90% |

再检验这些波形能否改善下一窗。固定强 Corrector 的实际历史和当窗预测，用同一空间算子传播上一窗中段最后十帧的旋转波形。增益是加入该估计后额外减少的 MSE，以强 Corrector 第 21–200 帧全场 MSE 为分母。使用初始 20 帧的估计只贡献 +0.002、+0.001 个百分点；使用离父窗目标最近的已发布历史贡献 +0.002、−0.004 个百分点。离线提供紧邻的实测历史时为 +0.681、+0.684 个百分点。直接提供父窗目标波形可恢复 3.170 个百分点，只替换相位为 0.445，只替换幅值为 0.005。后三项共用实测波形和传播器。弱点在于后窗可用历史对所需相位的估计。[种子 42](results/full_residual_phase_distance_ordered_42_summary.csv) · [种子 7](results/full_residual_phase_distance_ordered_7_summary.csv)

### 细尺度速度的相对相位与粗尺度残差

从同一空间裁片提取 12 个低频波矢 k，取不重叠高频带内相差 k 的两个速度模态。用其中一个模态乘另一个模态的复共轭，得到随低频目标一起平移的复数特征。读出直接拟合强 Corrector 的实测低频速度残差。训练、评估文件沿用上述源 Re 划分；每种起点种子在每文件选取四个起点。以下是固定强模型轨迹时，窗内波动修正对第 21–200 帧全场 MSE 的贡献，正值表示改善。空间变换在固定裁片上采用周期延拓。[实现](full_residual_frequency_interactions.py) · [频带泄漏、平移和交换时刻核验](results/full_residual_frequency_interactions_audit.json)

| 提供的细尺度速度 | 读出特征 | 起点种子 42 | 起点种子 7 |
|---|---|---:|---:|
| 同期实测 | 线性项及能量 | +2.58% | +2.34% |
| 同期实测 | 再加入错配波矢的乘积 | +3.49% | +2.97% |
| 同期实测 | 再加入正确波矢的同期乘积 | +4.34% | +3.78% |
| 同期实测 | 正确配对，加四帧时滞的对称项 | +4.76% | +4.02% |
| 同期实测 | 正确配对，加四帧时滞的对称项和反对称项 | +4.85% | +4.20% |
| 提前一整窗的实测速度 | 相同完整读出 | −1.22% | −1.09% |
| 同次原生 DiPred 预测 | 相同完整读出 | −1.00% | −1.32% |
| 强 Corrector 已发布速度 | 相同完整读出 | −1.31% | −1.60% |

正确配对在两组起点上都优于错配，时间反对称项在对称项之外贡献 0.09、0.18 个百分点。使用同期实测速度时，窗均值修正另贡献 −0.45、+0.27 个百分点。同期实测速度只用于离线检验；实际单轨迹预测提供的细尺度模态未恢复这一收益。当前默认继续使用已验证的强 Corrector。[两个起点种子的分工况与分量结果](results/full_residual_frequency_interactions_42_summary.csv) · [种子 7](results/full_residual_frequency_interactions_7_summary.csv)

从 `Corrector-no-gt` 运行，使用仓库已有的空间传播器权重和原始源数据。第一条 Python 命令生成或校验四组源轨迹缓存。

```bash
source env.sh
mkdir -p .cache/error-transfer
python -m error_transfer.full_residual_smoother_data
python -m error_transfer.full_residual_local_phase
python -m error_transfer.full_residual_phase_distance
python -m error_transfer.full_residual_frequency_interactions
```

### 单条去噪轨迹中的跨物理帧响应

原去噪器按高斯加噪状态预测干净速度。在精确条件均值的假设下，把对加噪状态的导数乘以 `(1−abar)/sqrt(abar)` 可得条件协方差。本实验在原四次调用中的标签 33 保留计算图，检验实际网络能否提供有用的方向。六个细尺度波矢分别投影到四段五帧均值，实部和虚部各反传一次。对每个波矢，读取与目标低频波矢相差相应位移的细尺度导数。训练标签直接使用实测速度相对已发布速度的残差。[高斯条件均值的导数恒等式](https://arxiv.org/abs/2104.01883) · [计算与对照](full_residual_denoiser_covariance.py)

每组源起点包含 46 文件、184 条轨迹，保留原始零起点和每窗四次去噪，只检查第二、五、九窗。读出在 7 个源 Re 拟合，在另外 3 个源 Re 评分。同一输入的抽查中，保留计算图的原生速度与普通调用逐位相同，已知秩一算子的导数重建相对误差为 1.47×10⁻⁷。在 48 维实数投影上，雅可比矩阵的反对称部分约占 Frobenius 范数的 5.6%。同文件换一个起点后，矩阵的相对变化平均为 1.82%、1.68%。相对同时使用最终速度和该步干净速度的读出，加入这些导数给窗内波动带来的全窗 MSE 改善分别为 +0.006、−0.044 个百分点。六个波矢只是原细频带的一个子集。每个检查窗口额外计算 48 次向量与雅可比矩阵的乘积，批量 4 折算每例约 15 毫秒。[两组起点的数值核查](results/full_residual_denoiser_covariance_step33_s42_audit.json) · [读出结果](results/full_residual_denoiser_covariance_step33_s7_summary.csv)

进一步将前十帧的空间误差分为均值、时间斜率和剩余波形，直接通过同一次去噪导数向后十帧传递。输出与输入的物理帧完全分离。下表按强 Corrector 在上述三个窗口的全场 MSE 归一，只有后半窗接受修正。每一项都包含相同的已发布速度基准方向。

| 前十帧提供的信息 | 后十帧使用的方向 | 种子 42 | 种子 7 |
|---|---|---:|---:|
| 实测早段误差 | 直接在时间和邻近空间位置间传递 | +4.595% | +4.393% |
| 实测早段误差 | 再加入本起点去噪导数 | +6.309% | +5.972% |
| 实测早段误差 | 再加入同文件另一起点的去噪导数 | +6.314% | +5.951% |
| 已发布速度减去原生速度 | 直接传递 | +0.132% | −0.233% |
| 已发布速度减去原生速度 | 再加入本起点去噪导数 | +0.125% | −0.176% |

两组起点都支持一个跨帧传播方向，也都保留了互换导数后的大部分收益。新增价值依赖输入的误差方向，当前实验未发现给每个起点单独计算导数的稳定优势。每组源起点核对了 7,360 次样本级原生调用，单个向量与雅可比矩阵的乘积在批量 4 时约耗时 1.11 毫秒。[实现](full_residual_denoiser_messages.py) · [种子 42](results/full_residual_denoiser_messages_s42_summary.csv) · [种子 7](results/full_residual_denoiser_messages_s7_summary.csv)

### 移动观测特征能否改善早段误差估计

把初始二十帧分成四段，卷积网络从各段提取空间特征，再学习为当前预测时距移动采样位置。使用连续实测源序列直接训练接下来十帧的速度均值和波动。相同参数量的对照在固定位置取特征，另对移动模型执行位移清零和反向干预。两个独立训练种子的留出源波动 MSE 相对零波动的降幅如下。[实测速度训练](full_residual_motion_state.py) · [位置干预和逐时距](results/full_residual_motion_state_moving_42_summary.csv)

| 实测历史后的空隔 | 移动位置 42 / 7 | 固定位置重训 42 / 7 |
|---|---:|---:|
| 0 帧 | 46.35% / 46.55% | 48.49% / 48.89% |
| 10 帧 | 16.01% / 16.70% | 12.42% / 12.31% |
| 20 帧 | 3.79% / 4.33% | 1.16% / 1.06% |
| 40 帧 | −0.17% / −0.18% | −0.49% / −0.64% |

在强 Corrector 实际发布的各窗上，把早十帧实测误差与晚十帧实测误差直接配对，拟合跨时间、跨九个空间邻点的速度映射。初始观测得到的运动估计经过这条映射，在已有晚段直接估计之外，第 21–200 帧只贡献 −0.003、+0.003 个百分点。对同一起点重新提供真正的早十帧误差，则贡献 20.08、20.02 个百分点，其中晚十帧内部的时间波动分别贡献 7.03、7.02 个百分点。两项真值干预共用同一传播器和同批轨迹，只更换用于比较的运动估计器。直接提供当前窗之前二十帧实测观测，仅用于测量观测距离的影响，晚段直接估计贡献 8.32、8.57 个百分点。部署可见的已发布历史对应 0.044、0.043 个百分点。移动位置的物理预测收益集中在短时距。[同历史传播对照](results/full_residual_motion_messages_moving_42_summary.csv) · [第二次训练](results/full_residual_motion_messages_moving_7_summary.csv) · [单次估计成本和采样梯度](results/full_residual_motion_state_audit.json)

### 哪些有符号的早段误差值得估计

对早、晚两个不重叠的十帧分别去时间均值。用四个非零时间余弦模态和 6×12 个空间余弦模态编码两分量速度，在七个源 Re 上对早段误差作正则化白化，按对晚段剩余波动的解释能力排序。使用另一组源起点拟合标量增益，三个留出源 Re 独立评分。已有方向包括原生与强模型的晚段速度，以及预测真实早段波动为零时所产生的误差方向。以下数值为新增方向对第 21–200 帧全场 MSE 的额外改善，只有每窗后十帧的波动接受修正。[实现和训练入口](full_residual_predictive_coordinates.py)

| 早段状态 | 种子 42 | 种子 7 |
|---|---:|---:|
| 实测前 4 个坐标 | +3.900% | +3.538% |
| 实测前 16 个坐标 | +5.216% | +4.944% |
| 实测前 64 个坐标 | +5.517% | +5.124% |
| 前 16 个坐标只保留正确符号，幅值固定为源均值 | +3.085% | +3.208% |
| 保留幅值，以源数据的平均符号确定方向 | +0.020% | +0.012% |
| 把早段实测波形的物理帧反序，取 16 个坐标 | +0.231% | +0.157% |
| 换同文件另一起点的 16 个实测坐标 | +0.019% | +0.017% |
| 神经网络从部署输入估计 16 个坐标 | +0.010% | −0.015% |

神经网络读入初始历史、上一窗发布、当窗原生与强模型速度，用实测早段物理波形的投影训练。已发布速度的已知投影在预测时解析扣除。有序版和使用共同随机帧排列重训的同容量版均未得到可重复的独立收益；有序版在留出源工况上的加权符号命中率为 49.2%、48.6%。[种子 42](results/full_residual_predictive_coordinates_s42_summary.csv) · [种子 7](results/full_residual_predictive_coordinates_s7_summary.csv)

### 同一物理态在两次独立拟合中是否一致

两组起点拟合出的第一条晚段方向差异较大。将前四条合起来，两组晚段子空间的主夹角余弦平方均值为 0.956。四维空间中，78.1%–78.8% 的平方能量落在下游 11 列，81.2%–81.4% 落在十帧中最低的非零时间余弦模态。早段提取方向在普通欧氏度量下的四维重合度为 0.454，两次拟合在早段最后一帧均有 36%–37% 的平方能量。上述比例描述基向量的位置，不能直接替代删除相应区域的误差干预。[模态几何](results/full_residual_coordinate_evolution_geometry.json) · [逐位置和时间模态](results/full_residual_coordinate_agreement_profile.csv)

在相同实测输入上，用独立于两个算子拟合起点的源记录对齐坐标轴。对留出源工况中的相同早段误差，四维对齐可解释另一组坐标能量的 85.8%，两组还原出的晚段速度方向余弦为 0.921；把其中一个换成同文件另一起点，方向余弦为 −0.128。由此可以固定一个在两组物理记录上可重复检测的晚段目标。[同输入与错起点对照](results/full_residual_coordinate_agreement_summary.csv)

再沿实测序列滑动十帧窗口，在每个合法初始二十帧中得到六个四维状态，直接拟合不同预报距离的联合演化。两组算子在三个留出源 Re 上，对紧邻的实测物理坐标相对预测零波动的 MSE 降幅为 15.54%、16.27%；隔五帧仅 2.36%、1.51%，隔二十帧为 −2.56%、−2.88%。在强模型的相同轨迹上只使用初始观测，四维演化对第 21–200 帧全场 MSE 的独立贡献为 −0.022、−0.017 个百分点。下一步聚焦下游慢变化前的短时驱动，测量哪些上游位置和哪些早段时刻能解释这个固定目标，同时用同文件错起点与只保留幅值作对照。[物理状态随时距的变化](results/full_residual_coordinate_evolution_s42_physical_summary.csv) · [另一组起点与可用历史的比较](results/full_residual_coordinate_evolution_s7_summary.csv)

从 `Corrector-no-gt` 运行。各神经训练保留优化器、学习率和随机状态；闭式拟合保存系数。本阶段新增实验全部使用源工况，以实测速度构造监督。以下命令使用原始训练数据与仓库已有的强 Corrector 权重。

```bash
source env.sh
mkdir -p .cache/error-transfer
python -m error_transfer.full_residual_smoother_data
python -m error_transfer.full_residual_denoiser_covariance
python -m error_transfer.full_residual_denoiser_messages
python -m error_transfer.full_residual_motion_state
python -m error_transfer.full_residual_motion_messages
python -m error_transfer.full_residual_predictive_coordinates
python -m error_transfer.full_residual_motion_state_audit
python -m error_transfer.full_residual_coordinate_evolution
python -m error_transfer.full_residual_coordinate_agreement
```

### 窗内第 9 到第 10 帧的误差变化能解释多少晚段误差

固定此前从源数据提取的四个晚段误差方向。仅改变早十帧所用的位置、时段和符号信息，在相同的强 Corrector 轨迹上修正每窗的晚十帧。源数据的 34 个文件（7 个 Re）用于拟合，另外 12 个文件（3 个留出源 Re）用于评分。两组起点分别用种子 42 和 7，每个文件各取四个起点。下表给出相对于原强 Corrector 第 21–200 帧全场 MSE 的额外降幅，正值表示改善。计算时先在文件内平均窗口与起点，再平均同一 Re 的文件，对各 Re 的增量与基线 MSE 分别等权平均后取比。[第一组起点](results/full_residual_local_drivers_s42_summary.csv) · [第二组起点](results/full_residual_local_drivers_s7_summary.csv)

| 早段信息 | 种子 42 | 种子 7 |
| --- | ---: | ---: |
| 中段和下游，完整十帧的真实误差波动 | 3.925% | 3.525% |
| 中段和下游，第 1 到第 2 帧的真实误差变化 | 1.101% | 0.847% |
| 中段和下游，第 9 到第 10 帧的真实误差变化 | 3.861% | 3.473% |
| 仅上游，第 9 到第 10 帧的真实误差变化 | −0.008% | −0.031% |
| 中段和下游，同一变化仅保留幅值 | 0.006% | 0.001% |
| 中段和下游，换成同文件另一起点的变化 | −0.008% | −0.048% |
| 中段和下游，从初始 20 帧估计同一变化 | −0.007% | −0.034% |

在 Re 11420、17812、24204 上，中段和下游第 9 到第 10 帧的实测误差变化分别贡献 1.27%、5.24%、3.66%（种子 42）和 1.42%、5.02%、3.07%（种子 7）。这些数字度量可用真实误差信息时的作用，部署时只有初始 20 帧观测。

### 从初始观测识别频率和局部动力学

用同一实测记录互不重叠的两半做频谱诊断。一半确定频带和空间振型，另一半只从 20 帧前缀估计当时的相位和幅值。所选三个频带占考察频段内目标增量能量的 85.96%、85.52%。距最后观测 10 帧时，预测与实测增量的方向余弦为 0.466、0.448；距最后观测 30 帧时降为 0.031、0.024。仅用训练工况确定共享频率，再由初始观测外推相位，对第 21–200 帧全场 MSE 的独立改善为 +0.015%、−0.080%。[频谱与相位随时距的变化](results/full_residual_driver_spectrum_s42_physical_summary.csv) · [第二组起点的同历史修正](results/full_residual_driver_spectrum_s7_summary.csv)

局部动力学网络直接用实测速度训练。它从初始 20 帧的六个转移估计八个空间趋势场的系数。为测量动力学本身的精度，在距初始前缀 120 帧处提供一对实测速度，随后连续预测。相对零速度增量，第 1 步增量 MSE 降低 60.59%、60.83%，第 10 步降低 25.83%、26.88%，第 20 步降低 3.49%、5.07%。同架构仅用前缀特征直接估计系数时，第 20 步为 5.78%、4.72%，逐记录拟合系数的优势未在两个种子中重复。每组均训练 1200 次更新，保存了损失曲线、推理权重、优化器与随机状态。[逐步预测和错配对照](results/full_residual_prefix_law_adapt_42_physical_summary.csv) · [直接估计系数的对照](results/full_residual_prefix_law_context_7_physical_summary.csv)

将网络预测的下一帧速度增量减去强 Corrector 已发布的增量，得到一个推理时可计算的有符号差值。按已发布速度沿流向传递该差值，两种记忆衰减系数按物理帧计为 0.65 和 0.93。在留出源工况的共同历史上，第 21–200 帧 MSE 分别增加 0.155%、0.135%；记忆留在原空间位置时分别降低 0.034%、0.009%。进一步只替换网络读入的相邻两帧，用实测速度对估计第 9 到第 10 帧的增量，同一目标的额外收益为 3.930%、3.634%；用强 Corrector 发布的速度对时为 +0.001%、−0.008%。物理增量预测依赖相邻速度的准确性。当前实验还没有给出该传播器在自身轨迹上的开发结果。[传播方向与记忆对照](results/full_residual_defect_transport_s42_summary.csv) · [第二组起点的传播结果](results/full_residual_defect_transport_s7_summary.csv) · [输入速度对照](results/full_residual_defect_transport_s42_driver_summary.csv) · [第二组起点的速度对照](results/full_residual_defect_transport_s7_driver_summary.csv)

在 `Corrector-no-gt` 下运行。已有模型权重上传在 `error_transfer/weights/`。第一条 Python 命令可从原始源数据重建后续检验所用的强模型轨迹缓存。

```bash
source env.sh
mkdir -p .cache/error-transfer
python -m error_transfer.full_residual_smoother_data
python -m error_transfer.full_residual_local_drivers
python -m error_transfer.full_residual_driver_spectrum
python -m error_transfer.full_residual_prefix_law
python -m error_transfer.full_residual_defect_transport
```

## 先前的受限增量实验 · 2026-12-02

这一阶段直接用实测速度与同一单轨迹强 Corrector 的预测之差作为监督，下一窗接收模型自己的状态。以下涉及概率教师与学生的数字保留为此前实验记录。[当前研究计划](PLAN.md)

### 固定强 Corrector 后的两项直接监督实验

线上入口继续使用 `Forecast("corrected", 42)`。下表是 12 个开发文件、3 个 Re 的自主闭环结果，指标为第 21–200 帧相对该入口的 MSE 降低百分比。每个文件先平均两个起点，同一 Re 内文件等权，最后三个 Re 等权。42、7 是两个源拟合种子，873 是单轨迹高斯采样的独立噪声设置。所有方法的第一窗与强参照相同。

| 方法 | 零起始噪声，拟合 42 / 7 | 高斯起始噪声 873，拟合 42 / 7 |
|---|---:|---:|
| 按实测剩余误差的符号训练跨窗网络 | +0.00284% / −0.02587% | +0.00728% / −0.02341% |
| 按实测误差绝对值加权符号损失 | −0.00266% / −0.01325% | 未测 |
| 保持格点均值与波动能量，传入上一窗实际施加的修正 | +0.04930% / −0.00170% | +0.12210% / +0.01299% |

普通符号模型零噪声下的方向命中率分别为 51.05%、50.85%，但后者在相同发布历史上使 MSE 增加 0.03627%。误差加权同样缺乏独立收益。仅使用首窗状态、对传递置信度改用等权、固定清空及重训无序的比较都列入开发表。普通符号模型在第 201–400 帧的零噪声改善分别为 +0.00786%、−0.02264%，加权模型为 +0.00180%、−0.01314%。这两种符号目标都未成为默认方法。[误差符号实验与逐工况结果](results/residual_sign_development.csv)

时序实验在每个速度分量、每个空间格点上旋转 20 帧的去均值波形。用源文件真实速度与当窗强预测的差异拟合旋转方向，在另三个源 Re 上定标角度。输入含当窗预测及其相对原始主干的修正，传递版另加入上一窗实际施加的修正。每个实验沿自己的发布结果滚动。固定能量限制作用于当窗，前窗修正仍会通过反馈改变后窗基准。第一组零噪声实验中，闭环改善 +0.04930%，当窗方向直接贡献仅 +0.00193%，仅用当前窗也有 +0.05032%。高斯起点两次直接贡献分别为 +0.08367%、+0.01230%。相对重训乱序，传递版分别领先 0.06567、落后 0.03756 个百分点（以强参照 MSE 为分母）。延伸到第 201–400 帧，零噪声下有序传递的改善为 +0.02648%、−0.00056%。这些对照尚不能支持帧序的独立贡献。本轮只在源强模型历史上拟合该旋转，开发使用自己的闭环历史，尚未在新工况上确认。[时序实现](temporal_orientation.py) · [开发配对表](results/temporal_orientation_development.csv)

A100、单样本、200 帧，格点时序旋转的端到端中位耗时为 106.3 毫秒，同次强参照为 102.5 毫秒。额外 2,401 个系数，峰值已分配显存约增加 0.93 MiB。在零与高斯起点分别核对，十窗均反馈自身输出，每条轨迹调用原生去噪器 40 次。在另外复核的全部 42 张开发逐窗表中，格点窗均值差的最大绝对值为 5.96×10⁻⁸，格点波动能量差为 4.66×10⁻¹⁰。[时序数值核验](results/temporal_orientation_audit.json) · [端到端计时](results/temporal_orientation_cost.json) · [符号模型计时](results/residual_sign_cost.json)

### 相邻五帧的误差符号有相关，尚未带来稳定的传递收益

将每 5 帧速度投影到一个零均值线性趋势，再取 4×4 空间平均。按源文件实测的相邻趋势误差符号对学习联合分布，并按当段预测与强修正的趋势分组。推理仅传递上段的符号概率，以条件有符号均值重建当段速度修正。两次拟合各使用 31 个源文件，在另 15 个源文件、3 个完整 Re 的强模型共同历史上检验第 21–200 帧。以下是施加修正的直接效果，尚未作开发闭环验证。

用联合符号分布给留出源实测符号对评分，相对相同边际分布的独立模型，每对平均对数似然分别提高 0.01379、0.01360 nat。将预测出来的概率持续传递，MSE 比强参照降低 0.01029%、0.00969%。与只看当段的同参数模型相比，改善分别为 +0.000073、−0.000114 个百分点。加入同一次 DiPred 的去噪时间标签 33 相对最终输出的差异后，两次有序版收益降至 0.00497%、0.00443%。这里检验的仅是该分箱方式与该内部特征。把上段的符号概率沿预测速度移至下游，在两次源拟合中均落后于清空窗边界，差 0.00131、0.00172 个百分点。保留强 Corrector，下一项候选直接建模有符号连续速度增量及其误差传播。[直接监督实现](measured_transition.py) · [源文件逐工况汇总](results/measured_transition_summary.csv)

```bash
source env.sh
for seed in 42 7; do
    python -m error_transfer.measured_transition --seed "$seed"
    python -m error_transfer.measured_transition --seed "$seed" --transport
done
python -m error_transfer.measured_transition_summary
```

## 2026-12-02 研究快照

**当前默认方法仍用单轨迹 DiPred 加有序源残差模态及速度、提前量校准的 Corrector**（代码入口 `Forecast("corrected", 42)`）。给定最初 20 帧实测速度，每窗一次生成 20 个物理帧，将修正结果反馈给下一窗。原采样器每窗调用去噪网络四次，时间标签为 99、66、33、0。速度网格为 32×64，物理采样间隔 0.02 秒，200、400、800、960 帧分别对应 4、8、16、19.2 秒。此处的默认零起始噪声和另外配对评测的高斯起始噪声均每窗运行一条轨迹。[推理入口](single_forecast.py) · [原采样器调用核对](results/single_diffusion_calls.json)

| 研究问题 | 配对结果 | 当前判断 |
|---|---|---|
| 已有校准能作为多强的参照？ | 已用的 NACA 与外部 16 文件，第 21–200 帧相对上一层强修正的 MSE 下降 0.390%、0.050%。相同数据上，仅初始化版本又分别领先 0.075%、0.074%。 | 新候选必须单独超过这一固定参照，并分离首窗与后续贡献。 |
| 上一轮概率传播核是否有独立增益？ | 外部 16 文件上，两组源拟合的第 21–200 帧 MSE 改善为 +1.550%、−0.232%。正向结果中，同历史有符号增量实际增加了 7.70×10⁻⁷ 的 MSE。 | 累积收益主要经反馈改变窗均值，尚无法归因到当前帧间方向。 |
| 一条轨迹的内部解码特征能否预报剩余误差？ | 对最后一层输出舍去的局部方向取相邻窗口之差，去掉窗均值和预测幅值方向。零起点开发闭环改善 +0.0451%、+0.0056%；高斯起点 873 为 −0.0831%、−0.0216%。 | 有小的、依赖采样设置的信号。A100 的 H200 中位耗时 96.0 → 101.9 毫秒，去噪网络均调用 40 次。 |
| Diffusion 的概率响应能否跨窗预测有符号误差？ | 同源历史用正负噪声离线配对，父窗分别修正，子窗固定零噪声。两个起点重复中，平均响应的方向在三个留出源 Re 上直接降低子窗 MSE 0.0565%、0.0473%。Re 16534 两次均变差。 | 该离线信号值得区分来源。传递父窗平均偏移的方向为 +0.0462%、+0.0319%；单独的非线性弯曲项为 +0.0098%、+0.0076%。这些分项各自从源文件定标，其百分比不可相加。 |
| 概率教师能否蒸馏回单轨迹？ | 学生按四个五帧段、两个速度分量估计父窗联合协方差，下一窗预测剩余误差方向。开发第 21–200 帧，零起点联合版 +0.0045% / -0.0000%，固定帧间相关矩阵版 +0.0056% / +0.0051%；高斯起点 873 分别为 +0.0095% / -0.0000%、+0.0106% / +0.0077%。 | 在第二次拟合中，源校准将联合版增益选为零。固定强 Corrector 仍作默认，条件化相关与可信度的独立贡献尚待证实。 |

表中正值表示 MSE 降低，成对的拟合结果按源起点种子 42、7 排列。开发统计先在文件内平均起点，再在 Re 内平均文件，最后给每个 Re 相同权重。离线教师只在源文件检验；蒸馏学生单独在开发集 12 个文件、3 个 Re 上按自己的输出滚动。最新学生覆盖零起点 H400 和高斯起点 H200。此轮未打开其余 20 个符合筛选条件的外部文件。当前最能区别机制的后续问题是，单轨迹能否估准上一窗要传出的**有符号平均偏移**，并在第二窗以后持续超过只用当窗速度的同类读出。[已有参照](results/single_diffusion_effects.csv) · [历史闭环分解](results/transport_feedback_effects.csv.gz) · [开发闭环逐工况表](results/decoder_development.csv) · [帧间干预，种子 42](results/even_frame_effect_s42.csv) · [种子 7](results/even_frame_effect_s7.csv)

协议沿用 20 帧观测、每窗发布并反馈自己的 20 帧。翼型开发含 12 条记录、3 个 Re，受迫圆柱开发含 15 条记录、2 个 Re。先平均每条记录的起点，再在每个 Re 内平均记录，最后各 Re 等权。不同起点共享工况，种子 42 的结果只用于开发。此前翼型及受迫圆柱的历史确认集均已有使用史。目前下列开发比较只读取训练和开发流场。

| 假设及判别 | 受迫圆柱 FNO，1–200 帧 MSE | 翼型 DiPred，1–200 帧 MSE | 下一项决定 |
|---|---:|---:|---|
| 提前五帧起报的主干修订量可以预测误差。比较全局有序回归与保留分布的无序回归。 | 0.001617 / 0.001697 | 0.0003283 / 0.0003214 | 两者均落后于简单修正。根据相似源轨迹选择局部误差。 |
| 在邻近训练片段中联合迁移整段有符号残差。对照有序、无序及只加块内波动。 | 0.001114 / 0.001120 / 0.001103 | 0.0002941 / 0.0002937 / 0.0002944 | 圆柱波动项有小幅收益，翼型有序优势未成立。保留完整路径作为比较。 |
| 按空间频带学习复数时空响应。 | 首窗 0.0002344，强修正 0.0002777。361–400 帧升到 0.04399。 | 361–400 帧 0.001676，强背景 0.0003379。 | 同一起点生成两种预测历史，强制两者的残差变化与预测基准变化抵消。 |
| 成对历史约束，使用初始频谱和合法参考限制增量幅值。 | 有序 0.001678，无该约束 0.001397，简单交接 0.001128。361–400 帧有序改善至 0.002152。 | 固定半幅神经修正为 0.0002894，普通背景 0.0002947。两者作为不同基线。 | 圆柱的长期放大减轻，200 帧仍不如简单修正。改为局部时间位移，并以多窗实际轨迹损失训练。 |

时间位移试验使用主干和参考在每个预测帧前后 1、4、8 个采样点的场差。每窗估计一组空间系数，修正表示为这些差的线性组合，与平均场、逐帧幅值校准一起拟合。跨窗训练每次展开三窗，每 80 次优化刷新完整 400 帧历史。对照包括相同参数量的纯对称邻域和重新训练的无序输入。同一系数反号隔离方向。源训练前缀的数值核对见 [后窗损失对前窗的梯度](results/window_gradients.json)。此处的时间差特征不提供未来实测。

## 复现

从 Corrector-no-gt 目录运行。数据、冻结主干和参考资产沿用目录内原有的复现流程。FNO 主干种子与本轮起点及修正头训练种子分别记录。开发的逐窗文件保留每一帧的 MSE 和块内均值、波动及内积；窗口编号 t 从零开始。

```bash
source env.sh
python -m error_transfer.study fit forced
python -m error_transfer.study score forced --arms native strong mean open reference ordered unordered gap_unordered no_shadow reverse ordered_first
python -m error_transfer.neighbors fit forced
python -m error_transfer.neighbors score forced --arms local invariant level ac reverse first
python -m error_transfer.response fit forced
python -m error_transfer.response score forced --arms ordered unordered real_fit reverse real_only level ac first
python -m error_transfer.paired fit forced --arms ordered unordered plain independent
python -m error_transfer.paired score forced --arms ordered unordered plain independent reverse uncapped half base first
python -m error_transfer.check_gradient
python -m error_transfer.lag_filter fit forced --arms signed symmetric invariant
python -m error_transfer.lag_filter score forced --arms signed symmetric invariant reverse
python -m error_transfer.summary error_transfer/results/forced_dev_400_42.csv.gz
```

翼型将域名换为 `dipred`，首项基线只使用 `native strong mean`。固定半幅比较用 `paired score dipred --arms base`。局部残差库需保存与训练来源配套的 POD 和轨迹，辅助信息及其检索开销属于模型成本。

## 受迫圆柱上的后续判别

初始窗的宽频时空修正确实能改善之后的自由推进。在相同条件轨迹估计器上，仅改变最初一次发布，正确顺序、重新训练的无序、反转修正序列及零增量的 1–200 帧 MSE 分别为 0.0010861、0.0010940、0.0011486、0.0011156。第 361–400 帧四者收敛到约 0.0022525。在当前实现中，后期中心更依赖固定的源参考，不能将这项初始化收益解释为远期仍能识别瞬时相位。

- 峰值频率与三阶谐波拟合解释受迫训练记录的 44%–94% 的 16 模态速度波动能量。利用初始观测及第一次神经预报匹配源相位后，沿径向和切向投影整窗的参考差。开发 400 帧 MSE 为 0.001574，简单交接为 0.001721，重训无序为 0.001555。长期收益尚无法归因于切向修正。
- 对短时间的源轨迹延续，比较 4 个连续五帧区间的联合误差回归及逐区间拟合。受迫圆柱 200 帧分别为 0.001111 与 0.001096，完整的时间协方差在这个读出中没有独立净收益。
- 给每个训练文件拟合从初始观测和首个模型预报到各未来提前量的条件均值。仅拟合 12 个输入坐标，未来场使用 16 个空间模态。将只使用初始条件的路径与每窗重估的增量分开测量。前者在按 Re 留一的四个训练主干副本上校准后，开发 1–200、161–200、1–400 帧 MSE 分别为 0.001087、0.001467、0.001533。每窗重估在相同训练条件下使 200 帧 MSE 升至 0.001257。模型副本只在离线校准时使用。主干种子 42，训练副本仍按原 750 步课程。
- 按多个源轨迹对预测修正的方向一致程度给每个模态赋权，与仅幅值和仅提前量的同宽回归比较。三者的 1–200 帧 MSE 分别为 0.001220、0.001164、0.001192。这一规则尚无独立价值。
- 初始修正的跨时传递直接从训练记录估计。将源记录首窗实测和其条件均值之差投影到十个方向，拟合后续各提前量的剩余量。在应用中传入首窗**预测**与条件均值之差。加入该项后，受迫开发 1–200 帧的配对点估计只从 0.001135 降到 0.001134。当前重估的主干分歧反而稀释了初始化收益。

时滞条件估计沿用湍流条件速度场估计与线性逆模型中的二阶统计思想。本轮的待检验部分是已发布窗口及后续主干重算如何改变这些关系。[Adrian，Conditional eddies](https://asu.elsevierpure.com/en/publications/conditional-eddies-in-isotropic-turbulence/) · [Penland 与 Sardeshmukh](https://journals.ametsoc.org/abstract/journals/clim/8/8/1520-0442_1995_008_1999_togots_2_0_co_2.xml)

```bash
source env.sh
python -m error_transfer.trajectory_gain bank forced
python -m error_transfer.trajectory_gain fit forced
python -m error_transfer.trajectory_gain score forced --arms joint separate shared misordered independent
python -m error_transfer.phase_transport bank forced
python -m error_transfer.phase_transport fit forced
python -m error_transfer.phase_transport score forced --arms joint diagonal unordered amplitude no_preview reverse no_phase independent
python -m error_transfer.conditional_path prototypes forced
python -m error_transfer.conditional_path bank forced
python -m error_transfer.conditional_path fit forced --arms ordered unordered no_preview anchor agreement magnitude stage_only flat_agreement
python -m error_transfer.conditional_path score forced --arms ordered unordered no_preview anchor agreement magnitude stage_only flat_agreement independent reverse
python -m error_transfer.crossfit
python -m error_transfer.conditional_path fit forced --arms ordered unordered anchor --crossfit
python -m error_transfer.conditional_path score forced --arms ordered unordered anchor reverse --crossfit
python -m error_transfer.pulse_probe forced
python -m error_transfer.innovation bank forced
python -m error_transfer.innovation fit forced --crossfit --arms ordered unordered no_carry no_pulse no_current
python -m error_transfer.innovation score forced --crossfit --arms ordered unordered no_carry no_pulse no_current reverse
```

## 受迫圆柱候选冻结

主候选每窗都计算原生主干。首窗在空间频带中估计有符号的联合修正。后续窗口用初始化和第一次主干预报检索训练轨迹的条件速度路径，保留 16 个速度模态，正交补的背景取匹配源记录的长期均值。每个速度通道分阶段拟合两个标量，分别乘当前整场参考与主干之差、初始化平均场与源背景在正交补内之差。在种子 42 的末阶段，两个通道的第一系数约为 0.750 和 0.741，发布场继续保留当窗主干。删除后续主干、开环使用原始主干历史、移除首次谱修正和重训无序时间输入均作为独立对照。

开发网格取两个 Re 的 15 条文件，每 420 帧开始一次 400 帧预报，共 135 次发布。种子 42 的 1–200 帧 MSE 分别为主候选 0.0010911、重新训练的无序 0.0011115、无后续主干 0.0012126、自主主干开环 0.0011291、之前的重训开环 0.0011485、简单交接 0.0011630。主候选和交接在 161–200 帧分别为 0.0015158 与 0.0015142。四个历史确认 Re 及全部比较已固定，文件内容列于 [确认清单](results/freeze_forced.json)。选模时未使用本轮模型在这些记录上的分数。

```bash
source env.sh
python -m error_transfer.projected means forced
python -m error_transfer.boundary_path first forced
python -m error_transfer.modal forced --crossfit
python -m error_transfer.compare_paths forced --arms modal_ordered_oof modal_unordered_oof modal_prior_oof modal_open_oof modal_no_pulse_oof native strong open
```

`first` 只拟合真实初始化的 20 帧边界响应，种子 42 的翼型独立重建与早期拟合的对应权重最大绝对差为零。强 FNO 的跨拟合只发生在离线标量校准，部署使用一个完整训练的冻结主干。其余数据、源原型和条件路径库的重建命令见前节。其他训练种子将 `--seed 7` 或 `--seed 109` 同时传给 `first`、`modal` 和评分命令。

## 受迫圆柱冻结模型的回放结果

冻结提交为 `05109e6`。30 个历史确认文件包含 4 个 Re，每个文件取 7 个起点，以相同的 20 帧观测连续预报 1200 帧。下面先在文件内平均，再在每个 Re 内平均，最后对 Re 等权。主干与修正器训练种子都是 42。

| 自主预报区间 | 当前修正器 | 重训无序 | 原生 FNO | 简单交接 | 仅初始化后参考 |
|---|---:|---:|---:|---:|---:|
| 1–20 | 0.0002185 | 0.0002313 | 0.0002605 | 0.0002605 | 0.0002185 |
| 1–200 | 0.0010442 | 0.0010818 | 0.0014777 | 0.0011890 | 0.0011313 |
| 161–200 | 0.0014736 | 0.0015361 | 0.0023288 | 0.0015492 | 0.0014703 |
| 1–400 | 0.0014469 | 0.0014904 | 0.0020988 | 0.0016813 | 0.0014936 |
| 1–800 | 0.0018741 | 0.0019044 | 0.0026336 | 0.0022726 | 0.0019003 |
| 1–1200 | 0.0019853 | 0.0020090 | 0.0030655 | 0.0024045 | 0.0020038 |

前 200 帧，有序对重训无序的 MSE 降幅为 3.48%，4 个 Re 全部改善，30 个文件中改善 25 个。修正器训练种子 7、109 的同项降幅为 3.02%、3.45%。保留种子 42 的修正器，换用 FNO 7、109 时，同项降幅为 3.86%、3.60%。主设置对简单交接的平均降幅为 12.18%，收益集中在 Re 7125、9843。Re 2625、5343 上简单交接更好，4 工况重抽样所得区间为 −7.25% 至 19.82%。主干种子 109 的前 200 帧对交接只改善 0.52%，161–200 帧变差 6.21%。

在完全相同的首窗平均场和匹配的波动能量下，正向、反号、仅匹配能量的首窗 MSE 为 0.000219、0.000257、0.000230。各起点间配对的首窗均值误差指标和预测波动能量差的最大值均低于 7×10⁻¹¹。这说明首次发布中包含可预测的有符号波动。第 161–200 帧，移除后续主干仍可以打平当前方法。长时域的额外收益不宜都解释为持续相位跟踪。该队列在以往工作中使用过，本次只支持方法冻结后对既有工况的复核。

A100、单条轨迹、200 帧的推理中位时间为当前方法 20.48 毫秒、原生 FNO 16.69 毫秒、简单交接 17.58 毫秒。主要部署资产包括原生 FNO 2.41 MB、初始类比检索库 6.92 MB、条件路径库 5.26 MB、源平均场 0.48 MB、首窗权重 54.8 kB 和阶段增益 1.2 kB。离线主干训练 16.87 秒，4 个额外主干副本共 59.44 秒，条件路径库拟合 18.81 秒，首窗系数 5.20 秒，五臂联合校准 27.12 秒。计时未覆盖全部数据制备及原型提取。翼型 DiPred 开发集仍以固定半幅修正更强，冻结的受迫圆柱结果只适用于其对应任务。

从仓库的 `Corrector-no-gt` 目录运行。输入数组用物理速度单位，两通道依次为 u、v，形状为 [批大小, 2, 20, 32, 64]，输出时间维为所指定的预测长度。

```bash
source env.sh
python -m error_transfer.forecast prefix.npy forecast.npy --horizon 200
python -m error_transfer.receipt verify forced
python -m error_transfer.paired_results forced --main modal_ordered_oof
```

其他校准种子用 `--seed 7` 或 `--seed 109`，固定修正器复查主干种子用 `--backbone 7` 或 `--backbone 109`。确认对照、原始逐帧误差和工况配对汇总分别见 [冻结清单](results/freeze_forced.json)、[逐起点记录](results/matched) 和 [汇总表](results/summary)。

翼型开发的局部协方差实验使用 8×8 重叠空间块、4 个五帧观测均值。由训练记录的复数时滞协方差估计各频带的持续偏差和短期扰动，同样训练打乱时间、仅实部和简单水平修正。3 个开发 Re 的 12 个文件、24 个起点上，有序、打乱、仅实部、简单水平以及原固定半幅策略的前 200 帧 MSE 依次为 0.00029068、0.00029102、0.00029081、0.00029097、0.00028943。相同顺序在 1–400 帧分别为 0.00029767、0.00029809、0.00029780、0.00029805、0.00029683。现阶段继续使用固定半幅作为翼型标尺。与有序估计相比，加入三个水平或振幅权重所带来的退化更大。下一步可固定原策略的背景与振幅，单独检验有符号的瞬态增量是否改善闭环误差。翼型的确认数据保留至开发结果足以选择方法后再用。

```bash
source env.sh
python -m error_transfer.local_covariance bank
python -m error_transfer.local_covariance fit
python -m error_transfer.local_covariance score --role dev --horizon 400
```

## 翼型初始观测中的持续偏差

保留原固定半幅策略的水平与振幅，仅重新拟合局部协方差的持续项与瞬态项。有序、重训无序、原固定策略的 1–200 帧 MSE 为 0.00028911、0.00028938、0.00028943。这个增量很小。

新的估计从初始观测减去匹配训练模板。把四段连续的五帧均值变换到重叠空间块的局部傅里叶系数，用源记录的时滞协方差估计这四个观测的共同偏差及其采样方差。仅将超出预期采样方差的部分作为持续偏差，其余部分按源记录跨时协方差预测。自主滚动时每窗计算实际主干及原固定半幅输出，再用每阶段、每通道两个系数校正其均值和波动。两个系数在 46 个源文件的 184 个起点上闭环拟合三遍。无序对照将四段观测的协方差及预测协方差在排列下平均，单独闭环训练。原主干输入仍保持真实帧序。排列这四段训练观测时，对照的持续场最大变化为 1.5×10⁻⁸，正确时序模型为 0.00245。

| 方法 | DiPred，1–200 | DiPred，161–200 | DiPred，1–400 | 同一翼型 FNO，1–200 |
|---|---:|---:|---:|---:|
| 纯主干 | 0.00035860 | 0.00045322 | 0.00047722 | 0.00033321 |
| 原固定半幅 | 0.00028943 | 0.00031588 | 0.00029683 | 0.00029874 |
| 新的有序估计 | 0.00028803 | 0.00031479 | 0.00029548 | 0.00029629 |
| 重训可交换对照 | 0.00028835 | 0.00031438 | 0.00029581 | 0.00029660 |
| 同容量简单均值对照 | 0.00029255 | 0.00032424 | 0.00029930 | 0.00030192 |

这些是 12 个开发文件在 0、400 起点的 24 次发布，按物理工况等权。单独使用可滚满 840 帧的 12 个初始起点，DiPred 有序、可交换与原固定半幅的 1–840 帧 MSE 为 0.00030107、0.00030128、0.00030470。FNO 使用原翼型训练源及现有种子 42 检查点，直接移用 DiPred 的修正系数。FNO 的开发收益主要来自高雷诺数工况。两个主干上，1–200 帧的排序贡献都小于相对固定半幅的总收益，DiPred 的 161–200 帧可交换对照更好。

时空协方差及观测采样误差用于有限观测的流速估计已有直接先例。本实验另外测量估计量在自主主干反馈中的净贡献。[Bretherton、Davis 与 Fandry，1976](https://www.sciencedirect.com/science/article/abs/pii/0011747176900012)

```bash
source env.sh
python -m error_transfer.local_covariance fit --arms locked_ordered locked_unordered
python -m error_transfer.local_covariance score --arms locked_ordered locked_unordered
python -m error_transfer.prefix_posterior screen --arms ordered exchangeable
python -m error_transfer.posterior_rollout fit
python -m error_transfer.posterior_rollout score
python -m error_transfer.posterior_rollout score --horizon 840 --layout grid
python -m error_transfer.posterior_rollout score --operator foil_fno --arms native flat previous_plus previous_center ordered exchangeable simple
```

## 翼型的持续偏差与首窗波动

初始观测匹配到三个训练模板后，将模板之间的速度场差作为可解释的持续偏差方向。在基于源时滞协方差的度量中，用初始四段观测估计这些方向的系数，再对剩余的局部偏差按有限采样方差收缩。训练模板、谱系数和四段观测由速度场直接获得。匹配源的时滞按观测与源的速度比换算。未使用目标文件名、迎角或 Re 作为输入。

在低、中、高三个开发 Re，单用该估计预测未来 200 帧平均场，其误差分别约为 0.000012、0.000015、0.000077。仅用原模板时为 0.000015、0.000013、0.000303。这是平均场诊断。把估计用于自主闭环时，8 个空间节点的区域校准得到以下 1–200 帧 MSE：条件化全局收缩 0.00028472、仅幅值 0.00028643、关闭全局收缩 0.00028423、使用训练前缀的每通道平均系数 0.00028219。后者的 161–200 和 1–400 帧分别为 0.00030706、0.00028937。训练源的全局系数约为 0.256 和 0.138。局部频带内的方差收缩继续使用。

在独立于闭环的偏差分量诊断中，使用原始条件化系数优于只看幅值；但基于训练源拟合幅值、速度、提前量与通道后，加入条件化系数使开发均方误差从 0.00005248 变为 0.00005280。闭环和分量诊断都不足以支持额外条件化全局系数的独立价值。

另外在 46 个源文件各抽 40 个前缀，直接学习首个真实未来与原固定半幅输出之间的波动残差。输入为末端 1、2、4、8 帧尺度的有符号差分及原主干修正后预测的四个非恒定时间系数。采用相同局部空间频带、时间预算与正则化重训抹去新增模块输入帧序的对照。读出只发布 7 个非恒定时间系数；最后再移除沿原发布波动的投影。24 个开发起点的首窗 MSE 为原固定半幅 0.00019951、有序 0.00019613、无序 0.00019944。去掉振幅方向后，等能量的正负修正为 0.00019611 和 0.00020767，二者首窗均值误差都为 0.00006735。三个 Re 分别比较也都是正向更好。这个结果只支持首窗波动方向，后续收益由可滚动模型检验。

```bash
source env.sh
python -m error_transfer.prefix_posterior screen --role fit --arms coherent
python -m error_transfer.gain_quality
python -m error_transfer.posterior_rollout fit --arms region_coherent region_coherent_exchangeable region_coherent_plain region_coherent_amplitude region_coherent_fixed
python -m error_transfer.short_response fit
python -m error_transfer.short_response screen
python -m error_transfer.short_response fit --seed 7
python -m error_transfer.short_response fit --seed 109
```

另按元数据登记了 16 条 RealPDEBench 翼型外部记录，每个名义 Re 一条，文件未出现在两个既有翼型确认列表中；相关 Re 仍有历史使用记录。预定每四帧取一帧以匹配原任务 0.02 秒间隔，采用 32×64 面积平均及 960 帧自由预报。登记仅访问文件标识、网格尺寸和时间坐标。[外部记录与选择规则](results/foil_archive_records.json)

## 翼型候选选定

候选在相同区域内融合三个物理量：源模板相对本窗主干修正均值的差、从观测估计的持续模板偏差、条件瞬态相对当前预测波动的差。八节点双线性插值、两个速度通道、四个阶段，共 192 个校准系数。首窗另从初始细时间尺度与当前模型预报估计有符号误差，发布与当前波动正交的增量。长时背景的全局系数固定为源训练均值。

在翼型 DiPred 开发 24 次发布上，主候选、重训可交换、固定半幅、旧方向修正和较强的逐区间增益方法，前 200 帧 MSE 分别为 0.00028158、0.00028226、0.00028943、0.00028921、0.00028851。主候选与固定半幅在 161–200 帧为 0.00030706 和 0.00031588；可交换对照为 0.00030684。故正确帧序的可分辨增益主要在初期。逐区间增益的独立入口重放与原轨迹的单窗 MSE 最大差为 1.5×10⁻¹⁰。

在同一候选上，反号、仅能量匹配、移除首窗波动修正的 1–200 帧 MSE 分别为 0.00028355、0.00028231、0.00028225。仅换成未经修正的历史连续驱动主干并在训练源重拟合，其 200 帧 MSE 为 0.00028153，几乎相同；延至 400 帧，反馈和开环的 MSE 分别为 0.00028906 和 0.00029354。12 个完整 840 帧开发起点上，主候选 MSE 为 0.00029562。将同一组权重移用到翼型 FNO，200 帧为 0.00029060，配套固定半幅为 0.00029874。仅根据开发数据选择区域版；16 个全局标量的版本在两个主要时间区间都更弱。确认集和外部队列另行评分。[开发选择](results/airfoil_development_choice.json)

单轨迹、200 帧、A100 的开发实测中，翼型 DiPred 固定半幅与主候选的中位延时分别为 155.25 和 161.23 毫秒。主候选在该主干上的完整部署文件约 25.40 MB。连续 200 帧实际发起 10 次主干调用，进入下一窗的历史与此前发布场逐元素一致。只在首窗使用主干的对照实际调用一次。正负波动干预的首窗均值和能量在单精度误差内匹配。[执行检查](results/selected_airfoil_invariants.json) · [计时与资产](results/cost)

```bash
source env.sh
python -m error_transfer.posterior_rollout fit --arms wave_coherent_fixed wave_coherent_fixed_exchangeable
python -m error_transfer.posterior_rollout fit --arms wave_region_coherent_fixed wave_region_coherent_fixed_exchangeable
python -m error_transfer.posterior_rollout score --arms wave_region_coherent_fixed wave_region_coherent_fixed_exchangeable
python -m error_transfer.check_foil
python -m error_transfer.select_airfoil calibrate
```

选择命令读取两种规模的原始 400 帧 DiPred 与 FNO 开发成绩及 840 帧 DiPred 成绩。相同的评分命令按需更换 `--arms`、`--operator foil_fno` 或 `--horizon 840 --layout grid`。种子复核重新拟合相应种子的首窗响应与闭环系数，固定背景模板、时滞协方差库、全局收缩常数与主干。

## 冻结后的翼型验证与路线选择

在提交 `76ff6cb` 核对 99 个文件的哈希后，按登记方案运行 DiPred 和 FNO。历史 NACA 用 12 个文件、3 个 Re，每文件两个 400 帧起点。840 帧比较用同一批文件各一个合格起点。外部队列用 16 个文件、16 个名义 Re，每个文件一个 960 帧起点，每四帧采样一次以匹配时间间隔。这些文件此前未列入两份翼型评测清单，对应 Re 有使用史。统计先在文件内合并起点，再按工况等权。[冻结与使用史](results/freeze_airfoil_posterior.json) · [外部输入摘要](results/foil_archive_digests.json)

| 数据与主干 | 1–200 MSE | 相对原主干下降 | 相对固定半幅下降 | 相对重训无序下降 | 161–200 MSE |
|---|---:|---:|---:|---:|---:|
| 历史 NACA，DiPred | 0.00019360 | 30.51% | 2.98% | 0.010% | 0.00018571 |
| 历史 NACA，FNO | 0.00019971 | 9.42% | 2.29% | 0.010% | 0.00018537 |
| 外部翼型，DiPred | 0.00113929 | 75.95% | 37.64% | 0.97% | 0.00118420 |
| 外部翼型，FNO | 0.00092961 | −28.25% | 31.50% | 1.17% | 0.00105304 |

历史 DiPred 相对固定半幅的 200 帧改善覆盖 12/12 文件，相对先前逐区间增益修正改善 2.99%。相对同容量重训无序模型，改善主要在首窗（0.67%），161–200 帧退化 0.27%。将校准种子换为 7 和 109 后，200 帧相对无序的平均误差分别增加 0.052% 和 0.121%。历史 FNO 换用两个独立训练的主干后，200 帧相对固定半幅仍改善 2.27% 至 2.33%。在同一批 840 帧起点上，DiPred 对半幅的累计改善随 400、800、840 帧依次为 2.76%、2.49%、2.43%，FNO 分别为 2.38%、2.33%、2.25%。[按工况、种子和完整文件的配对结果](results/summary)

两个外部主干在前 200 帧均有 16/16 个文件优于重训无序版本，到 960 帧时相对无序的累计优势分别降至 0.14%、0.004%。把仅首窗的波动增量反号，200 帧平均误差反而略低。外部数据上，正确帧序对两个主干的 200 帧改善大部分来自每个 20 帧窗的均值变化。以 DiPred 为例，相对无序的 MSE 减少约 0.0000112，其中 0.0000099 来自窗均值，约 0.0000013 来自窗内波动。仅凭窗均值变化还不能区分静态偏差、慢模态和持续位移。[误差分解](results/confirmation_effects.csv)

外部 FNO 给出明确的适用边界。原 FNO 的前 200 帧 MSE 为 0.00072485，优于新方法。原有 `previous_plus` 修正仅为 0.00012655，16/16 个文件都优于新方法。在 960 帧上新方法优于原 FNO，但原有修正仍占优（0.00013067 对 0.00096312）。因此这个场景继续以已有 FNO 修正作强参照。外部 DiPred 此轮登记了原主干、固定半幅、重训无序、反号及首窗后仅保留先验的对照。其 960 帧平均误差比固定半幅低 49.12%。两个主干外部结果都使用同一组翼型修正权重。

下一项判别实验可先用训练与开发文件，将强修正输出作为共同起点，测量每个后续窗口内，预测速度场的局部涡量输运偏差能否解释有符号剩余误差。先与同幅值、同提前量和重训无序特征比较，再决定是否引入新校正项。已打开的 16 条外部记录保留使用史。

以下命令在 `Corrector-no-gt` 运行。部署输入为物理速度场，形状为 `[批次, 2, 20, 32, 64]`。原始 DiPred 预训练耗时未随权重提供。翼型校正训练中，条件协方差库耗时 48.3 秒，有序与无序首窗响应合计 122.4 秒，两种闭环增益合计 136.7 秒。A100 上单轨迹 200 帧的中位延迟为 DiPred 161.2 毫秒、FNO 49.9 毫秒，对应原主干分别为 130.6 和 17.1 毫秒。[各项成本](results/cost)

```bash
source env.sh
python -m error_transfer.forecast prefix.npy forecast.npy --domain airfoil --operator dipred --horizon 200
python -m error_transfer.forecast prefix.npy forecast-fno.npy --domain airfoil --operator foil_fno --horizon 200
python -m error_transfer.foil_receipt verify
python -m error_transfer.foil_receipt run
python -m error_transfer.foil_archive score
python -m error_transfer.effects
```

## 单轨迹 DiPred 的后窗剩余误差

重新核对原提案两页、主干权重和实际发布入口。原文每个物理时刻单独做空间分解，列为固定布局的向量化 Patch，行为通道与 Patch 坐标。原文区分逐模态匹配与近重根时的子空间比较，允许 FNO 充当修正演化算子。此前已在 4×4 Patch 的左右两侧、重叠布局、匹配谱隙、投影与闭环上检验这条路线。真实子空间的局部稳定已复现，可部署投影相对固定先验的增益很小。[空间子空间实验](../spatial_subspace/REPORT.md)

现有自主 DiPred 使用 `flow.Native → DynamicsDiffusion20.rollout(sign=0)`。初始扩散噪声为零，每条轨迹包含 20 个物理时刻，每窗去噪标签依次为 99、66、33、0，四次调用共同细化这一整段。没有引导分支或步间噪声重采样。另一个历史协议确实保存了 32 个成员种子。运行时 hook 在零噪声及单高斯噪声下均验证每样本四次调用，和相同配置的原始输出最大差为零。32×64 分辨率和 0.02 秒帧距下，200、400、800 帧分别覆盖 4、8、16 秒。[实测调用](results/single_diffusion_calls.json)

第一个假设是去噪过程中尚未收敛的预测纹理能解释最终强修正后的波动误差。保留强修正器的完整首窗；后窗将三次中间干净场相对最后干净场的差、历史和当前预测映射到六个非恒定物理时间系数。监督是同一次发布的真值减去当前强修正结果。训练 184 个源前缀，第一轮沿强修正器历史，第二轮沿各自的发布历史。另用同宽读出重训逐像素时间排序、只读最终场的对照。12 个开发文件按三个 Re 等权。旧强修正、有序中间场、重训无序和仅最终场的 1–200 帧 MSE 分别为 0.00028158、0.00028173、0.00028177、0.00028165。161–200 帧为 0.00030706、0.00030801、0.00030784、0.00030785。该参数化未改善后窗，保留原强修正作为基准。

```bash
source env.sh
python -m error_transfer.single_diffusion
python -m error_transfer.refinement_response fit
python -m error_transfer.refinement_response score --modes strong ordered unordered final_only native flat
```

### 初始相位及后续各窗的修正

从 46 条源轨迹各取 12 个速度波动空间模态，逐文件解释 42%–69% 的速度波动能量。每个源记录估计全矩阵时滞协方差，利用四段互不重叠的五帧初始观测联合估计未来模态及其时变空间场。使用三个近邻源的权重按实测初始速度换算时滞；训练时排除相同源 Re。时间可交换对照保留相同空间基、参数量和训练预算。将新预测的模态场与当前强修正输出在相同子空间的投影相减，从第二窗起才发布增量。[原始方法背景](https://doi.org/10.1017/jfm.2018.283)

采用八个空间节点、仅按提前量分阶段的版本在 6306、7585、26761 三个开发 Re 上相对原强修正的 200 帧 MSE 改善分别为 1.70%、2.06%、−0.50%。按 Re 等权平均物理 MSE，整体略退化。只用初始四段的时间对比量、另行估计有限前缀的取样相位偏差，改善了前 200 和 400 帧均值，161–200 帧弱于原强修正。沿初始速度与空间尺度定义的对流时间插值区域系数，仅略好于固定帧数。各工况结果提示有符号动态存在，同时跨工况共用系数的收益有限。

另一种局部估计从当前已发布历史与强预测构造 1、4、8 帧的涡量输运偏差，经带零填充的反旋度映射回二维速度，再据实际残差拟合各区域的三项增量。第 21–40 帧在两个低 Re 上分别改善 2.99%、3.71%；同位置差分的对照仅改善 0.48%、0.65%。高 Re 在同窗退化 0.59%。该二维近似只用作速度残差的候选特征。

进一步把模态剩余误差拆成窗均值和与现有波动正交的有符号方向，只对两个方向分别校准。单轮源训练的 200 帧开发 MSE，固定系数 0.00028132、仅提前量 0.00028141、仅幅值 0.00028103、初始速度与提前量 0.00028047。加入幅值及初始前后半段的模态预报一致性后为 0.00028058；该额外信息在末 40 帧较好，未改善主要 200 帧指标。继续复核速度与提前量的简化版本、同容量重训无序版本和只在初始化估计的新修正。外部 16 个文件在接触速度场前登记；与此前三份翼型评测名单的 48 个文件无交集，同名义 Re 仍有使用史。[登记清单](results/single_diffusion_archive.json)

```bash
source env.sh
python -m error_transfer.modal_covariance
python -m error_transfer.contrast_modes
python -m error_transfer.coherent_response fit --modes ordered unordered amplitude
python -m error_transfer.coherent_response score --modes ordered unordered amplitude
python -m error_transfer.coherent_response fit --modes contrast contrast_unordered contrast_static
python -m error_transfer.coherent_response score --modes contrast contrast_unordered contrast_static
python -m error_transfer.coherent_response fit --modes vortex vortex_unordered vortex_eulerian
python -m error_transfer.coherent_response score --modes vortex vortex_unordered vortex_eulerian
python -m error_transfer.calibrated_modes fit --epochs 1
python -m error_transfer.calibrated_modes score
```

### 单轨迹候选选择

选择 16 个标量系数的速度与提前量版本。每通道把候选增量分成窗均值和与当前强预测波动正交的时间方向，系数仅用常数、提前量、观测速度对数及后二者乘积。首窗完全沿用既有强修正，之后每窗根据实际发布历史重新调用同一冻结 DiPred。第二轮用自身闭环重拟合后，24 个开发起点的前 200 帧比原强修正改善 0.36%（9/12 文件），21–200 帧改善 0.38%，161–200 帧改善 0.08%。相同起点上重训无序和只由初始化决定的新修正，前 200 帧分别为 0.00028082、0.00028077，有序更新为 0.00028057。在 12 个 840 帧起点上累计改善 0.16%；同一批起点的 161–200 帧略差 0.006%。手工涡量偏差与从观测拟合移动速度的版本未在主要指标超过该候选。[开发选择与分工况数据](results/single_development_choice.json)

保持已训练的强修正不动，仅对新增模态估计重排初始四段，实际有序输出的相对变化达 0.75，重训可交换输出仅为 2.6×10⁻⁷。在真实发布历史上比较有符号波动、反号和仅改能量的三个干预，最大逐点均值差 2.2×10⁻⁷，最大相对波动能量差 4.9×10⁻⁷。[共同历史干预](results/single_diffusion_interventions.json)

### 固定强修正后的神经状态传播

统计控制的训练种子 7 复核中，有序和无序版本的开发 200 帧 MSE 为 0.00028056 和 0.00028045。两者均优于原强修正，但有序的微小优势未跨训练种子复现。该对照和采样计划已冻结，预留外部速度场尚未用于选择新的神经算子。[统计控制的冻结清单](results/freeze_single_diffusion.json)

神经算子保留单轨迹 DiPred 和已有强修正的完整输出；新增项只从第二窗开始，并逐像素精确去除每个 20 帧块的时间均值。用 16 通道卷积状态在每五个物理帧间学习空间位移、状态保留和新信息注入。训练在随机源起点按当前权重自主滚至目标窗，连续反传两窗，每次由本次强预测重新计算剩余误差。首个完整模型含 19,565 个可训练参数。训练源上验证后窗损失对前窗发布场的梯度范数为 0.000321，对前窗状态的梯度非零；主干冻结参数的梯度数为零，三窗确实只调用 12 次去噪网络。[梯度与采样实测](results/neural_transport_gradient.json)

普通状态版本的开发 200 帧 MSE 为 0.00028153，原强修正为 0.00028158。同容量、重新训练的跨窗重置版本为 0.00028151；无需把这点总改善归因于记忆。其新增波动能量明显小于剩余波动能量。下一版本直接表示相对初始均值的平面涡量与散度扰动，每窗先对当前强预测重新定义误差，单独监督预测的有符号微分场。两类模型均在输出端锁定时间均值。

```bash
source env.sh
python -m error_transfer.neural_invariants
python -m error_transfer.neural_transport fit --mode ordered
python -m error_transfer.neural_transport score --mode ordered --actions full reset early plus minus energy
python -m error_transfer.neural_transport fit --mode reset
python -m error_transfer.neural_transport fit --family vortex_state --mode ordered
```

普通神经状态的独立五帧子段、固定保留系数和只用初始化信息对照已分别重训，开发集前 200 帧 MSE 为 0.00028147、0.00028153 和 0.00028155。其中独立子段优于有序传播。以涡量和散度作为状态后，有序、重训无序、重训重置和只用初始化的 MSE 分别为 0.00028155、0.00028157、0.00028159、0.00028156；有序的 161–200 帧 MSE 为 0.00030712，原强修正为 0.00030706。排序对照按物理时刻逐网格排序，保持各时刻值分布，改变时间结构，也会改变瞬时空间组织。[分时段结果](results/state_propagation_development.csv)

用 31 个源文件拟合状态传播，另外 15 个源文件、3 个完整留出 Re 拟合跨窗状态保留权重。每个区域在同一次主干输出上比较保留与重置状态的有符号误差贡献，预测的系数在下一次状态更新前施加。开发集 21–200 帧的全保留、全重置、固定拟合系数、条件系数 MSE 分别为 0.0002913663、0.0002913830、0.0002913665、0.0002913838。条件系数未超过直接保留；本次不采用该门控。旧资产表通过 torch.load 计数，早期 previous_plus 对照另加载 3,037 字节的 JSON。[旧对照资产补记](results/cost/single_diffusion_legacy_asset.json)

```bash
source env.sh
for mode in ordered unordered reset initial_only; do
    python -m error_transfer.neural_transport fit --family vortex_state --mode "$mode"
    python -m error_transfer.neural_transport score --family vortex_state --mode "$mode"
done
python -m error_transfer.neural_transport fit --family vortex_state --mode ordered --reserve
python -m error_transfer.memory_reliability fit
python -m error_transfer.memory_reliability score
```

### Diffusion 的跨物理帧联合采样信息

零噪声强修正沿自己的历史发布。在第 21–40、61–80、161–180 帧的同一历史上离线抽取八个高斯初态，每个成员仍经四次去噪得到完整的 20 帧。按 8×8 网格块、逐速度通道估计时间相关矩阵。逐帧独立重排成员并逐点检查边际样本集完全一致。正则化精度矩阵的非对角项从其他帧传递有符号的主干分歧、历史波动与涡量输运偏差。在训练文件上拟合增量系数后，以开发真值减去实际零噪声强修正输出为监督对象；源和开发共 276+72 个共同历史，各噪声重复额外消耗 11,136 次按样本计的去噪网络计算。

两组独立噪声下，分半估计的非对角相关矩阵余弦分别为 0.890、0.890。相同开发文件按 Re 等权，完整配对比打乱成员的三窗平均 MSE 分别低 0.0097%、0.0036%，逐文件获益 11/12、9/12。仅用对角尺度分别为 0.000299210、0.000299320，完整配对分别为 0.000299182、0.000299277。用固定训练源相关矩阵配上当前逐帧尺度分别为 0.000299177、0.000299276，均可匹配完整条件矩阵。两个重复均保持了所有实际单帧采样值。训练与评测使用的速度场文件相同，两个重复检验的是采样噪声敏感性。[按窗、文件及工况的配对比较](results/probability_probe_paired.csv)

另测跨窗条件关系。改变父窗的初始采样噪声，通过完整强修正发布各父窗，再用每个父窗作为历史，以相同的零噪声子窗采样器继续推进。对照将完整子窗轨迹重新配给不同父成员，保留每个子窗内部的时间结构。用 138 个源窗对拟合，72 个开发窗对检验，各噪声重复额外消耗 13,440 次按样本计的去噪计算。开发集父窗扰动 RMS 约 0.00224，子窗约 0.00072。跨窗响应的独立分半余弦约 0.89。两次完整配对 MSE 为 0.000299411、0.000299485，直接使用上一窗有符号特征为 0.000299447、0.000299447。结论是能稳定测到采样扰动的传播，额外的带符号真实误差改善尚未跨噪声重现。上述分数只覆盖三个给定发布历史上的窗口，不能替代持续闭环或独立确认。

```bash
source env.sh
for noise in 872 1907; do
    python -m error_transfer.joint_diffusion_probe --members 8 --repeat "$noise"
    python -m error_transfer.joint_window_response --members 8 --repeat "$noise"
done
python -m error_transfer.probability_probe_summary
```

### 单轨迹发布上的有符号传播

将源训练阶段由 Diffusion 扰动得到的窗内与跨窗矩阵固定，在线只计算冻结主干的一次实际发布。每窗把上一窗估计的有符号剩余误差、新主干分歧和涡量输运偏差映射到当前物理帧。另用相同空间块、参数量和读出分别训练重排时间指标、对角、固定指数平滑、重置误差状态和仅初始更新等对照。源真值对照在同一源文件四个真实起点间中心化强修正的剩余误差，用相同的矩阵形状表示经验窗内与跨窗关系。第二窗起才注入修正。新增项可约束到与当前强修正波动正交并保持每个空间位置的窗均值。

以已冻结的 16 标量速度和提前量 Corrector 为新的较强参照，先固定新增读出，从前一强修正迁移到该参照，再单独检查直接重拟合。12 个开发文件、三个 Re 等权的 200 帧 MSE，已校准参照 0.00028057，冻结 Diffusion 核 0.00028040，源真值核 0.00028035，固定指数平滑 0.00028043。跨窗状态清零为 0.00028040，只采用第二窗的一次增量为 0.00028043。训练起点种子 7、参照权重仍为 42 时，两种核分别为 0.00028052、0.00028054。换用独立离线噪声构造 Diffusion 核，训练起点种子保留 42，为 0.00028039。直接在已校准参照上重拟合 Diffusion 读出得到 0.00028058。当前结果支持进一步比较后窗有符号修正，对概率几何或跨窗记忆本身的独立归因仍弱。

同一历史上，有符号、反号及只改能量的最大相对波动能量差为 4.9×10⁻⁷。200 帧包含 40 次实际去噪调用，实际收到的历史和上窗发布逐点一致；同一次首窗发布新增量为零。分别运行冻结参照两次的 float32 差可达 9.6×10⁻⁷，禁用新增项后与另一次参照运行的差处于同一量级。[发布、能量和调用审计](results/probability_feedback_audit.json)

```bash
source env.sh
python -m error_transfer.source_error_geometry
for mode in paired empirical relabel diagonal smooth reset initial_only within_only boundary_only other_draws; do
    python -m error_transfer.probability_transport fit --modes "$mode"
    python -m error_transfer.stacked_transport score --transfer --modes "$mode"
done
python -m error_transfer.probability_audit verify
python -m error_transfer.probability_forecast prefix.npy output.npy --method diffusion --horizon 200
```

### 可跨窗口推进的有符号振荡状态

用初始 20 个观测帧的二维速度增量估计各空间波数的复相位速度，拟合时同时消去静态项，只保留可辨认的振荡系数。每窗将预测相位推进到物理时刻，结合当前发布历史、DiPred 输出与强修正的同频投影重新估计剩余误差。这个增量可以改变窗内均值，因而能表示周期超过一个窗口的运动。训练目标从每条完整源滚动轨迹的误差与特征中同时去除时间常数，给监督增加固定空间偏差只让系数改变了 1.2×10⁻⁸。常量输入的最大谐波响应为 2.92×10⁻⁸，已知角频率 −0.26 的行波恢复为 −0.25999993。首窗与当次参照逐点相等。[状态和调用审计](results/phase_increment_invariants.json)

开发集种子 42，接到固定的已校准 Corrector 后，有序、驻波、反向传播、跨窗重置和只用初始化的 200 帧 MSE 分别为 0.00028030、0.00028043、0.00028057、0.00028039、0.00028030。初始条件已经解释了该组的大部分收益。首窗之后允许继续更新并未在末 40 帧获得可靠优势。换用训练起点种子 7，有序、驻波和重置为 0.00027980、0.00028020、0.00027988。三种候选均在独立确认前固定，保留每个开发工况、训练起点、共同历史方向和成本结果。[开发分解](results/transport_development.csv) · [同批次实测成本](results/cost/probability_transport.csv)

```bash
source env.sh
for mode in ordered standing opposite_rotation reset initial_only; do
    python -m error_transfer.phase_increment_state fit --modes "$mode"
    python -m error_transfer.phase_increment_state score --calibrated --modes "$mode" --horizon 400
done
python -m error_transfer.phase_invariants
python -m error_transfer.probability_audit cost
python -m error_transfer.probability_forecast prefix.npy output.npy --method phase --horizon 200
python -m error_transfer.transport_confirmation verify
```

### 三种冻结增量的隔离确认

在 corr 的 e33f57e 逐一核对 168 个 Git blob 后运行历史 NACA 和另外 16 个预留翼型文件。两组都只在起点读入 20 帧实测速度，每 20 帧发布一次并反馈；多噪声评测每个起点也只发一条轨迹。主要比较是相对固定的、带速度与提前量校准的 Corrector。历史 NACA 有 12 个文件、3 个名义 Re，原记录已有研究使用史；新面板每个名义 Re 一个文件，16 个文件与前面登记的 48 个文件无交集，名义 Re 可能已有使用史。

预留文件的种子 42 显示，Diffusion 核在 21–200 帧改善 1.550%（16/16 文件，按工况配对重采样区间 1.416%–1.701%），161–200 帧改善 2.887%，累计至 960 帧改善 3.547%。源真值残差核在同一主区间改善 1.050%，相位传播改善 0.415%（9/16 文件）。但固定指数平滑核与跨窗重置均优于 Diffusion 核；只保留窗内非对角关系也几乎打平。换用训练起点种子 7 且仍保持原参照，三者在同一批文件的 21–200 帧分别退化 0.232%、0.379%、0.141%。历史 NACA 的零噪声、种子 42，对应退化 0.092%、0.101%、0.165%；独立高斯噪声的两次历史复核也未使 Diffusion 核获益。[逐文件和工况效应](results/transport_confirmation_effects.csv)

把同一条发布历史上的直接误差减少写为 2〈新增量，真值−当前参照〉−‖新增量‖²。在预留文件 21–200 帧，Diffusion 核种子 42 的直接减少为 −7.70×10⁻⁷，窗内波动相比参照也退化 6.57×10⁻⁷。累计优势经后续输入反馈改变了参照自身的窗均值；窗均值改善约占净收益的 104%。这种闭环收益无法证明当前新增量直接估准了剩余动态误差。当前继续保留较强参照。[同历史增量与反馈分解](results/transport_feedback_effects.csv.gz)

A100 单轨迹 200 帧，同次实测已校准参照中位 102.6 毫秒，Diffusion 核、源真值核和相位状态分别为 113.9、120.6、109.8 毫秒，均为 40 次实际去噪调用。Diffusion 核额外学习资产约 208 kB，单次峰值工作显存由 15.1 MB 增至 24.5 MB。相位版本 200 帧的 11 次计时出现长尾，第 90 百分位约 697 毫秒。[完整计时](results/cost/probability_transport.csv)

此前冻结的 16 标量统计参照也完成原始登记全部比较。相对上一层强修正，第 21–200 帧在历史 NACA、外部 16 文件分别改善 0.390%、0.050%；相对各自重训的只用初始化版本分别退化 0.075%、0.074%。外部累计 960 帧相对上一层强修正改善 0.046%。在线采用哪个固定参照与能否证明新增的动态机制是两个独立判断。[统计参照确认](results/single_diffusion_effects.csv)

另在源和开发文件上将剩余误差表示成四段、每段五帧的有符号波动，每个 2×2 空间格平均后取 12 个源残差主方向。真实相邻残差之间学习状态转移，单次原始 DiPred 同时读出第一个与最后一个去噪调用的瓶颈特征。最终场对照使用同维观测，预报以同一条冻结已校准参照历史为条件。用前一真实五帧残差作为仅供诊断的输入，开发 21–200 帧改善约 7.6%；改用部署可得的预测状态，确定性场与瓶颈特征的递推分别退化 1.72%、2.05%。该瓶颈读出未使状态可观测。使用 7 个完整源 Re 学观测器，另外 3 个源 Re 学可预测子空间；在这 3 个工况间留一验证，所有 15 个特征和状态结构组合均选择秩零。旧未校准的有增益方向主要出现在使用了真实上一步误差的诊断中。该上界不会进入部署。[有无真实状态的对照](results/matched/latent_error_observer_dev_s42.csv.gz) · [独立源工况校准](results/matched/observable_subspace_dev_s42.csv.gz)

### 受观测区域限制的速度增量传播

另一种状态只携带测得的速度时间变化。初始状态为相隔四帧的局部速度均值之差除以四，此后随流向追踪上游来源，比较上一步估计、新发布历史与当前主干的有符号速度变化。每个物理时刻仅在仍有初始观测来源的位置注入修正。去时间均值和定向投影均在同一覆盖区域内计算。在一个 200 帧发布上，覆盖区域外新增量最大值为零，每像素窗内新增量均值最大值为 1.2×10⁻⁷，主干去噪 40 次。[覆盖及发布核查](results/aperture_transport_audit.json)

按物理速度推进的版本，在开发 41–80 帧的同历史直接 MSE 减少为 8.73×10⁻⁸，同一位置不位移为 −4.33×10⁻⁸。改为每窗用已发布速度重新估计状态时为 9.96×10⁻⁸。21–200 帧按物理速度推进的直接减少为 −1.03×10⁻⁸，重置为 −2.76×10⁻⁹。局部观测一致性在传播状态与当前估计之间路由信息，未得到明显的整体增益。该窄时段的直接信号仍需与跨窗记忆的贡献区分。

用 736 个源起点预训练一个局部卷积读出，在六种速度传播假设间分配概率。监督是后续 4、12、24 帧的真实速度时间变化，读出只决定从哪些上游位置取值。与均匀混合相比，开发集上述三个提前量的速度变化 MSE 分别改善 35.26%、退化 2.62%、改善 3.11%。接到强 Corrector 后，第 21–200 帧的新增闭环改善在两个训练起点种子分别为 +0.0099%、−0.0368%；同一历史下的直接改善为 +0.0026%、−0.0235%。预训练能识别部分运动方向，但真实剩余误差增益对少量源起点的选择敏感。训练、开发及已打开的确认文件均不会再被标为新的独立数据。[各阶段直接与闭环效果](results/aperture_development.csv)

```bash
source env.sh
python -m error_transfer.motion_likelihood router
for mode in learned uniform relabel mean_velocity reset likelihood; do
    python -m error_transfer.motion_likelihood fit --modes "$mode"
    python -m error_transfer.motion_likelihood score --modes "$mode"
done
python -m error_transfer.motion_diagnostics
python -m error_transfer.aperture_summary
```

将学习的运动路由保持固定，在 46 个源文件的全部 1,486 个 20 帧间隔起点上重新估计有符号注入系数；交错的两个释放相位各自做独立拟合。另对每个源 Re 内按文件交错的两组直接误差增加施加约束，检查跨源共享的方向。全部起点合并时，风险约束版在开发 21–200 帧 MSE 为 0.000290225，强参照为 0.000290229，直接减少 2.17×10⁻⁹。两个起点子集单独训练时的直接减少为 −7.56×10⁻⁹、−4.56×10⁻¹⁰。该方向的复现程度不足以占用剩余预留记录。单文件多个相邻起点均按同一文件处理。[密集源训练实现](dense_transport_fit.py)

单独检验新扰动是否能从观测区域左侧进入。根据初始 20 帧的行平均速度，将下游观测中的时间变化按运动所需时间配到 8 个历史时滞。只在 7 个源 Re 学符号读出，并在另外 3 个源 Re 上定标。用开发集每个窗口实际的单轨迹已校准 Corrector 作条件，真实目标是左边四列速度的四个五帧平均值相对整窗平均的剩余误差。正向流入约占左边界行数的 64%，同时记录这些行的单独分数。全边界在第 21–200 帧，时滞对齐读出的两次直接 MSE 改善为 0.0064%、0.1293%，只用边界历史与当前预报的读出为 0.0323%、0.1157%。保留同一组时滞观测但打乱年龄标签时为 0.0358%、0.1261%。这组观测尚不足以证明对齐本身带来额外价值；边界自身的有符号信息可以单独用于检验后续向内部的传递。[边界共同历史实验](inflow_observability.py)

将估计的边界误差作为持续注入项，按当前已发布流场逐帧回溯，并保留上一窗结束时的空间误差状态。只在初始观测速度指向测量区域内的边界行注入，相同区域以外的所有输出都依靠传播。模型只用源文件拟合边界与内部的两个通道增益。开发第 21–200 帧，两次源起点拟合产生的正向传播直接误差减少分别为 -7.224e-10、3.028e-10，其中左侧四列为 6.023e-09、2.804e-08，其余六十列为 -1.172e-09、-1.547e-09。同预算每窗清空传播状态的整体直接减少分别为 -2.999e-11、3.135e-09。边界估计与内部输运已分别记账。这些开发结果未用于消耗剩余二十个未列入既有四份翼型面板的合格文件。[边界、内部及闭环配对](results/boundary_message_development.csv)

```bash
source env.sh
for seed in 42 7; do
    python -m error_transfer.inflow_observability --seed "$seed"
    for mode in transport edge_only reset permute once; do
        python -m error_transfer.boundary_messages fit --mode "$mode" --seed "$seed"
        python -m error_transfer.boundary_messages score --mode "$mode" --seed "$seed"
    done
done
python -m error_transfer.boundary_summary
```

### 单条轨迹的解码特征与第二窗之后的有符号误差

冻结 `ordered / speed_lead / seed42`。DiPred 的最后一层在每个格点用一个 40×432 的矩阵，将 48 个通道的 3×3 邻域映射为两个速度分量各 20 个物理帧。只在实际去噪的最后一次调用读取输入，用冻结矩阵的行空间正交补提取该格点输出舍去的方向。这是局部线性代数性质；相邻格点的速度输出仍可能包含相同信息。每窗以当前隐藏特征减去上一窗对应特征，与当前速度输出、初始及当前可见历史共同预测强 Corrector 剩余误差的三个非直流时间余弦系数。对照包括仅当前特征、固定首窗特征、两次实际输出，以及参数量相同的两窗速度变化。方向版本监督和发布时都去掉与强预测的时间波动同方向的分量。每个版本的首窗直接沿用强预测。[拟合与共同历史](decoder_error_state.py) [闭环发布](decoder_forecast.py)

源数据按 Re 分为 31 个拟合文件和 15 个增益校准文件，各文件四个释放起点。开发含 12 个文件、三个 Re、每文件两个起点。零起点训练后，第 21–200 帧共同历史上的直接 MSE 减少为 6.14×10⁻⁸、2.28×10⁻⁸（两组源起点）。在 H400 自主闭环的同一段，MSE 相对冻结 Corrector 下降 0.0451%、0.0056%，其中窗内动态误差分别贡献 0.0390、0.0039 个百分点。第二组拟合去掉隐藏特征变化仍可取得 0.0254%，其 H400 全程候选略差于冻结参照。单条高斯轨迹（独立采样种子 873）上，两个零起点拟合的第 21–200 帧闭环 MSE 增加 0.0831%、0.0216%。源起点按文件一半零噪声、一半高斯噪声重新拟合后，同一随机开发轨迹改为增加 0.0167%、下降 0.0187%。这些拟合不支持替换当前默认方法。[逐工况与时间区间](results/decoder_development.csv)

方向读出融合为 4,968 个卷积系数（19,872 字节）。相同输入下，读取特征前后原生采样结果逐位一致；朴素双精度局部计算与合并卷积的相对差小于 6×10⁻⁷。独立初始化强 Corrector 的浮点差异也保存在审计文件中。A100 单释放 H200 中位耗时从 96.0 毫秒到 101.9 毫秒，峰值已分配显存从 58.9 到 61.8 MiB，均为每窗一次生成、四次去噪器调用。[不变量](results/decoder_forecast_invariants.json) [成本](results/decoder_forecast_cost.csv)

在每个源文件的一个起点，取第二、第四窗的相同历史，离线生成两条独立噪声轨迹。用样本对之差监督噪声在上述六个有符号解码系数中的响应。三组留出源 Re 的成员差异方差，单独用已知起始噪声可解释 43.7%、44.8%，加上首次去噪隐藏读出为 53.8%、52.0%。线上仅用实际轨迹的起始噪声，按训练好的局部核扣除本窗与上窗的噪声响应。该操作在两组训练、两个随机采样种子上都改善了原始读出，但相对冻结强 Corrector，第 21–200 帧 MSE 仍高出 0.008% 至 0.052%。离线拟合用的配对差不能直接充当线上可观测量。[同历史配对](decoder_noise_response.py) [单轨迹控制变量](noise_conditioned_decoder.py)

```bash
source env.sh
for seed in 42 7; do
    for training in zero mixed; do
        python -m error_transfer.decoder_error_state fit --training "$training" --seed "$seed"
    done
    python -m error_transfer.decoder_error_state score --seed "$seed"
    python -m error_transfer.decoder_noise_response --seed "$seed"
done
python -m error_transfer.decoder_forecast audit
python -m error_transfer.decoder_forecast cost
python -m error_transfer.decoder_forecast score --horizon 400
python -m error_transfer.decoder_forecast score --horizon 200 --noise-seed 873 --policies base innovation_dir field_delta_dir initial_dir equal_field reverse
for noise_args in '--horizon 400' '--horizon 200 --noise-seed 873'; do
    python -m error_transfer.decoder_forecast score --training mixed $noise_args --policies base innovation_dir field_delta_dir blank reverse
done
for noise in 873 2971; do python -m error_transfer.noise_conditioned_decoder --noise-seed "$noise"; done
python -m error_transfer.decoder_summary
```

为检验成员差异能否代表真实预测误差，从每个源文件的两个起点出发，在第 21 或 61 帧对应的父窗改变已知初始噪声。下一窗对两分支施加相同噪声，只让父窗发布的预测不同。分别学习父窗噪声到父窗和子窗实际剩余误差差值的局部线性映射，子窗拟合时父窗已经使用所学修正。跨物理帧的联合局部映射在三个留出源 Re 的父窗解释 13.80%、13.83% 的成员差异，每帧只看自身噪声约为 3.2%；父到子的对应数值为 −0.94%、−1.29%。相对参考轨迹去除时间均值与幅值方向后，完整父窗修正的四个开发闭环均劣于强 Corrector（第 21–200 帧 MSE 增加 0.065%–0.072%）；同能量幅值收缩降低 0.224%–0.263%。这个随机路径对照不计作新的帧间方向收益。[配对分支与单路径评测](sampled_error_response.py)

另从默认零噪声路径出发，使用原采样器生成正、负起始噪声的离线配对。每段使用两对独立噪声，消除符号相反的一阶作用，测量成对平均相对零路径的非线性偏移。将两分支各自修正后的速度送入下一窗，在两分支和参考的下一窗都使用零起始噪声，再测随父窗传递的偏移。只在对照和记账中读取这些多次运行。移除整窗均值与当前强预测的幅值方向后，传播到子窗的两个独立配对间的一致性为 0.439、0.512。7 个源 Re 拟合一个增益、另 3 个源 Re 检验时，该方向在两个起点重复的直接 MSE 减少为 0.0565%、0.0473%。其中 Re 16534 两次均变差；Re 21647 有较大正收益。父窗自身的方向不稳定（−0.0049%、+0.0280%）。这是使用额外离线轨迹得到的源数据结果，单轨迹学生需要单独检验。[非线性偏移实验](even_response_probe.py)

```bash
source env.sh
for seed in 42 7; do
    python -m error_transfer.sampled_error_response fit --seed "$seed"
    for noise in 873 2971; do python -m error_transfer.sampled_error_response score --seed "$seed" --noise-seed "$noise"; done
    python -m error_transfer.even_response_probe --seed "$seed"
done
python -m error_transfer.decoder_summary
```

### 非线性偏移如何传到子窗，以及单轨迹学生

同一父窗正负噪声配对输出取均值，单独通过冻结模型，可以测到父窗平均偏移经反馈传递的作用。再将父窗每个物理帧的两成员值按同一随机符号在整张网格上对换，保留各帧精确的二点边际分布与帧内空间结构，同时扰动跨帧配对。完整教师与独立换号教师的方向差，在留出源 Re 上独立配对间的一致性仅为 0.071、0.154。该差值的源拟合增益两次为负，不能将完整教师的全部收益归于联合关系。固定子窗噪声、重新计算各分支的实际发布值。[实现](even_frame_intervention.py) · [两个拟合的完整数据](results/even_frame_intervention_s42.csv.gz) · [第二组完整数据](results/even_frame_intervention_s7.csv.gz)

部署时，局部速度特征估计上一窗八个物理分段速度量的平均偏移、协方差；协方差由十二个半正定源模板的非负混合给出。源数据只在训练中生成成对分支。按文件交叉拟合父窗状态，再拟合下一窗有符号偏移，将发布的增量投影到与当前速度波动正交的方向。新修正从第 41 帧开始。对照含相同边际方差与固定帧间相关、仅方差、仅可见速度、仅当窗、固定首窗状态，以及直接真值监督。联合版在三个留出源 Re 上解释教师方向能量 6.60% / -27.31%。在开发零起点轨迹的每个实际当前输入上，联合版沿自己的闭环直接改善 +0.0043% / +0.0000%，固定相关版 +0.0054% / +0.0051%。闭环总收益见本页快照。学生单独的端到端延迟尚未实测。[学生及训练入口](even_moment_student.py) · [拟合 42](results/even_moment_fit_s42.csv) · [拟合 7](results/even_moment_fit_s7.csv)

```bash
source env.sh
for seed in 42 7; do
    python -m error_transfer.even_frame_intervention --seed "$seed"
    python -m error_transfer.even_moment_student fit --seed "$seed"
    python -m error_transfer.even_moment_student score --seed "$seed" --horizon 400
    python -m error_transfer.even_moment_student score --seed "$seed" --horizon 200 --noise-seed 873 --modes base joint fixed fields current
done
python -m error_transfer.decoder_summary
```

### 从父窗有符号偏移到实际主干响应

沿强 Corrector 的共同历史，分别将源数据上测得的父窗偏移、四段五帧平均、纯窗均值以及去均值和幅值方向后的偏移送入下一次原始采样。两组拟合在三个留出源 Re 上，完整方向偏移诱导的子窗方向分别降低真实 MSE 0.0297%、0.0508%。四段观测器对父窗段平均方向的留出解释率只有 8.9%、5.6%，由它估计的方向经子窗实际重算后分别降低 0.0095%、0.0131%。这些指标均为共同输入的一步作用。直接发布该父窗估计本身的方向，两次都增加父窗误差。[源文件干预](parent_offset_transfer.py)

用正负噪声配对的源轨迹训练保留 20 个物理帧的时空卷积读出。两个拟合在隔离源 Re 上对完整父窗方向的解释率为 4.3%、1.7%，另存每五帧内未被平均值解释的高频分量及重训无序对照。另学习父窗偏移到下一窗原生 DiPred 场变化的线性空间卷积，允许输入、输出任意物理帧连接。混合自然偏移与逐样本重排干预拟合后，在留出源数据解释实际主干响应的 14.6%、22.8%。只连同一提前量为 −0.4%、−0.4%，重训无序为 −11.4%、−16.8%。固定主干输出只重算轻量 Corrector 几乎消除了子窗方向收益。[完整帧读出](signed_offset_observer.py) · [传播算子与对照](offset_relay.py)

部署每窗实际运行一次主干，再用已发布场及上述算子估计主干响应，在 Corrector 内重算带符号的差值。子窗新增量投影掉窗均值及幅值方向，从第 41 帧启用；不发布内部扰动过的父窗。开发零起点 H400 中第 21–200 帧 MSE 变化以改善为正，为 +0.00022%、−0.00003%，直接改善为 +0.00046%、−0.00009%。高斯起点 873 的直接改善为 +0.00084%、−0.00006%。可学习的主干扰动响应还不足以证明真实剩余误差上的独立收益。[开发逐工况对照](results/offset_relay_development.csv)

```bash
source env.sh
for seed in 42 7; do
    python -m error_transfer.parent_offset_transfer --seed "$seed"
    python -m error_transfer.signed_offset_observer --seed "$seed"
    python -m error_transfer.offset_relay kernel --seed "$seed"
    python -m error_transfer.offset_relay gain --seed "$seed"
    python -m error_transfer.offset_relay score --seed "$seed" --horizon 400
    python -m error_transfer.offset_relay score --seed "$seed" --horizon 200 --noise-seed 873 --arms base relay diagonal fixed_B current
done
python -m error_transfer.offset_relay_summary
```

### 直接用实测剩余误差监督符号状态

从每个已发布窗口的实测速度减去当前冻结强 Corrector 预测，再去除窗均值及与预测幅值同方向的分量。空间上取 4×4 格点平均，在物理时间轴上用 19 个正交对比表示 20 帧的有符号变化。符号分类损失直接使用这些实测标签。网络每窗只接收初始观测、自己发布的上一窗、当窗实际单轨迹预报和当前强预测。跨窗携带上一步预测出的符号概率。训练包括一次按模型自身发布结果重新采集历史的微调。在 31 个源文件拟合符号读出，在另外 15 个源文件定标不同时间尺度的物理幅度。置信度对照按速度分量保留消息能量，将传递给下窗的符号权重改为均匀。另有重训无序、重训清空和固定权重干预。[直接监督训练与滚动预测](residual_sign_state.py)

零起始噪声和单条高斯起始噪声均经实际调用钩子核对。每次预测 200 帧共 40 次去噪器调用，十个窗口都反馈自己的发布值，首窗与强参照相同。[推理核验](results/residual_sign_invariants.json)

```bash
source env.sh
for seed in 42 7; do
    python -m error_transfer.residual_sign_state fit --seed "$seed"
    python -m error_transfer.residual_sign_state score --seed "$seed" --horizon 400
    python -m error_transfer.residual_sign_state score --seed "$seed" --horizon 200 --noise-seed 873 --modes base ordered uniform reset
done
python -m error_transfer.residual_sign_audit audit
python -m error_transfer.residual_sign_summary
```

### 复现直接监督的误差加权与时序旋转

```bash
source env.sh
for seed in 42 7; do
    python -m error_transfer.residual_sign_state fit --objective weighted --seed "$seed" --modes ordered reset
    python -m error_transfer.residual_sign_state score --objective weighted --seed "$seed" --horizon 400 --modes base ordered reset clear flat_trust
    python -m error_transfer.temporal_orientation fit --seed "$seed"
    python -m error_transfer.temporal_orientation score --seed "$seed" --horizon 200
    python -m error_transfer.temporal_orientation score --seed "$seed" --horizon 200 --noise-seed 873 --arms base current carry velocity initial unordered
    python -m error_transfer.temporal_orientation score --seed "$seed" --horizon 400 --arms base current carry velocity initial unordered
done
python -m error_transfer.residual_sign_summary
python -m error_transfer.temporal_orientation_summary
python -m error_transfer.temporal_orientation_audit audit
python -m error_transfer.temporal_orientation_audit cost
python -m error_transfer.residual_sign_audit cost
```
