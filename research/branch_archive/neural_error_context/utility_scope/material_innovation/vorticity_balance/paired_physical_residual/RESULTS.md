# 共有物理时刻的剩余误差与可预测修正

在合法双采样时距配对中，强预测之后的动态误差具有跨 Reynolds 源组稳定的交叉二阶矩。秩 4 空间可以用未来真值重构约 81% 的共同动态误差能量。用合法输入实际预测时，同一个投影删掉了可预测信号。联合两档梯度、共享物理时钟状态，以及把共享状态独立重训，都未稳定超过匹配的直接读出。 [原件级分析](diagnostic/mixed/summary.csv) · [源内识别与留出损失](predictable/mixed/summary.csv) · [正式模型对照](score/factor_measured_42/paired.csv)

## 真实配对与两个可分离的瓶颈

两组原生预测分别使用自身真实过去 20 帧、固定 DiPred 权重和归一化，各执行原始四次去噪。快档 0.02 s 的第 2、4、…、20 帧与慢档 0.04 s 的第 1–10 帧有十个逐元素相同的目标。从两个窗抽取的最后十个 0.04 s 历史时刻也逐元素相同。混合源各折有 208、196、188 个配对窗口，实测单源分别有 104、98、94 对。两个介质分别评分，匹配和训练未读取独立确认集。 [匹配协议](PROTOCOL.md) · [混合源确切样本数](fits/mixed_42/exact_training_pairs.csv) · [实测确切样本数](fits/measured_42/exact_training_pairs.csv)

离线对齐后的交叉二阶矩在互不相交源组间的矩阵余弦中位数为 **0.990**，单档误差二阶矩为 **0.995**，等能量空间错置为 **0.596**。混合源拟合的秩 4 交叉方向在原实测留出覆盖 **80.57%** 的去均动态 MSE，普通二阶矩方向覆盖 **80.62%**，空间错置为 **22.35%**。这些数值来自真值投影。合法的直接有符号岭只改善该十时刻粗格动态风险 **4.34%**，投影至秩 4 交叉方向后改善 **2.86%**。同秩绝对回测为 **2.78%**。动态相关的存在和在每个新窗口选择正确的纠正方向，是两个可单独测量的量。 [互斥组的矩阵](diagnostic/mixed/stability.csv) · [逐原件原值](diagnostic/mixed/raw.csv.gz)

进一步用源组外预测的真实物理效用选择低秩方向。对任一候选方向，显式核对平方误差减量等于两倍有符号对齐减增量能量。相对未限制的同一个岭读出，混合源生成的秩 8 方向使原实测真实共同十时刻快、慢档动态 MSE 分别增加 **4.09%** 与 **1.10%**。数值原激励端点慢档减少 **0.61%**，快档增加 **0.30%**。纯实测源的秩 4 选择可以降低其在数值原端点快档的损失，但相对该冻结点仍高 **4.25%**。这些结果所覆盖的是两分量 4×4 池化误差、已登记的共同十时刻、线性读出和现有源范围。 [合法预测的全秩与等秩配对](predictable/mixed/summary.csv) · [实测单源配对](predictable/measured/summary.csv)

## 完整 20 帧神经模型

**配对梯度。** 20,543 参数的直接矩网络保持训练样本、初值、完整物理 MSE 的各窗权重和已知合法输入，只增加系数为 0.5 的共同十时刻去均误差内积。对照保留独立 MSE，或对慢档做保能量的空间循环错位。同一已用原实测面板，纯实测源的联合损失相对独立 MSE 的完整物理误差增加 **0.65%**，去均动态增加 **0.48%**，相对空间错位 MSE 增加 **0.39%**。混合源相对独立 MSE 仅降低 **0.15%**，组区间跨零，较冻结强点高 **0.05%**。第 240、480 步及逐步两种梯度的大小与余弦均保留。 [实测配对](score/paired_measured_42/paired.csv) · [混合配对](score/paired_mixed_42/paired.csv) · [训练轨迹示例](fits/measured_42/0/paired_aligned/train.csv)

**共享状态。** 31,161 参数的候选从共同观察和前缀误差生成一条速度增量，随后与各档自己预测及阶段特征生成的另一条增量一起加回。训练只优化完整 20 帧误差。相同源种子、同参数的对照替换第二条独立计算的状态输入、错置回测，或遮掉直接分支的显式 Native。合法先验在共同十时刻产生逐位相同的共享速度增量。纯实测源的整窗 MSE 为 **0.00103090 (m/s)²**，较同冻结点低 **1.43% [1.13%, 2.15%]**，较旧同种子直接矩高 **0.08%**，较同参错配高 **0.20%**，较同参可读取各档自己的预测场版本高 **0.16%**。相对同一冻结点，首帧高 **6.04%**，前五和末五低 **0.34%** 和 **1.76%**，去窗均后的动态误差低 **1.37%**，lag1 与 lag4 低 **0.09%** 和 **0.86%**。显式 Native 重训对照保留 Native 锚点，保留新分支显式读取的增益为 **0.61% [−0.38%, 0.97%]**。混合源核对中五个面板相对各自冻结点均略退化。 [结构及对照](FACTOR.md) · [实测原件配对](score/factor_measured_42/paired.csv) · [混合原件配对](score/factor_mixed_42/paired.csv) · [相同同种子直接矩](score/factor_measured_42/published_matched_direct.csv) · [共享增量逐窗核对](factor/measured_42/physical_time_parity.csv)

**效用隔离与完整重训。** 纯实测双分支在数值面板的共同分支单独加回时，原冻结误差可降 **0.39%–0.97%**，取自固定权重的离线分解。联合输出相对该锚仍高 **7.48%–9.05%**。为排除不同锚和事后挑分量，给混合和纯实测源固定同一个跨域强预测，再从零单独训练 10,618 参数的共享分支。纯实测源在原实测的 MSE 比共同锚高 **2.13%**，在数值面板高 **8.77%–14.05%**。混合源原实测高 **0.25%**，数值变化介于 **下降 0.03% 与上升 0.14%**。同参的错配与可读取各档预测的控制未产生方向相符的优势。双分支中的微小正项无法独立训练复现。 [原件效用恒等式](factor/measured_42/branch_utility.csv.gz) · [跨源同锚重训](ISOLATED.md) · [纯实测孤立头](score/isolated_measured_42/paired.csv) · [混合孤立头](score/isolated_mixed_42/paired.csv)

**完全零 Native 重训。** 同结构、同纯实测源、同顺序和预算，另以原严格纯历史集合为加回点，只读过去速度、该纯历史集合及由过去导出的近期、较早窗口平均。严格历史头把其锚点的原实测整窗误差降低 **32.95%**。相对完整使用 Native 的版本仍高，完整版本在原实测的降幅为 **20.37% [17.70%, 22.38%]**，去窗均动态低 **19.01%**。原依赖 Native 的冻结锚在这项比较中已经低 **19.22%**。数值面板上完整版本也超过这个纯实测训练的零 Native 头，但仍落后自己冻结点。此结果将整套预测的主干价值与新增共享分支的作用分开。 [全路径重训配对](score/strict_history_factor/paired.csv) · [零 Native 构造](zero_native.py)

## 已用设施复核与单轨迹部署

在先前已使用的 Poitiers 5 个原件、35 个真实窗口上，固定种子 42 和源折 0。实际采样间隔为 0.10 s，网络使用注册的 0.04 s 等效档。复用已核对的原生轨迹，封存新预测后再读评分目标。混合共享候选整窗物理 MSE 为 **0.00080202 (m/s)²**，比自身冻结点低 **1.81%**，比同源直接矩低 **0.08%**，比错配低 **0.10%**，后两项原件区间均跨零。相对旧学习型组合及旧普通岭，分别高 **3.79%** 和 **5.46%**。纯实测候选相对自身锚和直接矩均增加误差。未使用该设施结果改变源种子或冻结规程。 [封存的发报顺序](facility/issue.json) · [Poitiers 原始配对](facility/paired.csv) · [完整逐帧图](facility/poitiers_mse.png)

部署入口只读取 20 帧历史。实测、混合参考分别在 0.02 和 0.04 s 实际发报，各窗四次原生去噪，无未来标签读入，合计新增 16 次去噪。与缓存复算的物理 RMS 差均小于 5.1×10⁻⁶ m/s。 [真实单轨迹核对](online/) · [独立命令入口](issue_factor.py) · [实测快档物理 MSE](score/factor_measured_42/measured_original_1_mse.png) · [实测快档相对 Native](score/factor_measured_42/measured_original_1_correction.png) · [实测慢档物理 MSE](score/factor_measured_42/measured_original_2_mse.png) · [实测慢档相对 Native](score/factor_measured_42/measured_original_2_correction.png)

## 复现

从本目录运行。正式训练共 30,240 次更新，源数据、缓存及权重身份随训练回执保留。联合损失入口最初对独立重训要求逐帧近位相等，原始记录保留。复核显示单域时距平均差最大 0.0067%，因此保留独立重训作同轮对照，并另行完整核对冻结锚身份。孤立评分的一次绘图错误发生在引用未参与该组的曲线时，改为只绘制实际存在的方法。零 Native 入口初次训练保留了冻结代理的自动求导记录，第二步失败，关闭代理梯度后从相同初值完整重训。 [首次数值复核](score_paired_mixed_bitwise_rejected.log) · [同锚与差值回执](score/paired_mixed_42/comparison_receipt.json) · [绘图失败原始记录](score_standalone_missing_plot_arm_rejected.log) · [零 Native 首次训练失败](zero_native_autograd_rejected.log)

```bash
source env.sh
python fit_paired.py --role mixed --smoke
python fit_factor.py --role mixed --smoke
python fit_isolated.py --role measured --smoke
for role in mixed measured; do
    python diagnose_pair.py --role "$role"
    python predictable_directions.py --role "$role"
    python fit_paired.py --role "$role"
    python score_pairs.py paired "$role"
    python fit_factor.py --role "$role"
    python score_pairs.py factor "$role"
    python fit_isolated.py --role "$role"
    python issue_factor.py --audit --role "$role"
done
python score_standalone.py
python zero_native.py
python score_zero_native.py
python replay_factor.py
python issue_factor.py --role measured --rate 2 --input observed.npy --output corrected.npy
```
