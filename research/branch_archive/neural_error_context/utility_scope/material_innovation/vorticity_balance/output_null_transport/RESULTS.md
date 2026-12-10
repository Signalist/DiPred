# 末层速度行空间、局部零空间与观测输运

在原始 20→20、单轨迹四步 DiPred、相同物理标度下，拆开终端卷积直接能够读出的部分和局部零空间，再以原件配对检验二者的预测效用。原始实测和四数值面板均有既往使用史。旧 Poitiers 单列，十二条独立确认原件继续封存。

## 真实卷积代数与数值回执

冻结末层的 40×432 局部矩阵具有秩 40。提取完整行空间和 48 个从中心格坐标投影得到的零空间方向。末层权重对这些局部零空间基的最大消去误差为 **4.48×10⁻¹⁶**。在每个实际观测窗口的末次激活上，以 64 位算术重建池化后的线性速度，全部 740 个窗的最大重建 RMS 约为 **6.11×10⁻¹⁵**。原生发报本身的算术、权重、0 初始化和去噪顺序保持原样，复发原 Native 与其已发参考的最大物理 RMS 差约 **3.3×10⁻⁸ m/s**。限制在本次空间池化和 48 维投影上。 [采集协议](PROTOCOL.md) · [精确权重身份](features/receipt.json) · [逐窗复发校验](features/parity.csv)

## 读出零空间的匹配重训

七个候选使用同一冻结 Native 余带加回点、32 维末层特征、四次实际 clean 速度、短观测支持和等参网络。比较速度行空间、中心通道、零空间、在源上回归去掉与速度和过去运动相关的零空间、等局地范数的空间错置，以及只改观测支持的绝对值对照。所有新模型严格从零速度增量启动，第二次更新的观测、隐藏和当前特征分支均有梯度。

混合源种子 42 的直接零空间在原实测相对同锚点低 **0.71% [−1.19%, 2.07%]**，相对条件零空间的空间错置对照低 **1.93% [0.86%, 2.90%]**。同条件零空间对自身错置低 **1.22% [−0.10%, 2.32%]**。实际有符号回测相对同零空间的绝对值控制为 **−0.03% [−0.087%, 0.035%]**。纯实测零空间读出移植四数值面板，整窗 MSE 比同锚点高 **41.36%–52.97%**。纯数值零空间在较宽端点有 **1.03% [−0.57%, 3.51%]** 的下降，移植原实测整窗 MSE 高 **1.55%**。这些结果为保留原位置的特征提供了有限证据，跨介质与强点优势未建立。 [混合源](score/patch_mixed_42_480/paired.csv) · [纯实测源](score/patch_measured_42_480/paired.csv) · [纯数值源](score/patch_numerical_42_480/paired.csv)

## 实际观测输运与共同物理时刻

在原 20 帧内取两档共有的十个 0.04 秒观测时刻。以其三个严格前缀训练局地位移，两个短期目标均来自实际已观测速度。原实测 0.04 和 0.08 秒的原件等权短预测相对末帧持续性低 **53.43%** 和 **63.79%**。四数值面板分别低约 **84.88%–87.07%**、**88.50%–89.08%**。主干补偿读出使用同一位移从实际过去前向组织隐藏特征，完整预测仍直接以真实 20 帧 MSE 监督。 [过去窗内训练和留出](observed_motion/42/)

三个种子均固定同一冻结余带点。在原实测，零空间正向输运比等容量的静止与反向对照分别低 **1.27% [0.13%, 2.48%]**、**1.37% [0.28%, 2.42%]**。其相对冻结点的整窗降幅 **1.04% [−0.42%, 2.33%]**，快档为 **2.37% [0.69%, 4.16%]**，慢档为 **−0.29% [−2.24%, 1.51%]**。原实测的十个共同真实物理时刻上，相对反向低 **1.48% [0.32%, 2.54%]**，相对静止低 **1.09% [−0.02%, 2.29%]**。四个数值面板相对冻结余带点的完整预测均变差。 [三种子对照](score/transport_42_7_109_480_compact/paired.csv) · [十个实际物理时刻审计](common_phase/shared_leads.csv) · [逐帧 MSE](score/transport_42_7_109_480_compact/measured_original_1_mse.png) · [逐帧相对 Native](score/transport_42_7_109_480_compact/measured_original_1_correction.png)

相同骨架及输运读取速度行空间时，原实测相对冻结点的整窗降幅为 **1.85% [0.74%, 2.88%]**，在十个共同真实时刻为 **2.37% [1.23%, 3.43%]**。零空间分支相对行空间分支的整窗效果为 **−0.82% [−1.79%, 0.14%]**，原实测慢档为 **−1.46% [−2.69%, −0.44%]**。这把可复现的输运效果定位在终端速度已读出的方向范围内，尚未归到零空间。 [共同物理时刻与行空间对照](score/transport_42_7_109_480_compact/paired.csv)

把两档相同未来物理时刻增加到源训练的对称误差约束，所有目标都是各自真实速度。混合源种子 42 的原实测完整 MSE 相对普通输运训练低 **0.17% [−0.31%, 0.73%]**，相对错配实际物理时刻低 **0.29% [−0.26%, 0.80%]**。纯实测源分别低 **1.22% [−0.03%, 2.45%]** 和 **0.79% [−0.43%, 1.81%]**，跨数值 MSE 继续升高。由此保留普通输运为同等成本竞争。 [混合源时刻对照](score/clock_mixed_42/paired.csv) · [纯实测源时刻对照](score/clock_measured_42/paired.csv)

## 选择两介质同符号的模式

在真实共有十时刻的去窗均剩余速度上，分别计算实测、数值拟合组的局部有符号交叉响应。使用等秩的同向子空间、合计响应幅度最高、反向子空间和最大特征方差重训。两个介质分开计算，训练原件等权，且额外在互不相交的训练组上互测。所选同向模式的组内平均余弦为 **0.821**，另半组为 **−0.034**。新增读出在原实测整窗仅低 **0.22% [−0.75%, 1.09%]**，数值四面板相对冻结余带点均变差。组外不能复现的共向性无法支持新的纠正方向。 [互斥源组实际响应](agreement/42_480/source_repeatability.csv) · [等秩完整物理配对](score/agreement_42_480/paired.csv)

## 旧 Poitiers 与在线核验

固定种子 42、源第 0 外折和 480 步，在既有 5 个原件、35 窗上重发一次原生轨迹，局部行空间和四个阶段 clean 特征来自同一条轨迹。先封存预测再评分。行空间正向输运完整物理 MSE 为 **0.00080637 (m/s)²**，相对同冻结点低 **1.28% [−0.11%, 2.97%]**，相对零空间正向输运低 **1.59% [0.30%, 2.04%]**，相对同架构行空间静止低 **0.98% [−0.44%, 3.42%]**。相对既发强直接几乎持平，仍落后于更强的旧组合点估计。源折和旧强点训练折不同，保留此为旧设施的单种子结果。 [发报和评分隔离](facility/issue.json) · [外设施原始配对](facility/paired.csv) · [完整外设施 MSE 曲线](facility/poitiers_mse.png)

静态零空间和正向输运分别在同一实测文件两档物理时距从原始 20 帧重新发报。每窗恰好四步，两入口最大物理复算 RMS 小于 **6×10⁻⁶ m/s**。早期做行空间回构时混用了低精度矩阵乘法，失败记录保留。最终使用局部展开后再池化的 64 位独立核验，原生输出仍通过旧发报比对。在线旧历史入口局部需要梯度的实现也已在运行范围内验证。 [评估时钟与读出成本](online/) · [低精度失败原始记录](capture_first_precision_rejected.log) · [在线首次调用失败](issue_transport_inference_mode_rejected.log)

## 把输运位置和最强加回点分开

三个种子读取同一速度行空间、同容量、同样本顺序和同一位移估计。仅改为静止、反向或保范数空间错置。原实测的正向输运相对三者整窗 MSE 分别低 **1.54% [0.27%, 2.59%]**、**1.87% [0.70%, 2.78%]** 和 **2.42% [1.22%, 3.64%]**。去窗均误差分别低 **1.27%**、**1.62%** 和 **1.93%**。完整 MSE **0.00117829 (m/s)²**，较 Native 和 SimpleRes 分别低 **44.84%** 与 **44.64%**，比强冻结直接低 **2.51%**。相对更强的固定纯实测终态参考仍高 **10.41% [5.75%, 15.24%]**。四数值面板相对余带强点高 **0.40%–1.11%**。 [三种子行空间匹配](score/row_42_7_109/paired.csv) · [按种子绝对分数](score/row_42_7_109/seed_absolute.csv)

在完整冻结实测终态之后重训相同的行空间输运读出。部署端各窗口的冻结强点逐帧复算与已发值核对。若源训练使用组外终态头生成的加回点，原实测比冻结强点高 **6.54% [4.29%, 8.94%]**。训练也使用部署时同一终态头后，相对前一训练方式整窗低 **6.24% [4.49%, 8.39%]**，相对固定终态仅低 **0.10% [−1.37%, 1.43%]**，去窗均动态略高。原实测跨拟合训练的增量能量占冻结风险 **17.53%**，同强点训练变为 **5.88%**，与真实剩余误差的有符号对齐也随之变化。这一配对证实底座差异可以造成加回退化，校正底座暴露后仍缺少相对最强同种子实测预测的独立收益。数值仍远弱于余带强点。 [同权重加回点的逐帧复核](intact_anchor/42/receipt.json) · [底座暴露配对](score/intact_42/paired.csv) · [能量与对齐分解](anchor_exposure/diagnosis/summary.csv)

正式训练 **77,760** 次更新。740 窗特征重放共 **2,960** 次原生去噪，预检与两次精度核验失败另有 **224** 次，旧设施复放 **140** 次，独立入口 **16** 次，总计 **3,340** 次。主实验、训练、符号诊断和旧设施强对照均保留相同的数据与时间边界。在线首次失败发生在纯历史处理，早于 Native。所有错误日志按实际结果保留，失败没有计为模型 MSE。

下一轮优先把冻结预测在拟合和部署中的残差分布对齐。以同一个最强冻结参照和同一终端轨迹为起点，只评估能改变方向的状态及实测、数值的条件效用。在一批已用但源外的真实原件上过强点后，再考虑独立确认。

## 复现命令

```bash
source env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python capture_output_components.py --smoke
python capture_output_components.py
python fit_patch.py --smoke
python fit_patch.py
python fit_patch.py --role measured --arms row_physical null_hidden null_residual null_signed
python fit_patch.py --role numerical --arms row_physical null_hidden null_residual
for role in mixed measured numerical; do python score_patch.py patch --role "$role"; done
for seed in 42 7 109; do
    python learn_observed_motion.py --seed "$seed"
    python fit_motion_patch.py --seed "$seed"
    python fit_row_controls.py --seed "$seed"
done
python score_patch.py transport --seeds 42 7 109 --compact
python score_row_and_intact.py row --seeds 42 7 109
python audit_common_phase.py
python fit_alignment_modes.py
python score_patch.py agreement
python fit_clock_transport.py
python fit_clock_transport.py --role measured
python score_clock.py
python fit_intact_patch.py
python fit_anchor_exposure.py
python score_row_and_intact.py intact
python score_anchor_energy.py
python replay_patch_facility.py
python issue_patch.py --audit
python issue_patch.py --kind patch --arm null_residual --audit
python issue_patch.py --rate 1 --input observed.npy --output corrected.npy
```
