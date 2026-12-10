# 预测波动的位置误差与幅度误差

[研究结论](RESULTS.md) · [实测案例](measured_case.png) · [分支和缓存核验](verification.json)

20→20 是机制发现和选模任务。20→200 是另行提出的冻结权重自主滚动外推；整窗反馈每样本十次主干调用、四十次去噪；另测只接纳首帧的滑窗反馈，完成 200 帧需二百次主干调用、八百次去噪。各方法在同种协议下预算相同。两个任务分别报告。研究开始时远端 lagged-state-value、residual-state-20x20、corr、pdf 分别为 b4ad85d、6fd33c7、28a7423e、05b324e2。旧 lagged-state-value 的折外前态比 FIR 只降低 0.025%–0.045% 的下一帧误差，部署训练 11/12 选择零增量。corr 的调幅对照和 pdf 的 20 帧真实残差压缩试验分别提示幅度和重建需单独检验。曾有局部位移与长期滚动试验；本研究重新从原始单窗波动的实际位移开始度量，并以同一组原生输出来计算所有残差。[上一轮原始配对](../lagged_state_value/paired.csv) · [20 帧基线](../residual_state_20x20/RESULTS.md) · [旧幅度诊断](../../Corrector-no-gt/error_transfer/results/single_window_stage_amplitude_paired.csv)

## 实验怎么定义

- 速度网格为 2×32×64，坐标以当前数组的像素计。实测 20 帧的逐像素时间均值为 H，原生预测为 b，待诊断的波动为 w=b−H。Oracle 在每帧的四个 16×32 矩形区域各选两个数；两个分量的空间移动共享一个二维位移。四块分区固定，采样来自整幅场，跨图像边界夹取最近像素。幅度机制分别缩放两个速度分量。两类主诊断均有 25 个动作，包括原预测；位移横纵各 −2 至 +2 整像素，幅度乘数各为 0、0.5、1、1.5、2。三种基线上均使用同一个原生 w，分别以各自真实剩余误差为目标。全空间无参数的方向/范数恒等分解仅用来描述场差，与可校正比例分别报告。
- 另测上一帧 oracle 动作或首帧 oracle 动作复用、反向动作、±4 像素范围、分量独立的非负最优增益、平移与增益联合拟合、0.5 像素网格及平移的奇偶分量。使用真实误差的这些结果只出现在离线诊断。允许每帧根据真值重新选动作的自由度远高于部署估计，扩大范围后的最佳值只适用于该动作族。
- 仅使用父实验校验缓存。拟合 31 条轨迹、899 窗；源验证 15 条、60 窗；旧开发和历史各 12 条、48 窗。两个旧队列已有研究使用史。所有选择都使用源验证。按原始文件等权采样和汇总，起点和种子在轨迹内聚合。5,000 次配对区间按原始文件重采样。基线为 Native、训练至 8,000 步后选出的原架构 SimpleRes 和冻结强神经直接 corrector。
- 参数读出为 186→32→2 的神经网络。各区输入归纳自训练标准化后的已观测速度、原生预测、同次去噪激活的均值/均方根，固定随机投影和全 20 帧的四个固定时间投影压缩输入。比较相同宽度下的完整历史、压到窗均的历史、只给当前显式预测帧、内部信号换为同维外部信号，以及仅提前量、位置和范数。各消融检验额外的显式通路，其他合法通路仍可能编码相关内容。回归使用训练真值拟合的 oracle 动作标签，以源验证动作 MSE 选择（0–600 步，每 100 步）。固定随机矩阵只用于压缩合法输入。最终方法独立用真实完整预测损失训练。
- 方法保留已有 8,740 参数的完整直接校正路径。新增神经头预测每区域的两个连续数，位移头做显式双线性取样，gain 头调整分量幅度，add 做区域内自由双通道加法。错位重训对照使用沿宽度循环移半幅的波动载体生成位移增量。所有分支的输入、参数、批次和训练上限相同。add 代表该预算下区域加法，另外保留原有高维直接网络作为竞争方法。三种子 42/7/109；1,200 步、batch 12、AdamW、学习率 0.00075、物理 MSE 除以全局常数 0.02²，仅最后输出层零初始化。每 100 步在源验证选一次，允许选零步。每个种子保留最优权重和整条验证曲线。修正后的方向和幅度由神经头学习；部署没有 oracle 标签、规则择帧、模板或蒸馏。
- 20→200 每个文件以 0 和文件末端可容纳 220 帧的起点运行；39 条轨迹、78 个起点，所有文件满足长度要求。初始 20 帧进入模型，另外 200 帧只在完成滚动后评分。每个方法独立反馈自己的上一窗完整输出，位移所用历史均值也随自己的预测更新。Native、Simple、Direct 各一份权重；shift/gain 三种子；额外 add 用预先固定的种子 42。在线读取本窗的直接预测只为估计同历史上的即时效果，不需要第二次主干调用。按时间分开记录总收益、即时修正收益和两者之差（历史变化项），只解释数值路径，不作物理因果推断。
- 参数探针、受控动作、真实图、方法训练、滚动均可单独复现。可见纹理阈值取拟合集位移差分能量中位数。图例中 oracle 读取标签，reverse 是同权重人为翻转位移。每个时间趋势图使用全部 20 或 200 个实际提前量。

## 复现

在完整分支检出中配置父实验的 CUDA 环境以及对应原始流场。缓存和数据身份见 verification.json、父研究 results/cache.json 及 rollout200/protocol.json。本机分支采用精简工作树，父项目的 Python 依赖来自同版本的原工作区。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
export PYTHONPATH="$repo_root/research/residual_state_20x20:$repo_root/Corrector-no-gt:$PYTHONPATH"
export DIPRED_DATA_ROOT=/path/to/train_real
export DIPRED_STATE_CACHE=/tmp/dipred-residual-state-20x20
cd "$repo_root/research/wake_displacement"
python oracle.py
python diagnose.py
python range_check.py
python subpixel.py
python legal_probe.py
python visibility.py
python method.py
python symmetry.py
python case_figure.py
python summarize.py
python rollout200.py
python rollout_analysis.py
python long_case.py
python stride.py
python stride_analysis.py
python stride_trace.py
python reset_diagnostic.py
python gain_control.py
python gain_analysis.py
python extra_files.py
python audit.py
python forecast.py observed.npy predicted.npy --arm gain --seed 42 --windows 10 --stride 20
python forecast.py observed.npy sliding.npy --arm native --seed 42 --windows 10 --stride 1
```

父缓存缺失时可用 research/residual_state_20x20/state_data.py 重建。推理只接收 [2,20,32,64] 或含 batch 维的物理速度数组。默认一次预测 20 帧。选择 10 窗返回 200 帧。[20 帧全部原始结果](method/frames.csv.gz) · [200 帧全部原始结果](rollout200/frames.csv.gz)


逐帧滑窗只接纳每次原生整窗的首帧，滚动拼接末 19 帧；序列中的非有限输出会令独立入口报告首个无效块。两种反馈同队列对比只取每个文件起点 0，固定种子 42，额外文件试验单独计分。各方法共用的研究评估器同时提取合法特征并计算同历史的直接预测，耗时含这部分诊断开销。比较纯主干耗时可参考父实验的 cost.csv，实际主干调用和去噪数在本研究独立点验。

[完整 20 帧 MSE](mse_source_selection.png) · [完整 20 帧相对 Native 改善率](leads_source_selection.png) · [整窗反馈 200 帧 MSE](rollout200/source_selection_200.png) · [两种反馈的完整轨迹与失效数](stride/paired_completions.csv) · [12 个额外文件的来源限制与分组结果](RESULTS.md)
