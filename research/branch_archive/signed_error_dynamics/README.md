# 20→20 速度场的带符号修正与传播余项

[实测结果](RESULTS.md) · [逐原始轨迹与种子](trajectory_seed.csv) · [逐帧原始数据](frames.csv.gz) · [实测单点翻转](case.png) · [权重及核验回执](verification.json)

## 数据和训练

从 local-error-source 的 708b4fc 建独立分支。冻结 DiPred、原归一化、四步采样器和种子 42 的强直接修正器。每个输入是一个真实 20 帧窗口，输出随后全部 20 帧。两个物理速度分量保留在 32×64 原评价网格。无未来回填、额外采样、蒸馏、模板监督或人工首帧开关。

[上游缓存清单](../residual_state_20x20/results/cache.json)给出主干权重、每个原始文件和起点、四个去噪时刻、归一化与内容 SHA-256。[派生缓存回执](../observed_wake_modes/verification.json)给出本实验实际读取的各张量包身份。两个旧校准工况从 [HDF5 窗口清单](../local_error_source/calibration_inputs.json) 重新计算并复核哈希。拟合 31 条轨迹 / 899 窗；源验证 15 / 60；旧开发和历史各 12 / 48；5025 与 19050 各 5 / 20。开发、历史和校准均有使用史，全部模型只在拟合集更新，在源验证选 checkpoint。校准组以数据文件名前缀表示；CSV 的 re 保存文件内数值。没有新盲测轨迹。

模型以每文件等概率抽取 batch 10，用完整 20 帧物理速度 MSE 除以常数 0.02² 训练。AdamW 学习率 0.001、衰减 0.0001、梯度范数上限 2。各输入通道的 RMS 仅从拟合窗口计算。训练的 corrector 启用 cuDNN TF32，独立入口沿用原主干的 FP32 设置。每 50 步在源验证上按原始轨迹等权选最低损失，含零步。第一轮 600 步单种子，主要机制比较扩至 1,500 步和种子 42、7、109，批次顺序在每个种子内匹配。旧分支的非递推和递推初筛都保留。原始训练记录中空白的 val 表示该步没有评价验证集。

## 输入、模型与对照

- legacy 使用旧网络的四组完整序列，每个速度分量单独读取观测波动、相对观测均值的原生预测，以及同次去噪的两组输出特征。所有新网络的空间主编码器相同，三层扩张卷积形成 15×15 感受野。作为尺度参照，父实验训练集选出的水平速度为一格/帧，常用四帧滞后对应四格，真实样本的长度和移动速度另存 regimes.csv。
- absolute 加入绝对观测均值和分量身份。aware 再提供直接修正后的绝对预测和已有修正量。joint 进一步打开另一分量。所有屏蔽均作用在编码器输入，屏蔽对照的有效自由度相应减少。motion 将历史波动沿观测速度搬到观测末时刻。raw 直接预测真实速度减 Native 的原始残差，以 Native 作为参考预测，已有修正通道置零。
- fixed_phase 和 moving_phase 共享同一空间编码器、逐提前量解码器、完整全窗输入、参数量和优化设置。前者在原坐标读观测末帧及其前 1、4、8 帧，后者按该样本真实历史的滞后相关速度，在每个目标提前量回读这四帧的上游位置。越界的附加波动特征置零；原始系列仍在。envelope 采用相同回溯几何及边界，但附加信息改成观测历史的局部 RMS，检验位置和幅值能解释多少。输出是经真实速度监督学习的神经校正量。
- phase_driven 在上述 Q 输出上，学习以相邻时刻自身估计为输入的 T。T 使用三点可学习水平卷积核和逐像素、逐帧、逐分量的有符号门。首帧仅由网络初始化。phase_init 仅传播首帧；phase_fir 使用同参数门和卷积核，读取前一帧独立估计，计算图没有递归依赖；moving_phase 是移除传播后完整重训的对照。phase_driven_source_only 是同权重关闭反馈的干预。训练时均完整展开，不读未来真实误差。
- remainder 和 phase_q 单独学习相对旧传播器的余项；对应的完整误差读出分别是 joint 和 moving_phase。参考传播器取父实验仅在 31 条拟合文件第 12–20 帧拟合的 7/6/5/4 帧滞后系数。所有时刻只累加已存在的滞后；首帧目标为真实剩余误差。余项目标训练仅用于诊断，评分时只从预测余项和自己的历史递归重建输出。离线恒等式逐窗口用真值检查。

## 统计口径

全窗 MSE 使用所有像素、两分量和全部帧，gain 为 100 × (1−候选 MSE / 指定基线 MSE)。各起点和训练种子先在原始文件内平均，再对文件等权。paired.csv 为 5,000 次原文件配对重采样，区间只反映当前队列内文件间差异。跨工况不确定性和训练种子离散性不能由此替代。完整误差、原始残差和参考余项使用各自分母。frames.csv.gz 里 target=q 的行只评分离线标签，oracle_targets.csv.gz 单列真值旧误差可移去的能量。

方向余弦及热点保留完整场；热点取双分量合计能量最高十分位，和过去 20 帧方差排序直接对照。符号命中按真实分量能量加权，剔除低于各目标和分量训练绝对值中位数的点，阈值由时间与空间各隔一点的训练子样本确定。符号先验按训练文件等权、分量、提前量和流向半区拟合能量多数符号。翻转事件要求相隔 4 帧的两端都超过阈值且符号相反，按两端较小能量加权，同时命中两端才计分。flip_correct / flip_weight 为原始能量求和后的事件命中率。物理误差与方向指标独立计算。所有案例和阈值用于描述，没有按测试表现筛选部署样本。

## 复现与推理

在完整 checkout 的仓库根目录设置运行环境。大规模中间缓存可按父实验 README 重建；各实测输入、旧模型和新增权重都通过清单定位。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
export PYTHONPATH="$repo_root/research/local_error_source:$repo_root/research/observed_wake_modes:$repo_root/research/residual_state_20x20:$repo_root/Corrector-no-gt:$PYTHONPATH"
cd "$repo_root/research/signed_error_dynamics"
python train.py legacy aware joint remainder driven fir init motion
python train.py fixed_phase moving_phase raw
mkdir -p screen600
for arm in legacy aware joint remainder driven fir init motion fixed_phase moving_phase raw; do
  cp "${arm}_42.pt" "${arm}_42_training.csv.gz" screen600/
done
python train.py moving_phase phase_fir phase_driven phase_init fixed_phase aware joint remainder --steps 1500 --seeds 42 7 109
python train.py envelope phase_q raw absolute --steps 1500 --seeds 42 7 109
python fit_audit.py
python state_use.py
python past_transport.py
python diagnose.py
python summarize_signed.py
python regime_test.py
python direction_budget.py
python case_maps.py
python verify_signed.py
python predict_signed.py observed.npy prediction.npy --arm moving_phase --seed 42
```

独立推理入口只接受物理量纲的 [2,20,32,64] 或 [N,2,20,32,64] 观测张量；输出同布局的未来 20 帧。验证程序从真实历史重走主干、核对缓存与逐帧评分，并执行一次独立文件输入输出往返。时延取单样本、GPU 同步、三次预热后二十次的中位数。对时延做跨机器或不同 batch 比较时需要重测。

prefix_backtest 在已观测的前八帧估计速度和时间均值，仅用第八帧波动预测随后仍属于 X 的第 1、4、8、12 帧。与静止保持相比，两种方法逐样本使用同一有效网格，排除越界取样。CSV 的两个误差列以 0.02 为速度单位；按二者的比计算收益。coherence 用完整观测窗的四帧滞后相关最大值；corr_length 为观测波动的流向空间相关首个低于 1/e 的格距，17 表示前 16 格均未下降到阈值。edge_share 用最左和最右各四列在全窗波动能量中的占比。
