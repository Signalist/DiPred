# 冻结 DiPred 的单窗空间残差隐状态实验

任务是用 20 帧实测速度预测随后 20 帧。只接受一次原生 DiPred 预测。研究结论及数值见 [RESULTS.md](RESULTS.md)，旧分支核查见 [prior_evidence.md](prior_evidence.md)。

## 数据和模型

复用 corr 中 31 条拟合、15 条源验证、12 条旧开发、12 条历史轨迹的固定起点，窗口数依次为 899、60、48、48。每条轨迹内部各起点等权，轨迹之间等权。开发和历史文件都有此前使用记录。只有源验证集选择 checkpoint。四个队列按原始文件互斥。

[缓存回执](results/cache.json) 记录 X、原生输出、六个去噪信号组成的输入特征张量、目标、归档参照预测和各 split 的 SHA-256，以及原主干、归一化、原协议、参照权重和各起点。特征保留后三次原生调用的完整输出和分支贡献之差，空间使用可逆的 4×4 像素重排。只有构建缓存时计算竞争方法，监督为实际速度减同次原生预测。部署入口独立运行，接收实测速度数组。拟合输入标准化仅使用训练窗，预测损失对两速度分量等权，训练值用共同物理尺度 0.02 缩放。物理 MSE 等于缩放 MSE 乘 0.0004。

直接网络在 8×16 空间网格上编码每个物理帧的 320 维输入。可学习的 20×20 时间混合读取完整窗口，局部 3×3 卷积提供空间上下文。每个隐状态包含 16 个通道。初始化由编码后首帧和全窗特征生成。k1 每步读取前态的全部通道；k4 将同样的 16 通道分为四组，分别读取前 1 至 4 状态，各组在卷积中混合。FIR 使用完全相同宽度、参数、全窗编码和延迟通道分组，用先前的编码特征直接计算输出。每条增量分支独立训练，始终加在同一份冻结直接预测上。所有增量头仅最后输出层初始为零。

状态移除重训（removed）用当前特征代替所有延迟状态；初始编码器在此消融中无有效连接。detach 保留前向递推，仅切断来自先前预测状态的反传，对合法初始化保留梯度。reset 每步用本窗口合法初态替换历史，mismatch 在同一原始轨迹的四个起点间轮换先前状态，zero_initial 只置零初始化。center 分支将送入更新的特征减去完整合法窗的时间均值，当前帧直接解码路径保留原特征。center 的 FIR 对照实施同一改变。

## 复现正式结果

在包含父提交所需代码和权重的完整分支检出中运行。系统需能读取原始 HDF5 并运行冻结 DiPred 的 CUDA 环境。大缓存约 5 GB，按原始流场和发布权重重建。以下命令中的路径填写为本机 HDF5 目录。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
export PYTHONPATH="$repo_root/Corrector-no-gt:$PYTHONPATH"
export DIPRED_DATA_ROOT=/path/to/train_real
export DIPRED_STATE_CACHE=/tmp/dipred-residual-state-20x20
cd "$repo_root/research/residual_state_20x20"
python state_data.py
python fit_state.py --arms direct_long --steps 8000
python fit_state.py --arms simple_fit --steps 8000
python fit_state.py --base direct_long --arms fir k1 k4 --seeds 42 7 109 --steps 1800
python fit_state.py --base direct_long --arms removed k1_detach k4_detach --seeds 42 7 109 --steps 1800
python fit_state.py --base direct_long --arms fir_center k1_center --seeds 42 7 109 --steps 1800
python fit_state.py --base direct_long --arms fir k1 k4 --seeds 42 7 109 --steps 3600 --output-dir budget_extension
for seed in 42 7 109; do python probe.py --arm k1 --seed "$seed"; done
python probe.py --arm k4 --seed 42
python optimization_audit.py
python evaluate.py --extended
python verify.py
python audit_cli.py
python release_audit.py
```

正式验证每 100 步一次，允许选第零步。每次更新用 12 个真实窗口、有放回按轨迹采样。每个种子所有匹配臂共享同一串窗口。源数据没有增加主干采样。主实验每臂每种子 21,600 个抽样窗口，双倍预算为 43,200；直接和 Simple 各 96,000 个。发布旧线性和旧 Simple 单独标记。每步优化记录包括缩放 loss、帧段 loss、增量能量、状态方差、裁剪前总梯度范数、裁剪后编码器与状态更新梯度范数。归档各次训练实际选择步数、最后一步、每个种子的权重和完整验证曲线。零步、初始化和第一批梯度可从训练记录复核。旧 Simple 为 480 步的发布权重，本轮 simple_fit 使用原网络和相同的 8,000 步训练上限。

[逐窗结果](results/windows.csv.gz)、[逐原始轨迹和种子](results/trajectory_seed.csv)、[全部逐帧误差](results/lead_raw.csv.gz)、[轨迹配对区间](results/paired.csv)、[训练与验证拟合](results/optimization_fit_held.csv.gz)、[预算对照](results/budgets.csv)、[实际成本](results/cost.csv) 和 [重放与权重身份](results/checks.json) 可直接复核。配对区间先在一条原始轨迹内平均起点和种子，再对原始轨迹有放回抽样 5,000 次。种子共用冻结直接权重。图中每个点对应一个实测提前量。

[probe.py](probe.py) 的小读出只拟合训练窗直接修正后的剩余残差，帧 2–20 在相同位置评价。当前特征、状态各 16 维，联合读出使用等宽的当前特征加状态或加冻结直接特征；共同控制含提前量、平方项、局部范数和截距。以相同的训练集矩求解固定岭系数 0.001。真实首帧、真实前帧和预测前帧为离线对照。PCA 只在诊断中拟合训练残差，并将真值与预测增量投影到同一个 16 维坐标系以比较尺度和方向。各物理帧的部署隐状态直接从预测损失学习。

## 从实测前缀推理

```bash
python state_forecast.py measured.npy forecast.npy --arm k1 --seed 42
python state_forecast.py measured.npy direct.npy --arm direct
```

输入和输出均为原物理尺度的 `[2,20,32,64]` 或带 batch 维的 `[N,2,20,32,64]` NumPy 数组。每个样本各有一个 20 帧窗口、一次轨迹和四次主干去噪。默认输出冻结神经直接基线。

## 首轮诊断归档

[直接分支小样本日志](results/train_tiny_direct_42.csv) 和 [FIR 小样本日志](pilot/results/train_tiny_fir_42.csv) 记录了相同 2 个真实训练窗口上的 100 步拟合。先运行 `python fit_state.py --arms direct --steps 1600 --tiny`，再以其选择权重冻结运行 `python fit_state.py --base direct --arms fir k1 k4 --steps 1200 --tiny`。在独立检出执行这组早期实验即可复核 `pilot/` 中的分支权重与日志。另存 3,600 步直接和 Simple 的中间预算实验。所有正式增量实验均使用 8,000 步验证曲线选出的直接基线。

