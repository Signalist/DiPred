# 四帧前的尾流误差能否搬运到当前帧？

[研究结果](RESULTS.md) · [实测流场与反向搬运干预](measured_carrier.png) · [源验证逐帧物理 MSE](source_selection_mse.png) · [相对 Native 的逐帧降幅](source_selection_reduction.png)

本分支从 `wake-displacement@0bb5c7a` 建立，新增目录为 `research/observed_wake_modes`。主任务始终用 20 帧实测速度预测随后 20 帧，所有部署结果每窗调用一次原 DiPred，使用原归一化、单轨迹和四次原生去噪。研究代码与父提交权重共同构成完整交付。

## 数据、划分与监督

- 复用父实验的 31 条拟合轨迹（899 窗）、15 条源验证（60 窗）、12 条旧开发及 12 条历史轨迹（各 48 窗）。各组按原始 HDF5 文件互斥。主模型按原始文件等概率采样；同文件多个起点在统计中先平均，训练种子随后在文件内平均。5,000 次配对自助重采样的单位是文件。同一工况下的文件可能相关，区间不能外推至独立工况总体。两个旧队列均有历史使用记录。
- 冻结普通 SimpleRes（3,042 参数）与强神经直接模型（8,740 参数）均取父实验训练充分的源验证权重。强直接训练曾增加到 8,000 步。主干有 1,616,872 个冻结参数。[父实验训练及原始对照](../residual_state_20x20/RESULTS.md) · [本轮权重、缓存哈希与回放](verification.json)
- [prepare.py](prepare.py) 先验证四个原始缓存 SHA-256。拟合数据中的模态标签来自真实剩余残差；神经预测目标为完整 20 帧物理 MSE，优化统一除以 0.02²。对正交基，场损失等于投影系数误差加一个与参数无关的正交余量，训练代码保留这项常数。正式推理入口只接收已经观测的两分量速度。诊断中提供真实旧误差或真实滚动前缀的程序与部署分开。
- 误差符号统一为真值减预测；速度保留原物理尺度。POD 是把两速度分量和网格展平后，对同一窗的时间去均值速度场求空间正交模态。基由输入在每个窗口重新生成，无固定误差模板。计算时只分解 20×20 双精度 Gram 矩阵，奇异向量符号由对应绝对值最大的时间系数固定。主诊断四方向，每帧四个实系数，比较历史基、原生预测基、水平错置半幅的历史基。1 和 8 个方向检查秩敏感性。零能量方向不参与重建。
- 三种子主读出为 80→48→20 的 MLP，附加 4,868 参数。它分别在每个历史模态、预测模态或每个物理网格的单一速度分量上共享权重。输入为 20 帧观测、20 帧原生预测、最后一次去噪的完整输出与输出分支贡献差的时间系数。历史和预测以该窗口的已观测场均值为参照。同容量外部替换使用另一速度分量的历史与预测。各显式通路消融仍保留共用的完整强直接通路。拟合 1,200 步，batch 12，AdamW，学习率 0.001，每 50 步源验证选择，可选零增量。提供逐步训练 MSE、裁剪前梯度与原始验证曲线。种子 42 的原始首轮失败在 [screen.log](screen.log)。
- 下游搬运门（19→20→2，442 个可训练参数）冻结同种子的逐像素源读出。条件向量取两组八档空间相关、两个波动范数及提前量。门学习增益与有符号移动速度，以双线性取样叠加四帧前的预测修正；最初四帧引用同窗第一个合法预测源，位移时长按两帧实际间距确定。增益初始为零，速度偏置从训练诊断选出的 +1 开始并允许跨零。匹配混合门读相同当前和滞后场、相同 19 维输入，其两个输出分别自由缩放滞后源与当前源。二者同样训练 700 步，源验证每 25 步选择。门加源读出合计 5,310 个新增参数，含强直接通路的 corrector 共 14,050 个参数。所有神经训练只监督真实速度，无蒸馏。
- 位移以网格像素/物理帧计，每像素代表原生 32×64 网格的一个单元。只做沿数组宽度的经验移动，越界波动置零，另存中央 32 列的敏感性检查。这里没有识别闭合 PDE 推进算子。训练单文件起点 0 的 31 窗用于速度选择，冻结四个混合权重的诊断则使用全部 899 个训练窗。物理分量在所有场 MSE 中等权。

## 复现

在包含父提交依赖的完整检出中配置 CUDA 环境。原始数据与缓存路径使用该机器实际位置。如需重建父缓存，先运行父实验的 state_data.py。prepare.py 另写约 3.5 GB 本地中间缓存。逐窗衍生张量可从哈希固定的输入重建。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
export PYTHONPATH="$repo_root/research/residual_state_20x20:$repo_root/research/wake_displacement:$repo_root/Corrector-no-gt:$PYTHONPATH"
export DIPRED_STATE_CACHE=/tmp/dipred-residual-state-20x20
export DIPRED_MODE_CACHE=/tmp/dipred-observed-wake-modes
cd "$repo_root/research/observed_wake_modes"
python prepare.py
python train.py history
python train.py native
python train.py pixel
for mode in mean_history current external norms
do
    python train.py history --mode "$mode" --seeds 42
done
for mode in mean_history last_only external
do
    python train.py pixel --mode "$mode" --seeds 42
done
python probe.py
python renewal.py
python transport.py
python speed_probe.py
python carrier_test.py
python fit_driven.py
python boundary.py
python reissue.py
python summarize.py
python verify.py
python predict_wake.py measured_prefix.npy prediction.npy --arm transport --seed 42
```

独立推理输入形状为 [2,20,32,64] 或 [N,2,20,32,64]；输出为相同布局的未来 20 帧。支持 native、simple、direct、history、forecast、pixel、transport、mix。单窗统计包括所有模型、每个训练种子、文件、起点、提前量的 MSE、两倍有向内积与增量能量。逐轨迹表和配对统计分别见 [trajectory_seed.csv](trajectory_seed.csv) 和 [paired.csv](paired.csv)。三队列的 20 个真实提前量曲线均为 5:2。离线额外主干调用数及部署实际耗时见 [verification.json](verification.json)。
