# 固定传播器的局部误差场检验

[实验结论](RESULTS.md) · [完整 20 帧结果](paired.csv) · [核验回执](verification.json)

本实验从 observed-wake-modes 的 1f92349 建分支，以冻结 DiPred 的单窗 20→20 物理速度预测为任务。发布表中“direct”是冻结强直接模型，“simple”是充分训练的普通 SimpleRes。原始 CSV 中三项基线共用 arm=oracle 行组；只有 action=carried 的 oracle 行使用真实旧误差。

## 约定

- 监督目标为真实速度减冻结强直接输出。输入采用父实验的两速度分量、原生预测和同次去噪特征；相同 MLP 在两个分量间共享参数。局部模型和逐像素对照均有 7,220 个可训练参数，架构均为 80→48→48→20。在两层之间，局部模型的 24 个通道保留在当前像素，另外 24 个通道三三一组各读取一个相邻格点；边缘复制最近值。点对照在原格点读取全部 48 通道。旧版 4,868 参数发布模型额外参照。
- 源模型完整展开 20 帧，以共同尺度 0.02 缩放的物理 MSE 训练。AdamW，学习率 0.001，权重衰减 0.0001，batch 12，900 步，每 75 步在固定源验证上选点。输出层初始为零。每个折只从该折拟合样本计算输入 RMS，原始训练文件等权采样。全拟合模型取 42、7、109 三个种子。三折检验使用种子 42；7 个雷诺数组按数值排序循环分给三折，整组所有文件和起点留出。训练文件数分别为 18、21、23，每个拟合文件恰有一次折外估计。所有折共用 15 条源验证文件选步，折外对象只包括本次训练的源模型。
- 传播速度沿用父实验的观测滞后相关选择，混合系数逐项从父提交 [系数表](../observed_wake_modes/carrier_coefficients.csv) 读取。主检验选 state=true_previous、policy=history_speed、target=after_direct，按滞后 7/6/5/4 的系数分别为 0.031034、0.027347、0.012747、0.519337。叠加当前源时使用同父表 target=after_source 冻结系数。预测窗起点之前没有源场，各滞后从相应前帧可用时开始贡献。第 8 帧起四项齐全，另报与父实验一致的第 12–20 帧。平移用双线性插值，超出网格的波动置零。
- 统计先在每个原始文件内聚合各起点及种子，再对文件等权。文件级成对自助重采样 5,000 次。实际误差热点以两速度分量能量最高的 10% 网格判定，并对阈值处并列作分数计数。符号命中用对应真实分量能量加权，零值乘积计半分。逐帧同时保留有符号余弦、错置场对照、原始 MSE、修正与剩余误差的两倍内积和修正能量。前述空间指标和速度 oracle 的正式晚段均固定为第 12–20 帧。
- 数据可用性已复核。本地 82 个同任务实测文件已在父项目登记；10 条旧校准文件在本次独立于源训练并以固定的四个等距起点评分，输入 SHA-256 见 [补测清单](calibration_inputs.json)。它们均有使用史。起步包中另外两个 60 帧示例由 make_example.py 生成正弦场。赛事官方仅公开训练数据，隐藏评价集留在评测容器，公开的示例 3750_0 与本地工况名相同。没有从这批材料得到新的独立确认集。[父项目来源核对](../../results/corrector_distribution_study/DATA_PROVENANCE.md) · [赛事官方数据说明](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDE-Competition-Data/blob/main/README.md)

## 复现

需要父提交的模型与数据，CUDA 环境和原生 20 帧预测缓存。若缺少派生缓存，先按 [父实验复现说明](../observed_wake_modes/README.md) 运行 prepare.py。本实验在训练前核对派生缓存的四个 SHA-256。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
export PYTHONPATH="$repo_root/research/observed_wake_modes:$repo_root/research/residual_state_20x20:$repo_root/research/wake_displacement:$repo_root/Corrector-no-gt:$PYTHONPATH"
export DIPRED_STATE_CACHE=/tmp/dipred-residual-state-20x20
export DIPRED_MODE_CACHE=/tmp/dipred-observed-wake-modes
cd "$repo_root/research/local_error_source"
python run_fit.py
python evaluate_source.py
python calibration.py
python sign_test.py
python summarize_local.py
python verify_local.py
python predict_local.py observed.npy predicted.npy --action combined --seed 42
```

部署入口接收物理量纲的 [2,20,32,64] 或 [N,2,20,32,64] 观测速度，返回未来 20 帧。可选 current、carried、combined，分别代表当前源、仅传播旧源及两项共同作用，三者均叠加在同一强直接预测上。CLI 与同 batch 在线计算逐值一致。第 12–20 帧复现父提交给真实旧场和旧版预测旧场时的已发表贡献。
