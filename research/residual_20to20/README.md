# DiPred 20-to-20 残差修正

每个样本包含连续 20 帧真实观测和紧接的 20 帧预测标签。冻结的 DiPred 从观测生成一次主干预报，各修正器使用同一预报与同一观测。评估量为接下来 20 帧的物理 MSE。相邻谱正则、当前预报内部的谱递推和固定错配均使用这 20 帧的候选残差场。真实残差用于训练和离线重建诊断。

| 角色 | 物理轨迹数 | 使用方式 |
|---|---:|---|
| 拟合 | 41 | 训练修正器、物理归一化、训练 CNN 编解码器 |
| 选择 | 5 | 记录 20-to-20 分数，Re 16500 |
| 评估 | 12 | 冻结后评分，Re 6300、7575、26700 |

三类数据在轨迹身份及 Reynolds 档上互斥。此前的工作使用过这批开发轨迹，因此评估属于探索性复核。训练预算和方法在本轮评估前固定。每次数据读取均为指定起点的连续 40 帧。源模拟数据由 RealPDEBench HDF5 提供，包内保留生成的残差张量及每个确切切片的校验值。

## 对照

- Native 是原扩散预测。C0 是 Simple Residual Corrector。
- CS、CM 是原 PDF 的 A，即子空间或模态连续性。R0 是 B，即完整残差递推。RS、RM 将两类方法分别组合。
- CLS 和 CLM 把连续性施加到冻结的 CNN 坐标。CLS_random 使用随机冻结编码器。CLS_shuffle 在相同预测目标上打乱时间对应。
- ZSVD、Z0 与 ZSVD_shuffle 使用同一个隐空间递推架构及训练预算。比较自适应秩 4 投影、完整特征和错配谱特征。P0、PSVD 在原物理 Patch 坐标中做相同对照。
- 冻结 CNN 仅由拟合集的同帧完整和秩 4 残差重建训练。CNN 训练预算为每种子 400 步，修正器使用 300 步共享同族热身和 600 步正式训练。学习式与随机冻结编码器分别可用来诊断特征学习的贡献。

## 复现

在 DiPred 根目录运行。实际使用的 Python、PyTorch、CUDA、GPU 与冻结模型哈希见归档的 `provenance.json`。

```bash
export DIPRED_DATA_ROOT=/path/to/realpdebench-competition/data/train_real
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
run=.cache/residual-20to20
python -m pytest -q research/residual_20to20/test_protocol.py research/structured_residual/test_protocol.py
python -u -m research.residual_20to20.run fit "$run"
python -u -m research.residual_20to20.run assess "$run"
python -m research.residual_20to20.results "$run" research/residual_20to20/results
```

独立推理使用 `python -m research.residual_20to20.predict checkpoint.pt initial.pt output.pt`。输入和输出均为 `[B,2,20,32,64]` 的物理速度张量。每条评估轨迹等权，先平均同一轨迹的起点，再对轨迹做 5,000 次配对抽样。正改善表示相对对照减少 MSE。

[20-to-20 研究结论](REPORT.md) · [逐帧改善图](results/lead_mse.png) · [权重与数据清单](results/manifest.json)
