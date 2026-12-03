# 物理残差的局部相位与自主预测

[研究报告](REPORT.md) · [可否定假设](HYPOTHESIS.md) · [20 帧协议](protocol.json) · [200 帧逐块协议](long_protocol.json) · [200 帧逐帧协议](frame_protocol.json)

输入为物理量纲的 u、v 速度，形状为 `[batch, 2, 20, 32, 64]`。冻结主干每次原生输出 20 帧。短程实验直接修正该块。长程逐块协议每 20 帧更新一次状态，闭环采用刚发出的修正场作为下一次主干输入。逐帧协议每次取主干输出的第一帧，单帧修正器只读取该帧的 u、v，随后从 20 帧历史队列删除最早一帧并追加新预测。各轨迹仅在起点读取真实历史。短程主协议、同 Re 诊断、长程协议、逐帧协议对应 `results/{cross,same,long,frame}`。文件名含 `assessment` 的原 12 条跨 Re 轨迹是历史开发证据。旧 DY 与 PDF 的所有原始发布仍位于原目录。

## 从已发布权重预测

在仓库根目录解压修正器。推理环境需要仓库自带的冻结 DiPred 权重。示例使用长程闭环训练的种子 42。预测入口只接受真实历史，后续窗口完全由模型生成。[推理代码](predict.py)

```bash
mkdir -p .cache/mechanism-weights
tar -xzf research/residual_mechanism/results/models.tar.gz -C .cache/mechanism-weights
python -m research.residual_mechanism.predict history.pt issued.pt \
  --horizon 200 --stride 20 --kind Tangent \
  --checkpoint .cache/mechanism-weights/long/42/closed_Tangent-physical.pt
```

`--kind Native` 可直接运行同频率的零修正。加上 `--open` 将未修正的 B 写入历史。逐帧模型选择 `--stride 1 --kind FrameDirect` 或 `FrameTangent`，读取 `frame/42/` 下同名权重。逐帧闭环的失稳结果见报告，输出保留模型的原始值。短程直接基线选择 `--horizon 20 --kind SimpleRes`、`cross/42/SimpleRes-physical.pt`。

## 重建实验

从仓库根目录运行。短程输入是旧 DY 发布的三个缓存，代码逐次核对原 SHA-256 和案例清单，缺少缓存可先按旧项目说明从真实 HDF5 切片和冻结主干恢复。额外跨 Re 面板使用原 HDF5 的 u、v，每个切片都校验历史登记哈希。独立翼型面板来自 RealPDEBench 实测 foil Arrow 分片，只在完成冻结后读取其速度载荷。登记时需要能通过 Git 读取 corr 提交 `28a7423` 的五份既有名单。在仅检出单分支的仓库中可先用 `git fetch origin corr` 获得对象。软件环境为项目 PyTorch、NumPy、pandas、h5py、PyArrow、Matplotlib、Pillow，正式训练与推理使用 A100。原 data/train_real 与实测 foil/hf_dataset/real 是两个不同的数据来源。[原 DY 缓存重建](../dy_state/README.md) · [翼型登记和物理重采样](panels.py)

```bash
export PYTHONPATH="$PWD/../Forecast/Runtime/.deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export DY_CACHE=.cache/dy-residual
export MECHANISM_OUT=.cache/mechanism-replay/results
export MECHANISM_CACHE=.cache/mechanism-replay/fields
export DIPRED_DATA_ROOT=/path/to/realpdebench-competition/data/train_real
export FOIL_ROOT=/path/to/foil/hf_dataset/real
mkdir -p "$MECHANISM_OUT"
python -m research.residual_mechanism.diagnose
python -m research.residual_mechanism.local_probe
python -m research.residual_mechanism.panels register
for seed in 42 7 109; do
  for protocol in cross same; do
    python -m research.residual_mechanism.train "$protocol" "$seed"
  done
done
for protocol in cross same; do python -m research.residual_mechanism.geometry "$protocol"; done
python -m research.residual_mechanism.score freeze
python -m research.residual_mechanism.panels acquire
python -m research.residual_mechanism.score score
python -m research.residual_mechanism.analyze cross same
```

200 帧逐块训练时，每批四条记录连续走十个块，每块做一次监督更新。闭环臂在同一批内使用上一次实际发出的修正场，下次调用前截断梯度。该训练检验模型面对自身输入时的局部纠错，未做跨十个主干调用的全轨迹反传。开环臂使用共享的十块原始预测缓存。单帧模型从同一历史出发，以单帧步长的未修正预测缓存训练，然后分别在固定输入及实际逐帧回写下评估。每种方法按预设的物理验证指标选点。[逐块训练](long_train.py) · [逐帧训练](frame.py) · [全程评分与误差传播分解](long_score.py)

```bash
python -m research.residual_mechanism.long_data fit selection
for seed in 42 7 109; do python -m research.residual_mechanism.long_train "$seed"; done
python -m research.residual_mechanism.frame cache fit selection
python -m research.residual_mechanism.frame train 42 7 109
for mode in long frame; do python -m research.residual_mechanism.long_score "$mode" freeze; done
python -m research.residual_mechanism.long_data assessment
python -m research.residual_mechanism.frame cache assessment
for mode in long frame; do
  python -m research.residual_mechanism.long_score "$mode" score selection assessment
done
python -m research.residual_mechanism.analyze long frame
python -m research.residual_mechanism.compare_horizons
python -m research.residual_mechanism.pulse
python -m research.residual_mechanism.cost
python -m research.residual_mechanism.verify
```

## 证据文件

| 文件 | 含义 |
|---|---|
| `*-raw.csv.gz` | 每种方法、种子、完整轨迹、起点、通道和预测步的原始物理指标，`before` 是修正前 MSE，`mse` 是修正后 MSE，`direction` 是方向收益，`energy` 是更新能量。 |
| `*-flow.csv.gz` | 长程闭环相对 Native 的先前回写传播量，以及当前修正对自身原始预报的增量。两段净改善之和等于总体净改善。 |
| `*-stability.csv` | 各种子和窗口的首个非有限预测步及成功输出的有限步数，整段评分保留失败。 |
| `trajectory.csv.gz`、`lead.csv.gz`、`blocks.csv` | 逐轨迹、逐种子逐通道逐帧、每二十帧分段的 MSE 与物理误差分解。 |
| `seeds.csv`、`summary.csv`、`paired.csv` | 各种子、逐通道均值、以完整轨迹为单位的 5,000 次配对区间，同时给出改善轨迹数与剔除最大变化轨迹后的增益。确定性估计器使用种子标识 0。 |
| `<seed>/training.json`、`motion-fit.json` | 参数、数据或采样流、拟合和验证曲线、选点、训练成本、权重校验。20 帧卷积模型的 `-final` 指固定第 480 步。 |
| `latency.csv`、`*-cost.csv` | 单机推理计时，以及 200 步部署路径实际评分时间和主干额外调用数。 |
| `freeze*.json`、`panels.json`、`*-cache.json` | 模型与选点冻结、数据登记及原始物理切片回执。初始冻结和最终冻结之间的短程评分器修复更正了 NPZ 字段名，逐帧评分器修复记录了非有限路径；对应权重和样本名单保持相同哈希。 |
| `models.tar.gz`、`SHA256SUMS` | 完整权重、独立证据文件的校验清单。检查已发布数据可运行下方命令。 |

```bash
(cd research/residual_mechanism/results && sha256sum -c --quiet SHA256SUMS)
```
