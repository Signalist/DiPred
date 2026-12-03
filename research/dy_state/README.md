# 真实端点预训练与迭代纠错

本轮以 `6f8993f` 的真实物理场缓存、归一化、网络和部署定义为基础。新代码和发布结果位于 `research/dy_state/`。原始实验在 `research/dy_residual/`。[原报告](../dy_residual/REPORT.md)

## 实验协议

每次 F 产生候选终点，在同一 I 上单独解码完整 20 帧。对第 k 轮的物理残差误差 E 和下一轮的物理更新 Δ，以双精度分别计算方向收益 2〈E,Δ〉、更新能量 〈Δ,Δ〉和 MSE 直接差。程序对每一窗口、每一帧验证恒等式。方向余弦以未中心化内积定义，在误差或更新的 RMS 小于等于 10⁻¹² 时留空。逐帧 MSE 先平均空间与通道，再平均同一轨迹的起点。同一组内的余弦用合并后的内积与二阶矩计算。所有更新量仅参与离线诊断。

2×2 比较保留原 300 步 A、物理时刻 [0] 或 [0,5,10,15] 及最终端点重插值。B 组在 301–600 步使用真实端点驱动状态与终点/lookahead 目标。无 B 组从 A 中未经训练的 F 开始，把这 300 步改为部署路径联合训练。第 601–1200 步统一重置优化器，采用原项目的学习率、窗口顺序和全路径损失。代码逐元素核对 A 中的 F 与同种子随机初值。SimpleRes 从头重新拟合。正式训练与评分统一使用 CPU，跨 Re 主实验沿用已归档的 GPU 阶段 A/B。五个学习方法都在总步数 300 记录早期验证分数，第 600 步另记录分叉边界，在 625、650、750、900、1200 五个时刻以相同的物理 MSE 选点，同分取早。Native 固定为零修正。

按原验证轨迹配对、对三个固定种子取平均，以 5,000 次整轨迹重采样给出百分比增益区间。用验证结果决定第三阶段。若任一时间表中去掉 B 的改善区间完全大于零，进行状态来源对照。若所有方法相对 Native 的验证增益区间下端均不大于零，进一步按相同 Re 的独立轨迹诊断泛化。同 Re 划分只使用原拟合集，每个 Re 内按固定散列保留一条轨迹选点、另一条轨迹作诊断评估，其余拟合。该协议的权重与统计量均重新训练或计算。历史评估轨迹仅作为开发证据。 [预设配置](protocol.json) · [分支选择](decision.py)

## 复现环境

在 DiPred 根目录运行。需要原实验的 PyTorch、NumPy、h5py、Matplotlib，以及 pandas。集群 Python 的实际 h5py 可从相邻 `../Forecast/Runtime/.deps` 加载。设 `DY_CACHE` 为原实验缓存，`DY_RUN` 为本轮运行目录。复现时使用独立的运行目录。对缓存和旧权重的读取会验证 SHA-256。

```bash
export PYTHONPATH="$PWD/../Forecast/Runtime/.deps:$PYTHONPATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export DY_CACHE=.cache/dy-residual DY_RUN=.cache/dy-state-replay
mkdir -p "$DY_RUN"
python -um research.dy_state.rounds cross --previous
python -m research.dy_state.groups cross previous
for seed in 42 7 109; do python -um research.dy_state.fit cross "$seed"; done
python -um research.dy_state.rounds cross
python -m research.dy_state.groups cross selected
python -m research.dy_state.decision
python -m research.dy_state.score freeze cross
python -um research.dy_state.score score cross
python -m research.dy_state.tables cross
```

从全新检出恢复输入时，先按原协议生成拟合、验证和评估的三个缓存，将旧 `results/models.tar.gz` 解压到 `DY_CACHE`。生成缓存应使用与已发布数据回执一致的真实物理切片与冻结模型。[原实验复现说明](../dy_residual/README.md)

仅重建所需输入时，在上述训练命令之前执行下列命令。环境变量 `DIPRED_DATA_ROOT` 指向原项目的 RealPDEBench `data/train_real` 目录。

```bash
mkdir -p "$DY_CACHE"
tar -xzf research/dy_residual/results/models.tar.gz -C "$DY_CACHE"
python - <<'PY'
import os
from pathlib import Path
import torch
from reliability.backbone import configure
from research.dy_residual.data import prepare
configure()
torch.use_deterministic_algorithms(True)
for role in ('fit','selection','assessment'):
    prepare(Path(os.environ['DY_CACHE']), Path(os.environ['DIPRED_DATA_ROOT']), role, 'cuda')
PY
```

[每轮分解](rounds.py)同时保存从零修正出发的每一轮物理 MSE、与 SimpleRes 的差和相邻候选差。表中 `before` 与 `after` 为物理场平方误差，`direction`、`energy` 和 `net` 分别为方向收益、更新能量和实际净改善。按轨迹的汇总始终给予每条完整轨迹相同权重。训练在归一化的残差上做 MSE，通道隐含权重为各自拟合标准差的平方倒数。性能表在物理速度单位下对两个通道等权。训练成本含阶段 A 与实际使用的阶段 B，跨 Re 表中的这两项使用旧运行的实测 GPU 时间，新增部分为本轮实测 CPU 时间。两种硬件的秒数分别保存在逐目标成本表中。推理计时采用新实验统一的 CPU、批次 2、预热 4 次及重复 12 次，给出每窗口修正耗时。

若 `followup.json` 中 `test_same_re` 为真，运行下列独立诊断。训练只从新划分中的 23 条完整轨迹拟合，各 Re 档各留出一条选点和一条评估，共 9 + 9 条。每条轨迹保留原三个起点。

```bash
for seed in 42 7 109; do
    python -um research.dy_state.fit same "$seed"
    python -m research.dy_state.audit same "$seed"
done
python -um research.dy_state.rounds same
python -m research.dy_state.groups same selected
python -m research.dy_state.score freeze same
python -um research.dy_state.score score same
python -m research.dy_state.tables same
```

`scores.csv` 的 `seed=mean` 表示先在种子间平均物理 MSE，再计算百分比增益。`vs_B-single` 和 `vs_noB-single` 是对应路径的独立单次训练基准。`paired.csv` 固定三个训练种子，对每条完整轨迹聚合各起点、20 步与两通道后成对重采样。`fixed-1200.csv` 保存所有学习方法在相同最终训练步的敏感性结果。`oracle.csv` 单独报告验证集上真实终点驱动的前 19 帧插值误差。发布权重归档中，方法名对应验证选中的权重，`-1200` 后缀对应足额训练后的权重。

独立预测可直接复用原仓库的 `predict` 函数。下例从本轮发布的归档读取种子 42 的跨 Re 无 B 单次预测模型。输入文件只包含物理量纲的 20 帧历史，网络同训练时一样对冻结主干的物理场做加性修正。

```bash
mkdir -p .cache/dy-state-infer
tar -xzf research/dy_state/results/cross/models.tar.gz -C .cache/dy-state-infer
python - <<'PY'
from pathlib import Path
import torch
from research.structured_residual.core import Native
from research.dy_residual.predict import predict
from research.dy_residual.train import load_model
from research.dy_state.common import schedule
arm = 'noB-single'
model, mean, scale = load_model(Path('.cache/dy-state-infer/42') / (arm + '.pt'), arm, 'cpu')
history = torch.load('observed.pt', map_location='cpu')
forecast = predict(history, Native(device='cpu'), model, mean, scale, schedule(arm))
torch.save(forecast, 'forecast.pt')
PY
```

日志 `gpu-preflight.log` 记录了初次 GPU 运行的部分 SimpleRes 训练过程。共享 GPU 上该运行耗时较长，正式 2×2 新增更新统一切换到四线程 CPU，并将入选时刻设在共同阶段开始之后。初次 GPU 试跑的模型与分数未参与选点或主比较。旧检查点的第一阶段诊断保留原 CUDA 推理后端。

## 发布与校验

[结论报告](REPORT.md) · [主协议逐种子成绩](results/cross/scores.csv) · [同 Re 逐种子成绩](results/same/scores.csv) · [原检查点逐轮分解](results/cross/previous-rounds.csv) · [本轮跨 Re 逐轮分解](results/cross/selected-rounds.csv) · [同 Re 逐轮分解](results/same/selected-rounds.csv)

在包含两个协议运行结果的环境中，以下命令核对所有种子和轨迹的 20 帧覆盖、末轮回插与普通部署前向评分的一致性，并打包检查点、数据表和日志。已发布资料可直接用校验清单检查。

```bash
python -m research.dy_state.release .cache/dy-state-package cross same
(cd research/dy_state/results && sha256sum -c --quiet SHA256SUMS)
```
