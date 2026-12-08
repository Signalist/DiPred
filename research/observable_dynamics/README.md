# 残差状态的可观测性与跨窗读出

[研究报告](REPORT.md) · [研究日志](LOG.md) · [冻结模型和面板](results/freeze.json) · [轨迹配对结果](results/paired.csv)

所有预测的张量维度为 `[批量, 速度通道, 时间, y, x]`，使用物理量纲。冻结 DiPred、SimpleRes 及已有 CL 头的权重来自本仓库。长窗每次发出 20 帧，单条轨迹共 9 次主干调用。默认读出由源校准文件选定，其名字和 SHA-256 均在冻结清单中。

## 使用预测器

从仓库根目录运行 `source research/temporal_residual/env.sh`。需要能运行原生 DiPred 的 CUDA PyTorch 环境，以及 numpy、pandas、h5py、pyarrow 和 matplotlib。下列 `h` 是一批 20 帧真实历史，`meter` 按时间顺序提供各窗实测速度。

```python
from research.observable_dynamics.deploy import Predictor

short = Predictor("short", seed=42)(h)
long = Predictor("unobserved", seed=42)(h)
stream = Predictor("lttta", seed=42)
stream.reset(h)
for _ in range(9):
    forecast = stream.issue()
    measured = next(meter)
    mse_by_channel_and_lead = stream.score_and_reveal(measured)
```

`score_and_reveal` 使用内部留存的已发布副本计分，然后更新历史。调用方可以修改返回的预测副本。完全无观测接口只接受初始历史。指定 `method="spectral-shared"` 可复核最初的共享模型，`method="age-cosine"` 对应固定时间基，`method="age-teacher"` 对应只从实测历史起报的同构模型。三个任务都可用相同权重。

## 复算

翼型原始 HDF5 来自 `DIPRED_DATA_ROOT`。数值圆柱来自 `PIV_ARCHIVE/{controlled_cylinder,cylinder}/hf_dataset/numerical` 的 Arrow 文件。未设置环境变量时沿用原 CL 数据目录。冻结主干的标准化和四步生成过程沿用原实现。[数据入口](../temporal_residual/data.py) · [原 CL 复现说明](../temporal_residual/README.md)

以下命令从仓库根目录运行。已发布的权重可直接用于评估。完整重训会写入当前工作树，宜在独立的 CL 检出中复核。确认评分入口复用已有的逐模型归档；若要复算这些归档，请在独立副本中移动对应的 `results/score_*.npz` 后运行。逐字节回放和临时目录重训由最后两个审计命令完成。

```bash
source research/temporal_residual/env.sh
python -m research.temporal_residual.data fit validation calibration test
python -c 'from research.temporal_residual.external import prepare; prepare()'
python -m research.observable_dynamics.observability
python -m research.observable_dynamics.transition
python -m research.observable_dynamics.train 42 7 109
python -m research.observable_dynamics.diffusion 42 7 109
python -m research.observable_dynamics.shared 42 7 109
python -m research.observable_dynamics.clock_model 42 7 109
python -m research.observable_dynamics.intervene
python -m research.observable_dynamics.clock_reset
python -m research.observable_dynamics.score calibration --seeds 42
python -m research.observable_dynamics.score calibration --seeds 42 --tasks short --names diffusion-control diffusion-tape
python -m research.observable_dynamics.score calibration --names spectral-shared spectral-teacher spectral-plain age-learned age-cosine age-teacher
python -m research.observable_dynamics.materialize
python -m research.observable_dynamics.confirm test cylinder reserve gap
python -m research.observable_dynamics.state_confirmation test cylinder reserve gap
python -m research.observable_dynamics.geometry
python -m research.observable_dynamics.summarize
python -m research.observable_dynamics.mechanism_stats
python -m research.observable_dynamics.figures
python -m research.observable_dynamics.budget
python -m research.observable_dynamics.audit
python -m research.observable_dynamics.audit refit
python -m research.observable_dynamics.release
```

复核历史范围时，`reserve.py` 和 `exposure.py` 读取相邻 TS 工作树的历史索引。已提交的 [登记](reservation.json) 和 [区间审计](overlap-audit.json) 包含各来源哈希，常规评分只使用已登记的文件与起点。`freeze.py` 在首次确认前写入锁文件，已有发布锁时拒绝覆盖。若不同软件栈导致重训的系数或序列化字节不同，可在临时输出目录比较数值误差，使用发行权重重放锁定结果。

## 输出口径

- `score_{panel}_{task}_{method}_{seed}.npz` 保留文件名、起点、发布摘要、实际主干调用次数、基于真值与发布场计算的逐帧统计。用 `numpy.load` 读取，`frame` 轴依次是起点、窗口、通道、局部提前量、指标，`window` 少一个提前量轴。指标名称直接存于 `frame_keys` 与 `window_keys`。每行 `receipts` 顺次给出批起点、零基窗口序号、输入和发布内容的 SHA-256。
- [汇总](results/aggregate.csv)、[分通道分窗](results/blocks.csv)、[分工况](results/regimes.csv)、[逐文件](results/file-window.csv.gz)、[分种子](results/seed-mse.csv) 和 [轨迹配对区间](results/paired.csv) 可直接读取。翼型分组键为名义 Re，实际 Re 和攻角由文件名关联原 CL 元数据。
- [层级探针](results/observability.csv.gz)、[投影上限](results/projection-oracles.csv.gz)、[状态刷新](results/transition.csv.gz)、[一次真值替换](results/intervention.csv.gz)、[时间索引干预](results/clock-reset.csv.gz) 记录每次机制试验。闭环 Oracle 不进入合法预测指标。
- [推理成本](results/latency.csv) 的延迟是 batch=1、2 次预热、12 次同步运行的中位数和 P90。训练样本数与实测用时见 `training-*`、`shared-fit-*` 和 `age-fit-*`。归档的 `calls` 是实际批调用次数，短窗复用主干缓存时为零。部署的每个窗口都运行一次四步主干。
