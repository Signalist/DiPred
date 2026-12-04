# 起报重置后的历史残差信息

本目录使用提交 `8b30333dddf6ec1c016045a351ac21e84ad47814` 的固定预测器、发布原场、数据与选模协议，所有新结果写在本目录。主任务是每 20 帧揭示真值。[中文结论](REPORT.md) · [逐条轨迹与交叉拟合划分](results/sources.json) · [协议](protocol.json)

## 复现

在仓库根目录运行。使用原实验的 Python 3.8、PyTorch / CUDA 及原始物理速度场 HDF5。设置 `DIPRED_DATA_ROOT` 可指定 RealPDEBench 的 train_real 数据目录，沿用上游的路径解析。脚本会在 `.cache/reset-innovation` 保存充分统计量、逐值发布归档和必要的恢复缓存；需要足够磁盘空间。独立重训请使用提交的新工作副本，备份本研究的 results 后运行。上一次研究的模型、原始结果及代码均保留。

```bash
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1
p=research.reset_innovation
# 如果缺少上轮训练和源验证缓存，从已发布冻结权重重新生成。
python -m research.cross_backbone_residual.data fit val
python -m "$p.common"
python -m "$p.matched"
python -m "$p.innovation"
python -m "$p.followup"
# 如果缺少上轮 .cache/cross-backbone-residual/issued 全场，恢复用到的参考列。
python -m "$p.references"
python -m "$p.evaluate"
python -m "$p.gate_test"
python -m "$p.audit"
python -m "$p.summarize"
python -m "$p.diagnostics"
python -m "$p.stability"
python -m "$p.verify"
python -m pytest -q research/reset_innovation/test_protocol.py
```

`references` 重现原先六个独立文件一组的修正器批形，主干始终 batch=1。每窗先归档并刷新磁盘，再读取目标。已有完整原场时可直接跳到 evaluate。audit 将所有重复参考列的物理 MSE 和旧版原始表逐项配对。gate_test 为源验证触发的条件模型另出增量表，并在评分时回读物理场。

## 在单条流上使用

```python
import torch
from research.cross_backbone_residual.data import predictor
from research.reset_innovation.evaluate import forecast, load_models

back = "dipred"
net = predictor(back)
model = load_models(back)["innovation1"]
previous_raw = previous_history = None
h = first_true_20  # 原始单位，[1,2,20,32,64] CUDA
with torch.inference_mode():
    for step in range(number_of_windows):
        b = net(h)
        p = forecast({"innovation1": model}, h, b, previous_raw, previous_history)["innovation1"]
        archive_and_publish(b, p)
        observed = receive_next_true_20()
        raw_residual, final_error = observed - b, observed - p
        previous_raw, previous_history, h = b.clone(), h.clone(), observed.clone()
```

同一冻结主干有一套源验证锁定的权重。rank-one 输出通路包含一个跨 3×3 邻域和 40 个历史通道的线性读出，再用一个 40 维输出向量恢复两个物理通道、20 个未来提前量；每个空间位置具有自己的学习到的响应幅度。文件边界清空历史。

## 如何核查

- `matched-*.csv`、`combined-*.csv`、`innovation-*.csv` 保存每个岭系数的训练与完整源验证分数。`crossfit-*.csv` 保存整轨迹嵌套留出分数。`gate-*.csv` 和 `gate-lock.json` 记录条件化分支的推进依据。闭式方法每种约束拟合一次。[权重清单](results/lock.json)
- `frames-{dev,test}-{back}.csv.gz` 每行对应一条轨迹、一个发布窗口、一个模型、一个通道和一个提前量。原始 MSE、窗内均值、去均值动态、相邻增量均使用物理单位平方。`A_raw/Q_raw`、`A_none/Q_none`、`A_full/Q_full`、`A_g0/Q_g0` 的参照分别是原始、锁定无历史岭、锁定完整岭和辅助 G0。`A_mean/Q_mean` 及动态两列以无历史岭为参照，只有整窗平均才能相加。条件化分支的原始指标在 `gated-frames-*.csv.gz`。[矩阵](results/matrix.csv) · [文件配对区间](results/paired.csv)
- `connections-*.csv.gz` 是每文件旧提前量、旧通道、3×3 偏移、新提前量、新通道上的**实现贡献**。A 为该项和无历史参照剩余误差的两倍点积；Q_share 为与完整新增输出的点积，允许为负。3×3 偏移按行优先编号 0–8，4 为中心。求和所有旧通道、提前量及偏移，平均新通道、提前量和文件，可还原残差通路的分配量。重拟合的当前条件通路也对总改善有贡献。完整物理坐标的功率与协方差在 `components-*.csv`。[提前量热图](results/leads-and-transfer.png)
- `coverage.csv` 按训练轨迹覆盖率记录实际训练与源验证误差；闭式解直接达到指定问题的解。对应岭路径、训练数据覆盖曲线和逐次推理计时保留在 results。[训练覆盖曲线](results/coverage.png) · [岭路径](results/source-fit.png) · [推理成本](results/timing.csv) · [核验](results/audit.json)
