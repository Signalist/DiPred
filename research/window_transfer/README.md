# 20→200 整窗延迟揭示的误差传递实验

[中文报告](REPORT.md) · [固定协议](protocol.json) · [验证选择与权重哈希](results/freeze.json) · [发布文件校验表](results/artifacts.csv)

从仓库根目录运行。依赖 PyTorch、NumPy、pandas、PyArrow、Matplotlib 和 Pillow。本轮复用上一轮已经校验的真实流缓存和冻结权重。[上轮缓存、数据位置与恢复方法](../horizon_scale/README.md)

```bash
export PYTHONPATH="$PWD/../Forecast/Runtime/.deps:$PYTHONPATH"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -m research.horizon_scale.package restore
python -m research.window_transfer.package restore
```

实际部署从最近 20 帧速度场生成完整预测。输入 H 的形状是 [1,2,20,32,64]，输出和揭示的 Y 是 [1,2,200,32,64]。issue_time 是 H 最后一帧的物理时刻，每次增加 4。每条物理轨迹重新 reset。同一轮已有共享的冻结原生预测时，也可调用 Session.issue，B 与其输出使用 [1,10,2,20,32,64]。

```python
from research.window_transfer.common import setup
from research.window_transfer.predict import Session

setup()
stream = Session('GF', seed=42, adapt=False)
stream.reset()
issued = stream.forecast(H, issue_time)
# 将 issued 固定、评分，获得完整 200 帧实测值后再揭示。
stream.reveal_fields(Y)
next_issued = stream.forecast(Y[:, :, -20:], issue_time + 4)
```

## 从数据复现

```bash
python -um research.window_transfer.audit
python -um research.window_transfer.panels register
python -um research.window_transfer.legacy
python -um research.window_transfer.legacy_endpoint
python -um research.window_transfer.train
python -um research.window_transfer.panels acquire
python -um research.window_transfer.provenance
python -um research.window_transfer.checks graph
python -um research.window_transfer.checks final
python -um research.window_transfer.score assessment external long
python -um research.window_transfer.analyze assessment external long
python -um research.window_transfer.supplement train assessment external long
python -um research.window_transfer.map_curves assessment external long
python -um research.window_transfer.verify fit assessment external long
python -um research.window_transfer.comparisons
python -um research.window_transfer.evidence
python -um research.window_transfer.figures
python -um research.window_transfer.cost
python -um research.window_transfer.package create
python -um research.window_transfer.package example
python -um research.window_transfer.release_check
python -um research.window_transfer.package ledger
python -um research.window_transfer.package check
```

PIV_ARCHIVE 可指定有 cylinder/hf_dataset/real 与 controlled_cylinder/hf_dataset/real 分片的目录。外部翼型使用上一轮的八条完整流。long 为本轮单独登记的圆柱迁移面板，其两个流动类别在统计表按 cohort 分列。train 会跳过有完整训练回执的运行。全新训练可在干净检出恢复上一轮权重与缓存后使用本目录代码，并给新训练腾出独立的 results 输出目录。

## 数组与统计口径

- results/scores/队列/方法/种子.npz 的 v 轴是起报、通道、完整的 200 个提前量、八个物理统计量，metrics 列出名称。依次为实发 MSE、Native MSE、C0 MSE、相对 C0 的方向项、增量能量，以及实发、Native、C0 的相邻帧增量误差。第一帧的时间差均从最后一帧真实 H 起算。文件名标明同权重干预或 A1。
- 配套的 csv.gz 是起报回执。包括每次发出的 SHA-256、原生和 C0 的 SHA、上窗反馈源、起报时间、更新前后计数、预测与揭示耗时。干预在读入实际快照后由模型执行。每个种子的实发 float32 场顺序写入工作区 .cache/window-transfer/issued/队列/方法，每个窗口按 block, channel, frame, height, width 存储。
- results/analysis/队列 下的 paired 按完整物理轨迹配对，gain 的分母为 ref。同一轨迹内均值后对轨迹等权。trajectory-seed、round、file-channel、channel-lead 分别提供逐文件逐种子、逐次起报、逐文件通道、逐提前量通道结果。summary 中 gain_base、rho、amp、direction、energy 均相对 C0 剩余误差，gain_native 单独以 Native 为分母。full 含四轮，cold 是首轮，second 是第二轮，post 含第二至第四轮，later 是第三和第四轮。last 是第 200 帧。
- 两个 example NPZ 来自同一真实第二次起报，包含 H、B、Y、前窗 B/R 和七种实际预测。[样本来源](results/example.json) · [H、标签与原生预测](results/example-1.npz) · [实际修正场](results/example-2.npz)
