# 跨主干的 20 帧残差预测

研究目录内含直接修正、完整残差联合加噪的 TS、只对未来加噪的 TS，以及闭式求解的线性读出。每次发布后才揭示下一组真实速度场。每条轨迹新建流实例。模型在评价期间固定。[中文报告](REPORT.md) · [固定协议](protocol.json) · [主干来源与拟合文件](results/sources.json)

## 流式接口

在仓库根目录的 CUDA 环境运行，输入使用原始物理单位，形状为 `[1,2,20,32,64]`。

```python
from research.cross_backbone_residual.data import OUT, loadjson, predictor
from research.cross_backbone_residual.train import WEIGHTS, restore
from research.cross_backbone_residual.evaluate import Stream

back = "delta_fourstep"
kind = loadjson(OUT / "screen-selection.json")[back]
head = restore(WEIGHTS / f"{back}-{kind}-42-confirm.pt")
stream = Stream(initial_true_20, "trajectory-id", predictor(back), {kind: (head, 42)})
fields = stream.predict()
# 保存 fields["raw"] 和 fields[kind] 后，接收本次真实测量。
raw_error = stream.reveal(measured_20)
next_fields = stream.predict()
```

`raw_error` 是测量减去当时归档的冻结主干预测。流中最多保存最近八个已揭示残差。历史不足时用显式掩码，冷启动共同发布原始预测。每条流在 reveal 前拒绝再次 predict。[发布与揭示](evaluate.py) · [因果测试](test_protocol.py)

## 复现

使用 Python 3.8、仓库的 PyTorch/CUDA 环境、RealPDEBench 原始 u/v HDF5。原始权重的来源审计另需历史 Forecast 运行目录。设置 `DIPRED_DATA_ROOT`、`DIPRED_FORECAST_RUNS` 可更改数据及历史运行位置。恢复后的四套确定性权重、归一化和新修正器均随结果提供。当前 DiPred 复用上游仓库已有的冻结点预测权重。独立重训可在同一提交的新工作副本中将本目录的 results 移到备份目录后从头运行。已完整训练且有逐步及验证日志的试验会被跳过。独立文件最多六条成批运行修正器，主干逐文件以 batch=1 起报。每个文件本地临时归档刷新后才读取真值，整组完成后持久化到共享存储。全场发布归档在仓库的 `.cache/cross-backbone-residual/issued`。

```bash
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1
pkg=research.cross_backbone_residual
python -m "$pkg.data" recover fit val
python -m "$pkg.replay"
python -m "$pkg.mechanism" fit val
python -m "$pkg.shared_error" fit val
python -m "$pkg.linear"
python -m "$pkg.spatial"
python -m pytest -q research/cross_backbone_residual/test_protocol.py
python -m "$pkg.study"
python -m "$pkg.budget_extension"
python -m "$pkg.evaluate"
python -m "$pkg.rollout"
python -m "$pkg.long_fit"
python -m "$pkg.long_direct"
python -m "$pkg.rollout_summary"
python -m "$pkg.audit_rollout"
python -m "$pkg.mechanism" dev test
python -m "$pkg.shared_error" dev test
python -m "$pkg.summary"
python -m "$pkg.diagnostics"
python -m "$pkg.audit"
```

## 如何查原始数据

- 原始 FP32 对照在首次日志中曾使用 screen 标签，归档时统一标作 legacy。后续 screen 是共同训练精度的横向筛选。
- [优化记录](results/traces)中，loss 文件逐次记录训练目标和裁剪前的梯度范数；直接模型另记录当批物理 MSE、A、Q。curve 文件记录固定训练探针、完整验证集、训练起终点和所选检查点的训练集成绩。TS 同时记录两段损失、独立未来噪声的单样本及四样本均值预测。
- [逐帧 CSV](results/frames)依评价队列和主干分文件，每份再按完整轨迹分成两半。file、window、model、channel、lead 是行键。修正对应正式发布场减同窗的 raw。A 和 Q 以同窗该主干的原始误差为参照，均值及动态分量沿 20 帧窗划分。均值、动态两部分的方向项与能量项在整窗平均后分别相加回到 A、Q；单个提前量还可能包含交叉项。首帧增量误差以最后一个已观测真值为共同起点。
- [完整矩阵](results/matrix.csv)、[逐文件与通道](results/files.csv.gz)、[完整提前量](results/leads.csv)、[逐窗](results/windows.csv.gz)与[配对区间](results/paired.csv)均使用等轨迹权重。seed 表示独立的训练种子。线性最小二乘结果为确定性拟合，用 0 标识。
- [实际训练成本](results/budget.csv)、[部署计时](results/timing.csv)、[扩散噪声级](results/noise-levels.csv)与[物理全场核验](results/audit.json)用于复核机制和代价。

## 20→200 连续外推

只给初始 20 帧。分块滚动时把全部 20 帧预测回填；逐帧滚动时只发布并回填第一个提前量，再移入下一步。每种步幅均独立跑原始主干、只修正输出、修正输出并回填三条路径。采用相同源验证选好的 3×3 无历史残差读出。三次起报互相独立，同一文件内等权，再按完整文件等权。训练仍是原来的 20 帧任务。仓库附逐提前量物理误差及全场 SHA，本机完整归档在 `.cache/cross-backbone-residual/rollout`。[长滚动实现](rollout.py) · [汇总](results/rollout-matrix.csv) · [分块曲线](results/rollout.png)

另在三个主要主干上用训练轨迹拟合十段 1×1 读出。每段在所属策略自己生成的历史上训练，以该段真值监督。整个 200 帧的验证 MSE 选择共同岭系数。逐段修正权重、原始训练和验证误差、逐文件长滚动误差均可复核。[长滚动训练](long_fit.py) · [权重](results/rollout-weights) · [对比矩阵](results/rollout-trained-matrix.csv) · [独立全场审计](results/rollout-audit.json)

长滚动另附一个完全读取初始 20 帧、直接输出 200 帧真实场的监督线性对照。它使用相同训练和验证起点，独立选择岭系数。[直接场预测](long_direct.py) · [物理 MSE](results/rollout-direct-matrix.csv)
