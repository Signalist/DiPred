# 揭示上一窗真值后的 20 帧残差预测

给定当前真实速度窗与上次归档的原始预测，预测下一次冻结主干的原始残差。每 20 帧重新起报，600 帧为连续 30 次预测。[中文实验报告](REPORT.md) · [数据与检查点来源](results/sources.json) · [阶段 I 选择](results/fixed-lock.json) · [阶段 II 选择](results/online-lock.json)

## 使用预测接口

在 TS 仓库根目录、CUDA 环境下运行。场使用原始物理速度单位，形状为 `[1,2,20,32,64]`，通道为 u、v。新轨迹构造新实例。每次返回的 raw、correction、issued 都是独立张量。下一次调用 predict 之前必须提供完整真值。

```python
import json
from research.revealed_residual_ts.data import OUT
from research.revealed_residual_ts.stream import Stream

lock = json.loads((OUT / 'fixed-lock.json').read_text())
stream = Stream(observed_20, 'trajectory-id', kind='ts', seed=42,
                steps=lock['steps'], draws=lock['draws'], gain=lock['gain'])
publication = stream.predict()
# 在这次发布之后，完整的下一窗测量才到达。
raw_residual, remaining_error = stream.reveal(measured_next_20)
following = stream.predict()
```

`kind='direct'` 是 SimpleRes-R，`b1` 是在本协议上继续训练的恢复版 3D SimpleRes，`mean` 只读历史残差的时间均值，`none` 是同容量无历史残差对照，`equiv` 接收前次原始预测。TS 默认使用源验证锁定的步数、样本数和引导强度，也可用 steps、draws 和 gain 显式复现单样本、四样本均值及正引导对照。默认 online 为 (0,0,1)，参数固定。有限在线试验传入 `online=tuple(online_lock['options'][kind]['selected'])`，元组依次为学习率、每窗更新数和回放对数。正学习率使用独立加载的权重与空的 Adam 状态。文件名参与噪声种子生成，部署中应保持轨迹标识稳定。

## 复现

参考环境为 Python 3.8、PyTorch 1.14.0a0+44dac51、CUDA 12.0、A100-SXM4-80GB，另需 numpy、pandas、h5py、matplotlib 和 pytest。默认使用原 RealPDEBench train_real、TS 上游发布的权重和缓存。可设置 DIPRED_DATA_ROOT 指向物理 HDF5，DIPRED_REVEAL_CACHE 指向可写的本地磁盘。独立重训时将 DIPRED_REVEAL_RESULTS 指向新的空目录。全场发布归档较大，保留到 audit 运行结束。发布的 CSV、权重和物理切片指纹足以在有原数据的环境中核验这些归档。

```bash
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
pkg=research.revealed_residual_ts
python -m "$pkg.data" fit selection
python -m "$pkg.sources"
python -m "$pkg.probe" fit
python -m "$pkg.train"
python -m pytest -q research/revealed_residual_ts/test_stream.py
python -m "$pkg.fixed"
python -m "$pkg.summary" fixed
python -m "$pkg.online"
python -m "$pkg.summary" tune
python -m "$pkg.summary" online
python -m "$pkg.probe"
python -m "$pkg.analysis"
python -m "$pkg.cost"
python -m "$pkg.audit"
```

独立重训命令直接保留四个正更新检查点。原实验另有一次种子 42 的筛选，其中只保留了验证最优点，随后按相同种子、数据和更新恢复中间检查点。该次额外运行的日志和权重也在发布目录中。[初筛逐步分数](results/pilot-ts-42.csv) · [选点变更的理由和边界](sampler-selection.json)

## 结果字典

- [逐物理帧 CSV](results/frames) 依阶段、队列、种子分文件。行主键为 file、window、model、channel、lead。start 是当时已知真实窗的首帧，目标从 start+20 开始。mse、dynamic、increment、mean_mse 使用相同空间和通道权重。increment 的首帧以刚揭示的观测末帧为起点。low、high 是块内去均值误差沿时间变换的功率，分别覆盖频率索引 1–3、4–10；它们是块统计，在同块 20 行重复。mean_mse 也是块统计。
- A 和 Q 分别是相对**同一阶段固定 SimpleRes-R**的二倍误差内积和输出差平方。A_mean、Q_mean、A_dyn、Q_dyn 保留块均值及去均值分量。corr_power 是相对原始主干的修正功率。peak 是该帧最大绝对速度。非有限或超过 H0 最大绝对速度百倍标为失败，失败轨迹保留。
- fixed 的 ts1、ts4 分别是单样本和四个预定样本的均值。ts 是验证选定的无引导 B3，guided 是同检查点、步数、噪声及样本数的 B4。guide1、guide4 总是显示最佳正引导强度，便于辨别验证选择零强度时的真实影响。raw 为 B0。冷启动所有方法均发布 raw。
- tune 是 5 文件验证流上全部在线候选。online 中 direct_online、ts_online 是源验证最好的正学习率试验；汇总中另派生允许选择零更新的 direct_selected、ts_selected。更新日志的 before、after 使用最后一次更新前后同一批已揭示样本及相同噪声。下一窗收益取下一次已经发布的原始成绩。no_last 分支使用最近一次更新前的权重、同一新输入和同一噪声，在真值揭示前归档，可单独检验最近一次更新的后效。[随后的真实误差](results/online-harm.csv)
- [逐文件及种子分解](results/file-fixed.csv.gz)、[完整提前量](results/lead-fixed.csv.gz)、[逐次起报](results/window-fixed.csv.gz)、[成对区间](results/paired-fixed.csv)、[起报重置](results/origin-reset-summary.csv)、[历史重构梯度](results/gradient-summary.csv)、[样本方差](results/dispersion-summary.csv)、[离线成本](results/offline-cost.csv)、[实测发布和更新开销](results/operational-cost.csv)。
- issues 文件记录读取历史、归档 raw 和实际修正量和整组已发布场的 SHA-256；全场文件位于缓存的 issued 目录。只有写入本窗发布字段后才读取对应 HDF5 目标切片。每一条实际发布的逐帧 MSE 都由独立审计从归档字段和 HDF5 重算。[审计收据](results/audit.json)
