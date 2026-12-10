# DiPred 整窗时序编码与跨窗隐状态

输入和发布场的形状均为 `[批次, 2, 20, 32, 64]`，通道为物理单位的 u、v。A 发布一次。B 从首段真实历史出发，连续回填本模型的九个发布场。C 每次发布并保存独立副本，测量到达后先计分，再更新历史和状态。权重在部署时冻结。[中文报告](REPORT.md) · [方法](METHOD.md) · [执行记录](execution.md) · [登记与调整](program.md) · [主比较](results/primary.csv) · [决策](results/decisions.csv)

## 读取已发布模型

在仓库根目录运行 `source research/temporal_residual/env.sh`。下例用一条源校准轨迹重放 C，真实应用由调用方提供初始历史和随后到达的测量。传入 `"REF"` 可走同接口的协议强基础。B 将 task 改为 `"unobserved"`，调用九次 `issue()`。A 使用 `"short"` 并调用一次。[推理实现](deploy.py) · [冻结模型及匹配对照](results/lock.json)

```python
from research.residual_memory_closure.common import ck_name
from research.residual_memory_closure.deploy import Predictor
from research.residual_memory_closure.lock import verify
from research.temporal_residual.evaluation import origins, load_block

task, seed = "lttta", 337
family, kind = verify()["selected"][task].split("-")
model = Predictor(task, ck_name(family, kind, seed, 32), seed)
case = origins("calibration")[:1]
model.reset(load_block(case, 0))
for j in range(9):
    issued = model.issue()
    measurement = load_block(case, j + 1)
    frame_scores, window_scores = model.score_and_reveal(measurement)
```

## 复现与数据

计算环境为 A100 80 GB、Python 3.8、PyTorch 1.14.0a0+44dac51 和 CUDA 12.0。翼型 HDF5 通过 `DIPRED_DATA_ROOT` 定位，受控圆柱源通过 `PIV_ARCHIVE` 定位。沿用上轮的主干、SimpleRes、协议强基础、短窗缓存和 205 段训练历史。逐段重建方式、文件选择及校验值见上游记录。所有新方法的增量权重均保存在本目录。[上轮复现与数据准备](../residual_autoresearch/README.md) · [源数据校验](results/integrity-source.json) · [历史面板校验](results/integrity-historical.json)

在另一个独立 checkout 中，先备份本目录的 `results` 并建立同名空目录，保留上游研究的 `results` 与数据缓存。运行 `bash research/residual_memory_closure/reproduce.sh` 可重训、重新锁定并评分。发布的训练时长、批调用和设备条件逐项可查。在算力共享环境中，延时与训练墙钟随负载变化。失败和作废的历史执行保存在原台账，可复现脚本走修复后的发布路径。[复训命令](reproduce.sh) · [逐次实际命令](results/experiments.csv) · [资源账](results/resources.json)

只复核已发布权重和分数时，可在独立 checkout 运行下列命令。复核需要对应物理输入。审计会在本目录追加运行记录。

```bash
source research/temporal_residual/env.sh
pkg=research.residual_memory_closure
python -m "$pkg.integrity" historical
python -m "$pkg.audit" final
python -m "$pkg.analysis" final
python -m "$pkg.figures"
```

`results/legal` 每个归档保存原物理评分器的逐帧、逐通道、逐窗指标，含文件、起点、输入与发布指纹。`tables` 给出轨迹配对区间、种子分布、工况、区域、u/v、频带、幅相、波动功率及逐文件最坏窗口。单次特权刷新仅存于 `results/oracle`，解析波正对照仅存于 `results/controls`。[文件清单与 SHA-256](results/artifacts.csv) · [历史失稳重放](results/historic-811-9843.csv) · [最终审计](results/audit-final.json)

发布后可从仓库根目录运行 `python research/residual_memory_closure/verify_remote.py`，在全新裸仓库核对 CL 的树及关键文件，回执写入本地缓存。

## 残差输运与时空 Gram 消融

用冻结 SimpleRes 自主回填的训练及源校准历史，在原始评估网格上计算逐通道 Pearson 相关。对每条轨迹先平均起点，再按 Re 汇总。空间位移采用有效重叠区，无环绕。全域、上游和下游均保留 dx=-6…6、dy=-2…2 的所有值。G 的 20×20 轴涵盖同窗及相邻窗，另汇总 0…179 的全部时滞。在训练集选定位移后应用到源校准集，避免把取最大值本身当作输运证据。动态残差按窗去时间均值。

四组使用同一无窗龄输入预测头、种子和每臂 120 次更新。Temporal 只监督零空间位移的非对角时间元素。Spatial 只监督同时间的非零位移。Spatiotemporal 同时监督时间和空间。辅助目标使用原始动态残差在 2×4 网格上的相关关系。λ 扫描采用标准窗内 Gram，粗调 λ 0.005、0.05、0.5 只在源校准评分。

| 组别 | 整体 MSE gain | Dynamic MSE gain |
|---|---:|---:|
| Gram λ=0.005 | +0.068% [+0.007, +0.188] | +0.020% [+0.000, +0.074] |
| Gram λ=0.5 | -2.144% [-4.330, -1.013] | -0.926% [-1.609, -0.585] |
| Gram λ=5 | -6.185% [-12.689, -2.838] | -2.070% [-3.803, -1.468] |
| Gram λ=50 | -7.673% [-16.230, -3.319] | -2.350% [-4.732, -1.498] |
| temporal | +0.004% [-0.263, +0.481] | +0.039% [-0.152, +0.514] |
| spatial | +1.236% [-0.020, +3.770] | +0.248% [-0.099, +1.252] |
| joint | +0.265% [-0.223, +1.223] | +0.107% [-0.120, +0.725] |

上表是翼型历史测试的 20→180 配对结果，区间按物理轨迹 Bootstrap。远期 360 帧评分使用同一权重，结果与区域相关性、三种子逐帧和逐窗数值一起存于[长表 CSV 的 8 个分片与校验索引](results/spacetime-gram-index.json)。[实验配置与 SHA-256](results/spacetime-gram-protocol.json)。

`pandas.read_csv(path, compression='xz', chunksize=250_000)` 可逐分片读取。索引记录顺序、行数及 SHA-256。

```bash
source research/temporal_residual/env.sh
p=research.residual_memory_closure
python -m "$p.cl_source"
python -m "$p.cl_correlation"
python -m "$p.cl_correlation" --long-lag
python -m "$p.cl_spacetime" --phase lambda
python -m "$p.cl_spacetime" --phase coarse
python -m "$p.cl_spacetime" --phase factorial
python -m "$p.cl_spacetime" --phase extrapolate
python -m "$p.cl_spacetime_results"
```
