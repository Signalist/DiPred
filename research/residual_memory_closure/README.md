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
