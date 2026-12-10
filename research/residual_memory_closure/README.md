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

## 五类 CL 的独立贡献

筛选只使用源校准，采用共享 SimpleRes 生成的闭环历史。入选后按当前预测头自行回填九窗，所有窗口共享参数、输入不包含窗龄。固定尺度为 0.02。将 Gram 目标端尺度分别改为 0.002、0.02、0.2 的数值检验保持预测端不变，原始差值见 scale-diagnostic。扩散阶段输入以同一速度通道的历史末帧为基准，早期通道排列试验标记为 legacy-feature 并保留原始数值。

### 翼型历史测试 20→180

| 方向 | 源校准入选 | 整体 MSE | 均值 MSE | Dynamic MSE | 波动能量比 No-CL → CL |
|---|---|---:|---:|---:|---:|
| gram | dynamic, XP, λ=0.05 | -0.279% [-0.579, -0.120] | -0.454% [-0.964, +0.154] | -0.217% [-0.354, -0.113] | 0.426 → 0.432 |
| conditional | continuous, XP, λ=0.05 | -0.367% [-0.990, -0.061] | -1.077% [-1.652, -0.422] | -0.112% [-0.510, +0.027] | 0.426 → 0.443 |
| cross-window | default, XP, λ=0.05 | +0.196% [-0.016, +0.619] | +0.777% [+0.183, +1.260] | -0.013% [-0.104, +0.200] | 0.426 → 0.420 |
| regime | split, XP, λ=0.05 | -0.676% [-1.780, -0.138] | -2.279% [-3.871, -0.449] | -0.102% [-0.279, -0.038] | 0.426 → 0.434 |
| diffusion | default, XPF2, λ=0.05 | -0.666% [-1.776, -0.128] | -2.331% [-4.961, -0.621] | -0.066% [-0.329, +0.196] | 0.469 → 0.462 |

正值为匹配 No-CL 的相对改善。区间为按物理轨迹配对的 95% Bootstrap。360 帧与对应的 180 帧使用相同权重。

### 翼型历史测试 20→360

| 方向 | 源校准入选 | 整体 MSE | 均值 MSE | Dynamic MSE | 波动能量比 No-CL → CL |
|---|---|---:|---:|---:|---:|
| gram | dynamic, XP, λ=0.05 | -0.744% [-1.356, -0.388] | -1.222% [-1.659, -0.788] | -0.479% [-1.134, -0.246] | 0.717 → 0.745 |
| conditional | continuous, XP, λ=0.05 | -0.994% [-2.137, -0.258] | -2.157% [-3.034, -0.901] | -0.352% [-1.137, -0.028] | 0.717 → 0.757 |
| cross-window | default, XP, λ=0.05 | +0.357% [+0.035, +0.772] | +0.934% [+0.208, +1.381] | +0.038% [-0.066, +0.164] | 0.717 → 0.710 |
| regime | split, XP, λ=0.05 | -1.417% [-2.602, -0.681] | -3.183% [-4.030, -2.045] | -0.441% [-1.077, -0.193] | 0.717 → 0.750 |
| diffusion | default, XPF2, λ=0.05 | -0.669% [-2.507, +0.812] | -1.709% [-6.358, +0.963] | -0.084% [-0.690, +0.809] | 0.829 → 0.795 |

正值为匹配 No-CL 的相对改善。区间为按物理轨迹配对的 95% Bootstrap。360 帧与对应的 180 帧使用相同权重。

源校准下没有两种兼容机制同时满足逐种子动态收益和波动约束，组合训练未触发。

设 `e(t)=预测场(t)−真实场(t)`，上横线表示在当前评分段取时间均值。均值 MSE 是 `mean_xy(ē²)`，动态 MSE 是 `mean_txy((e−ē)²)`，二者之和是整体物理 MSE。波动能量比是去时间均值后的预测场能量除以同段真实场能量。`dynamic_amplitude` 是时间 Fourier 系数模长差的均方误差，`dynamic_phase` 是动态 MSE 中扣除该幅值项后的相位贡献。表中按物理轨迹先合并多个起点和训练种子，再计算配对统计。

Gram 监督对齐潜空间和剩余残差 `Y−SimpleRes` 的帧间余弦相似度。条件对比使用历史和冻结预测编码来对齐真实剩余残差编码。跨窗对比可分别对齐窗内相似度及相邻窗口相似度，并由同一 Corrector 传递隐状态。跨工况对比使用速度、涡量及频谱描述残差，工况分量与共享分量分别建模。扩散特征对比在冻结 DiPred 的四个去噪阶段提取输入，入选配置取 F33，单独与同输入 No-CL 比较。

校准、翼型历史测试、圆柱历史迁移和新设 Corrector 留出 Re 分别标识。Task A 与长时域测试共享起点，旧 Gram 复现另外标记 `registered-short` 官方短窗样本。B 自主回填预测，C 先计分再揭示本窗真值。Oracle 使用独立的 `diagnostic` 标记。CSV 记录逐窗与逐帧误差、线性探针、Gram 矩阵、梯度和固定代表场。`parameter_count` 记录可部署的新预测头，训练用编码器计在 `training_parameter_count`，共有冻结主干单独核验调用次数。

[逻辑长表的 CSV 分片索引](results/contrastive-study-index.json) · [源校准锁、组合回执、核验与权重哈希](results/contrastive-study-protocol.json)

仓库保存闭环对照、Gram 复现和入选筛选配置的必要权重。其余筛选记录可用下方命令重训。早期归档的原始数值、检查点标识和 SHA-256 一并记录，包含这些本地记录的完整导出可复用原运行缓存。

索引的 `contains` 记录每片覆盖的实验 ID、数据划分、任务和预测长度。以下示例从分片读取 B 的逐提前量误差。

```python
import json
from urllib.request import urlopen

import pandas as pd

base = ('https://raw.githubusercontent.com/Signalist/DiPred/CL/'
        'research/residual_memory_closure/results/')
with urlopen(base + 'contrastive-study-index.json') as response:
    index = json.load(response)
for part in index['parts']:
    if 'B' not in part['contains'].get('task', []):
        continue
    for batch in pd.read_csv(base + part['file'], compression='xz', chunksize=250_000, low_memory=False):
        rows = batch[(batch['task'] == 'B') & (batch['split'] == 'historical_test')
                     & (batch['metric'] == 'physical_mse') & batch['lead'].notna()]
        # Append or aggregate rows here.
```

```bash
source research/temporal_residual/env.sh
p=research.residual_memory_closure
python -m "$p.cl_source"
python -m "$p.cl_reproduce"
python -m "$p.cl_train" --stage shared-screen --steps 100
for phase in evaluate regime regime-selected diffusion-control reproduce short-reproduction; do
  python -m "$p.cl_campaign" --phase "$phase"
done
index=research/residual_memory_closure/results/contrastive-study-index.json
python -m "$p.cl_results" --index "$index"
python -m "$p.cl_verify" "$index"
```
