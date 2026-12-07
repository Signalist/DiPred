# 20→180 的残差场与共同后续预测器

从仓库根目录运行。物理速度张量为 float32，形状 `[N,2,20,32,64]`。时间间隔 0.02。每个实例对应一组从相同起点连续运行的轨迹。所有推理权重来自本次锁和 TS 上的历史发布。

```bash
python research/autoresearch_error_context/bootstrap.py
source research/ordered_feedback/env.sh
```

```python
from research.ordered_feedback.deploy import open_stream

a = open_stream(first_twenty, "A", arm="ordered", seed=42)
blind = [a.issue() for _ in range(9)]

b = open_stream(first_twenty, "B", arm="ordered", seed=42)
for k in range(9):
    start, end = b.next_issue_frames
    published = b.issue(first_frame=start)
    archive(published)
    b.reveal(receive_complete_measurement(k), first_frame=start)
```

`archive` 和 `receive_complete_measurement` 表示调用方的归档与测量接口。`origin` 是初始观测的首帧编号，默认 0。`next_issue_frames` 与 `awaiting_reveal_frames` 返回含首尾的帧号，可用 `first_frame` 校验到达顺序。省略 `arm` 加载源验证锁定的部署选择，`reference` 加载相应旧参照。A 每次将实际发布的场送回冻结预测器，保存最初观测、上一输入和出版场及学习状态。B 在下一次调用前要求完整揭示，校验张量形状，内部保存单独的已发布副本。第 k 块发布时，只能读取到第 k−1 块为止的实测。B 部署直接运行在线组合的各个历史预测器，发表后接受相同真实块。Bstatic 是同一揭示协议下去掉老在线组合、以源验证最强静态模型为底的归因实验。

发布场写为 `P_ref + Δθ(H, P_ref, z)`。令 `B = Backbone(H)`，总修正即 `(P_ref − B) + Δθ`。比较时旧参照保留相同权重，只有最后一项计入本轮增量。

## 冻结模型和时间戳

| 名称 | 发布时使用的条件 | 权重来源 |
|---|---|---|
| native / simple | 当前合法历史 H。simple 追加充分训练的 3D 修正 | reliability/checkpoints/current.pt；simpleres_regression 的 extended distributed seed 42 |
| mean318 / archived_direct / free_fresh / split / corr | 初始观测、当前 H、冻结预测、已过块数；CORR 有一个历史发布种子 | residual_mechanism/long200 与 long_residual_innovation/results/study-lock.json；CORR 的神经权重由原加载器验证 |
| 后缀 reset | B 刷新后以当前真实 H 为新起点，时钟从零起报 | 对应的同一历史权重 |
| affine / affine_mask | 当前 H 上的既有端点和可用特征；affine_mask 是上一轮充分重训的屏蔽头 | autoresearch_error_context/candidate_lock.json，按该目录 bootstrap 恢复固定 Git 对象 |
| P0 / P1 / P2 / stack | B 的真实上一窗、之前发行的原始场；P1/P2 可在揭示后在线拟合；stack 根据此前兑现的组合误差选权 | cross_backbone_residual 的空间岭、causal_amplitude 和 realized_gain 的源锁。发布所需历史归一化随本目录归档 |
| ordered / direct / mean / shuffle / raw_pair / mask / phase / spatial | 在上述协议分别选定的参照上学习。初块用缺失标记，A 使用上一出版窗相对其输入的位移。B 在揭示后计算真实误差；所有 B 方法都有相同的当前实际观测 | results/checkpoints。每种输入独立训练，共用初始化种子、更新次数、数据、损失、空间卷积和参数量 |

`raw_pair` 提供当前实测和前次发行的原始有序张量，两者足以逐点还原误差。`mask` 把额外槽位换成已有观测。`mean` 只保留误差的块内时间平均，保持空间栅格。`shuffle` 用随轨迹和块变化的联合置换破坏时间顺序。`phase` 循环改变时间起点，`spatial` 对完整误差做空间循环错位，仅作重训负对照。空间操作保留单帧能量。主方法从所有时间通道学习 3×3 场编码及状态传播。两个模型均有 4,732 个可训练参数。直接头从同一套历史编码平行读出所有滞后，匹配训练信息和参数量。B 各方法的下一块输入都是上一块实测；其实际出版误差由自己的输出产生。

A 前 12 轮从既有参照路径初始化，后两轮在每个候选完整九块的实际闭环上训练。B 的冻结参照可以逐轨迹重用，因为刷新输入相同，其历史专家依赖自身发布和真值；新头在全部 14 轮按自己的真实发行误差推进。每个小批次完整走九窗再更新一次，常规训练截断跨块梯度。源分叉引出的梯度探针另运行，通过冻结主干的可微 sample 和 SimpleRes 反传至当前出版场，另用同损失的截断组配对。[推理与揭示](stream.py) · [匹配头](head.py) · [训练](train.py) · [传播探针](pulse_train.py)

## 重放顺序

在已配置的 DiPred PyTorch/CUDA 环境中运行。原始 HDF5 位于 DIPRED_DATA_ROOT，额外圆柱面板沿用 PIV_ARCHIVE 中登记的 Arrow 分片。使用可写的独立副本重训时，先备份结果目录。训练与评分按完成回执续跑，目录中已有的完整产物不会重复计算。Git 中提供正式模型和原始评分。原始物理轨迹沿用项目的数据访问方式。

```bash
source research/ordered_feedback/env.sh
python -m research.ordered_feedback.register
python -m research.ordered_feedback.external
python -m research.ordered_feedback.baseline selection
python -m research.ordered_feedback.archive selection
python -m research.ordered_feedback.train B 42 7 109
python -m research.ordered_feedback.train A 42 7 109
python -m research.ordered_feedback.train Bstatic 42 7 109
python -m research.ordered_feedback.verify
python -m research.ordered_feedback.fork selection
python -m research.ordered_feedback.pulse_train
python -m research.ordered_feedback.select
python -m research.ordered_feedback.baseline locked12 historical22
python -m research.ordered_feedback.archive locked12 historical22
python -m research.ordered_feedback.confirm locked12 historical22
python -m research.ordered_feedback.fork locked12 historical22
for stage in baseline confirm fork archive; do
    python -m research.ordered_feedback.run_external "$stage"
done
python -m research.ordered_feedback.summarize
python -m research.ordered_feedback.report_tables
python -m research.ordered_feedback.plot
python -m research.ordered_feedback.cost
python -m research.ordered_feedback.verify_transfer
```

圆柱重放入口先加载已锁定的 Arrow 读取器，解决历史 CORR 检出目录中同名 transport 模块的导入冲突。场以各自物理起点连续运行。圆柱数据为五段连续的真实传感记录，接成单一 200 帧物理序列后才调用同一个推理实例；九个预测块之间的状态保持连续。源文件清单记录全轨迹及起点哈希。训练 41 文件各一个源起点；源验证五文件、两组历史评估 12/22 文件各两个起点；外域七文件各一个起点，限 dt 0.02。源与各组以整文件隔离，旧开发使用情况和主干清单另外标注。[来源锁](source-lock.json) · [圆柱登记](transfer-lock.json) · [旧来源和别名核查](../long_residual_innovation/results/sources.json)

每种模型的 frames 文件含两个通道的全部物理提前量，blocks 文件含每窗均值、去均动态、跨块边界增量、逐相邻帧增量、峰值、失稳标记和同输入下 A−Q 分解。结果目录的 file-seed、conditions、seeds、paired、worst-files 可从原始评分重建。按整文件配对重抽 5,000 次，所有种子与起点始终留在各自文件内。源验证锁定主分母；相对任一旧弱模型的差距只作参照。各协议已经包含冻结模型的共用开销。计时是本机单 A100 的实际墙钟，有部分任务重叠；B 的缓存读出开销与在线恢复冻结参照的开销分别记录。[数据、评分单位与分叉](measure.py) · [实验账本](ledger.md)
