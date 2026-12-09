# 冻结主干上的闭环训练与错时查询

结论、误差分解、三个文件的实例和部署决定见 [研究报告](REPORT.md)。[实验账本](results/ledger.csv) 记录神经头逐次训练的文件数、更新、有效目标、主干调用、时间和源验证误差。[全方法面板分数](results/panel-scores.csv) 和 [文件配对区间](results/contrasts.csv) 均覆盖九个完整窗口。

## 使用现有权重重放

在 TS 仓库根目录使用项目原有的 CUDA/PyTorch 环境、私有翼型和受控圆柱数据，以及原模型权重。脚本默认从 `.cache/physical-state-cl` 导入固定提交的 CL。另一处相同检出可以用绝对路径环境变量 `DIPRED_CL_CHECKOUT` 指定。CL 进程独立导入自己的 `research` 包，主干、归一化、随机种子和去噪调度随提交锁定。[输入索引和发布版本](results/source-lock.json)

```bash
bash research/closed_loop_training/run.sh verify
bash research/closed_loop_training/run.sh evaluate
bash research/closed_loop_training/run.sh report
```

如果只想用已发布的误差表复核统计，从仓库根目录运行 `python -m research.closed_loop_training.summarize` 和 `python -m research.closed_loop_training.figures` 即可，只依赖 NumPy、pandas 和 Matplotlib。

完成统计后，可用 `bash research/closed_loop_training/run.sh trace` 独立重放唯一的幅值告警及限增益对照。[逐窗失败增益](results/failure-gains.csv)

只检查一组对照或一个面板时，可以调用对应模块。例如，下面会重放既有 12 条翼型轨迹上 A 的主要两窗对照。

```bash
source research/ordered_feedback/env.sh
python -m research.closed_loop_training.score --shard core --roles locked12
```

重新拟合时可将 `DIPRED_CLOSED_LOOP_OUT` 设为一个新的绝对目录，依次执行 `train`、`verify`、`evaluate`、`report`。私有大缓存位于忽略的 `.cache` 下。在相同 GPU 上，按时限运行的模型仍会随并发负载而改变更新数。发布的权重和逐更新损失支持按已运行的实验复核。分片锁检查将要计分的每个权重的 SHA-256。所有已发布头的校验和见 [权重清单](results/weights.sha256)。旧基线逐帧、逐窗文件取自相同提交树的 [physical_state/results](../physical_state/results)。[冻结规则](protocol.json)

## 流式调用

A 使用 `deploy.Forecast.from_run(initial, name)`，输入为物理速度 `[N,2,20,32,64]` 的 CUDA float32 张量。每次 `issue()` 返回完整 20 帧，九次组成 180 帧。上一发布值和它相对原生的改变量在流内保存。B 的 `stack` 头用同一入口构造，每次 `issue()` 后才能 `reveal(measured)`。八系数参照的 B 补充实验使用 `shared_offset.OffsetForecast(initial, weight)`。[A 与 B 基本接口](deploy.py) · [八系数接口](shared_offset.py)

B 的主要候选在固定 CL 环境导入本目录的 `live_b.BForecast`。传入 CL 的 `Predictor('lttta',7)`、相同的原生主干、物理历史和 `staggered-B.pt['late_only/42']`，然后成对调用 `issue()` 和 `reveal(y)`。半窗查询只需一次额外原生调用。四段版本用 `substeps-B.pt['stop/42']` 和 `arm='stop'`。可执行的构造、时序和扰动验证见 [check_live.py](check_live.py)。

## 输出字段

- `{面板}-{A或B}-{分片}-frames.csv.gz` 和 `*-blocks.csv.gz` 给出每个模型、文件、起点、u/v、物理帧 1–180 和窗 1–9。B 的额外模型前缀是 `staggered-`、`substeps-` 和 `shared-offset-`。列 `mean` 表示窗内时间平均误差的平方，`dynamic` 是去掉该平均值后的 MSE。`phase` 表示去均场的空间傅里叶相位失配项，`increment` 与 `boundary` 分别记录窗内差分和跨发布边界的差分误差。
- `failed` 标记非有限值或峰值超出初始物理场最大幅值 100 倍的通道窗。保留极端有限值及其实际 MSE。不能继续发布的起点保留余下各窗并计无穷损失。`panel-scores.csv` 中 `flagged` 是各文件内起点和种子的失败比例再做文件平均。[完整性检查](results/score-audit.csv)
- `file-seed-scores.csv.gz` 可按训练种子和文件复算结果。`first-degradation.csv.gz` 中 0 表示九窗内未出现相对参照更大的窗 MSE。逐更新记录保存在 `*-loss.csv` 中，对应 JSON 保留三次源验证、执行成本和权重哈希。B 闭式拟合和窗内展开分别由 [半窗锁](results/staggered-lock.json)、[八系数查询锁](results/shared-offset-lock.json) 和 [四段拟合锁](results/substeps-lock.json) 描述。
- [真实历史与回灌历史的误差分解](results/decomposition.csv.gz)、[完整状态扰动](results/pulses.csv.gz)、[相位及未来敏感方向](results/coherent-pulses.csv.gz) 仅使用训练或源验证轨迹。未发布原始速度场。
