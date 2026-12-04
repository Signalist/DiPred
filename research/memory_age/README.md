# 20→200 跨窗残差的有效时长

[中文研究报告](REPORT.md) · [预登记](protocol.json) · [来源文件名单](results/registration.json) · [冻结权重与阈值](results/freeze.json) · [配对比较表](results/analysis/paired.csv.gz)

在 DiPred 根目录运行。依赖与物理数据缓存沿用前两轮，包括训练和验证、历史开发集、外部翼型、各六条圆柱和受控圆柱。新增 24 条从 RealPDEBench 的原始 Arrow 读取。可以用环境变量 `PIV_ARCHIVE` 指向含 `cylinder` 和 `controlled_cylinder` 的根目录。准备缓存的命令见[上一轮复现说明](../window_transfer/README.md)。

```bash
export PYTHONPATH="$PWD/../Forecast/Runtime/.deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python -m research.horizon_scale.package restore
python -m research.window_transfer.package restore
python -m research.memory_age.package restore
python -m research.memory_age.panels
python -m research.memory_age.score assessment external long expanded
python -m research.memory_age.verify assessment external long expanded
python -m research.memory_age.analyze
python -m research.memory_age.figures
python -m research.memory_age.spatial
python -m research.memory_age.example
```

原样获取发布件后，运行 `python -m research.memory_age.package check` 校验发布文件，`python -m research.memory_age.package weights` 校验压缩包内权重。重新评分会更新含现场耗时的回执。若需要从头训练，请在单独的 checkout 准备上游权重与缓存，使用一个空的 `research/memory_age/results` 目录，然后依次运行下列命令，再执行上面的 panels、score 和分析命令。每次从零训练的验证选点和权重哈希由新回执记录。

```bash
mkdir -p research/memory_age/results
python -m research.memory_age.train register
python -m research.memory_age.train fit
python -m research.memory_age.lock
```

**数据格式。** 每一对 `results/scores/<role>/<seed>/<file>.{csv.gz,npz}` 对应一条完整轨迹。CSV 一行对应一个已发出的预测，`start` 是起报窗口相对首个 H 的起点，`lag` 记录实际读取的来源窗口。共享参照行的 lag=0，无记忆 always 的时钟按原实现使用最近一次起报时间。NPZ 的 `values[row,channel,lead,metric]` 与 CSV 同序，`shared[start//200,channel,lead,metric]` 是同一窗口所有输出共享的参照。最后一轴名称随文件保存。两通道为 u、v，lead 索引 0–199 对应提前量 1–200。

各行的 `offset` 指向本地 `.cache/memory-age/issued/<role>/<seed>/<file>.f32` 的 float32 场，形状为 [10,2,20,32,64]，以整场为计数单位。同一目标上逐位相同的发出场共享 offset。回执记录每个场和输入的 SHA-256；全部场须使用相同的 PyTorch/CUDA 环境及原始数据重建。仓库另附新增圆柱的一组完整实发场、原始预测和真值。[可下载示例](results/example)

**统计表。** `fourth` 对应三个来源年龄在同一第四窗上的主比较。`post` 纳入该年龄所有可用的起报。`full_latest` 从冷启动开始，每次使用最近一次合法揭示。`fourth_cross_age` 对同一第四窗直接比较来源年龄。`stratum=all` 包含所有预登记文件，高低组采用仅在训练集计算的阈值。逐文件、种子、分段的八项指标及每组样本数随附。[分段与逐种子](results/analysis/trajectory-seed.csv.gz) · [分层覆盖](results/analysis/coverage.csv) · [全提前量曲线](results/figures)

发布复核还可执行 `python -m research.memory_age.release`。它核查新增文件历史场与历史各角色的交集、示例预测、主比较样本数，并在已发出的真实样本上对选中与未选中的旧窗口分别做有限扰动。
