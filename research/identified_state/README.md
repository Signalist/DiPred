# 从前窗辨识状态，校准下一窗

[中文研究报告](REPORT.md) · [方法来源](LITERATURE.md) · [预登记](protocol.json) · [验证冻结记录](results/freeze.json) · [独立核验](results/audit.json)

从 DiPred 项目根目录运行。数据和环境沿用 34f457f 的研究树。历史 HDF5 目录通过 `DIPRED_DATA_ROOT`、RealPDEBench Arrow 数据目录通过 `PIV_ARCHIVE` 指定。历史 C0、map、三种子权重和原始流的重建命令见上游说明。本次实测设备为 A100-SXM4-80GB。[历史缓存](../horizon_scale/README.md) · [外部数据及旧发出场](../feedback_components/README.md)

```bash
export PYTHONPATH="$PWD/../Forecast/Runtime/.deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python -m research.horizon_scale.package restore
python -m research.window_transfer.package restore
python -m research.memory_age.package restore
python -m research.feedback_components.package restore
python -m research.identified_state.package check
python -m research.identified_state.package restore
```

**用发布模型重放。** 在得到上游四个角色缓存后，使用发布的登记表和冻结记录运行以下命令。各在线方法每条轨迹独立重置。上游原 `feedback_components` 的 A0/A1 与 `horizon_scale` 的 Open/Closed/frame 已发出场用于核对历史结果。包校验应先于重算，重新运行会改写产物并记录本机耗时。

```bash
mod=research.identified_state
roles="assessment external long expanded confirm"
python -m "$mod.panels" acquire
python -m "$mod.score" donors
python -m "$mod.score" $roles
python -m "$mod.adam" $roles
python -m "$mod.oracle" fit selection $roles
python -m "$mod.checks"
python -m "$mod.cost"
python -m "$mod.analyze"
python -m "$mod.summarize"
python -m "$mod.verify" main $roles
python -m "$mod.verify" extra $roles
python -m "$mod.routes"
python -m "$mod.package" example
python -m "$mod.release" archive
python -m "$mod.release" audit
```

**从头训练。** 在独立工作树中，将本目录发布的 `results` 移至备份目录，再创建空的 `results`。按以下顺序执行后，运行上面的重放流程。训练程序会复用已存在的 fit 回执；空结果目录才会重训。归档可用 `package pack`、`package ledger` 及 `package check` 生成和核验。默认不改变上游权重。

```bash
mod=research.identified_state
python -m "$mod.panels" register
python -m "$mod.fixed"
python -m "$mod.train"
python -m "$mod.freeze"
python -m "$mod.package" pack
```

**输入与状态。** 上一窗完整揭示后才能使用 Y。每条轨迹每个 k 的起报快照保留 H、B、旧 B、旧 R、valid 与时间戳。H 有 20 帧，B、Y 和发出场均为 10 个块，每块 20 帧、2 个物理通道、32×64 空间点。共享模型只读取 H、B、旧场的时间均值、起报时刻、提前量与空间坐标。快照保留原始条件用于复核。每个方法完整写出物理场并 flush 后，才读取本轮标签和更新状态。计算优化基线时按冻结 map 的原发出场与快照重放同一时钟。

**文件索引。**

- `results/scores/<role>/<seed>/<file>.csv.gz` 记录每次发出、状态/预测哈希、读到的标签数、更新前后及回代拟合。对应 NPZ 的 `parts[row,band,channel,component]`、`lead[row,channel,lead,metric]`、`spectrum[row,channel,frequency_band]` 均按原始物理单位。NPZ 内含轴标签。额外的一步/64 步 Adam 同构记录在 `optimization`。每个文件内，同一浮点场可共用 offset。
- `.cache/identified-state/{issued,optimization}/<role>/<seed>/<file>.f32` 是全部实际发出场，可按 float32、形状 `(-1,10,2,20,32,64)` 内存映射并用 CSV 的 offset 寻址。 `conditions/<role>/<file>/<k>.npz` 是发出前快照，`<k>-label.npy` 单存揭示值。`confirm`、`donor`、`donor-states` 是已核验的上游物理输入与供体状态。所有本地大文件均有大小和 SHA-256。Git 包含原始场的完整示例、其余各场哈希、逐提前量成绩、来源和重建程序。[本地物理档案清单](results/cache-index.csv.gz) · [可携样例](results/example)
- `results/analysis/paired.csv.gz` 的正 gain 表示所列 arm 相对 ref 的物理误差下降，absolute 为 reference−method。按完整文件重采样。 `issue-channel-band` 保留单种子每次起报，`trajectory` 先在文件内平均，`support-query` 把每次回代拟合与下次真正发出的成绩对应。 `oracle-summary` 仅用于事后机制诊断。[分析目录](results/analysis) · [适应成本](results/microcost.csv)
- `fits/<arm>-<rank>/<seed>/fit.json` 中有每轮训练损失、验证成绩、样本排列哈希和时间；epoch 0 仅评估初始化。 `models/*.tar.gz` 包含全部 11 个最佳 checkpoint。[权重包](results/models) · [训练曝光与耗时](results/fits.csv) · [每个供体的实际状态](results/donor-values.csv.gz)
- `results/replay-*.csv.gz` 逐场比较与上一版本数值重放的差异，包括旧原场与本次发出场各自的哈希。 `historical-routes*` 来自旧的整块/单帧修正器，对应独立的物理场复核。[历史路由成绩](results/historical-routes-paired.csv) · [发布文件哈希](results/artifacts.csv)
