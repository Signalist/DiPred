# 20→200 输出校准的归因、估计与跨工况验证

[中文报告](REPORT.md) · [预登记](protocol.json) · [24 条确认轨迹](results/register.json) · [全部冻结选择](results/freeze.json) · [独立核验](results/audit.json) · [文献](LITERATURE.md)

从 DiPred 根目录运行。沿用父提交 2a717a5 的冻结 P20、强 C0、map、COSA-inspired 与 4 维响应。数据、权重恢复及既有物理流缓存的生成命令见父实验。历史 HDF5 的根目录可通过 `DIPRED_DATA_ROOT` 指定，外部 Arrow 通过 `PIV_ARCHIVE` 指定。需要 Python、PyTorch/CUDA、NumPy、pandas、PyArrow、Pillow 和 Matplotlib。[父实验重建说明](../identified_state/README.md)

**发布版部署。** 新估计器只需要父系统交付发出时的原始条件和物理 Fref。每条文件创建一个实例，切换文件调用 reset。给定同一个种子的父预测，16 个共享先验参数可以直接从冻结记录读取，不需要训练或结果缓存。原无门线性部署可直接使用父实现。这里的 transported 用中心化基底实现相同先验，可用于检验数值等价。

```python
from research.output_calibration.calibrator import Calibrator

adapter = Calibrator("prior", seed=42)
issued = adapter.issue(args, Fref)  # args = H, B, old_B, old_R, valid, clock
# Persist issued. When the complete 200-frame observation arrives:
adapter.reveal(Y200)
```

H 的形状为 [1,2,20,32,64]，Fref 和 Y200 为 [1,10,2,20,32,64]；通道是物理 u/v。待揭示的窗不能被下一次 issue 覆盖，部分标签会被拒绝。冷启动输出精确等于 Fref。方法名还可取 mean、gain、separate、transported、recursive。

**重建。** 先核验发布内容。独立复算使用新的工作树与输出目录，以保留原始发出场和时间回执。复用已发布 72 条流的原物理预测和原快照需要完整的父实验缓存。新产物保存在 `.cache/output-calibration` 与本目录的 `results`。完整训练顺序如下，最后的确认获取位于冻结之后。

```bash
export PYTHONPATH="$PWD/../Forecast/Runtime/.deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mod=research.output_calibration
python -m "$mod.release" check
python -m "$mod.data" register
python -m "$mod.base" fit selection
python -m "$mod.design" fit selection expanded confirm assessment external long
python -m "$mod.fit"
python -m "$mod.grouped"
python -m "$mod.probe"
python -m "$mod.data" acquire
python -m "$mod.base" final
python -m "$mod.design" final
roles="fit selection assessment external long expanded confirm final"
python -m "$mod.attribution" $roles
python -m "$mod.score" $roles
python -m "$mod.probe_replay" fit expanded selection confirm
python -m "$mod.basis"
python -m "$mod.analyze"
python -m "$mod.mechanism"
python -m "$mod.transfer"
python -m "$mod.cost"
python -m "$mod.verify" $roles
python -m "$mod.release" probes
python -m "$mod.release" fresh
python -m "$mod.release" example
python -m "$mod.release" archive
python -m "$mod.release" audit
```

**可复核的记录。**

- `scores/<role>/<seed>/<file>.csv.gz` 的每行记录已发出场 SHA-256、源文件类型、offset、条件快照 SHA、起报时钟、已成熟标签数、状态向量与时耗。 `source=new` 到 `.cache/output-calibration/issued/<role>/<seed>/<file>.f32` 寻址；`source=base` 用 [paths](data.py) 解析到原始父归档或本轮 `base`。均可按 float32、形状 [−1,10,2,20,32,64] 读取。同名 NPZ 的 `parts[row,band,channel,metric]` 和 `lead[row,channel,1..200,metric]` 附带指标名。[逐窗成绩](results/scores) · [完整携带样例](results/example)
- 时间戳、H、B、先前 B/R、有效位分别保存在发出前 `conditions/<role>/<file>/<k>.npz`，随后揭示的原始 Y 单独在 `<k>-label.npy`。对于上一轮的 72 条，直接引用未更改的父快照。新训练/验证/确认快照在本轮同名缓存树。本轮局部大文件均有校验索引，父来源另有原始索引。[本轮本地物理档案](results/cache-index.csv.gz) · [父档案](../identified_state/results/cache-index.csv.gz)
- `attribution/*-identity.csv.gz` 保留每个原门控/无门通道的实际状态、有效静态系数、预测增益、反事实与 oracle 时移所需诊断；`*-bands.csv.gz` 覆盖原场及四个反事实，`*-lead.npz` 的轴为 [issue,case,channel,lead]。比例的分母与适用阶段见 [报告](REPORT.md)。[归因汇总](results/analysis/attribution.csv) · [跨窗系数记录](results/analysis/gain-transfers.csv.gz)
- `stats` 保存归一化的 Gram、交叉项与原参照分数。 `prior-<seed>.json` 包含 101 次验证、训练损失、每轮 16 个参数、选点与完整曝光记录。 `held-priors` 单存每种几何独立留出后的 9 次补充拟合。 `probes` 是仅在训练和验证流实发的三种同容量动态探针。[训练曲线](results/analysis/training.png) · [线性空间与 oracle](results/analysis/linear-oracle.csv.gz) · [动态核验](results/probe-audit.json)
- 逐文件、逐种子/通道/窗口/提前量段的物理指标、全部 200 个提前量的图和配对区间都在分析目录。主区间固定三个种子，重采样整份轨迹。 `absolute` 表示 reference−method，正 gain 代表误差降低。[分析目录](results/analysis) · [部署计时](results/cost.csv) · [发布文件哈希](results/artifacts.csv)
