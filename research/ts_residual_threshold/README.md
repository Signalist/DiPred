# 冻结 TS 残差扩散的历史重建阈值实验

三档阈值在主评估集上都没有降低达标子集的平均未来 MSE。完整结果涵盖每档相同的 13,716 条路径。[实验报告](REPORT.md) · [逐条路径结果](results/sweep-draws.csv.gz)

这项实验检验前 20 帧的残差重建首次达标时，同一次读出的后 20 帧预测是否更准。正式评估前，根据源验证的入点历史 MSE 分布锁定三档物理阈值：2.5×10⁻⁵、5×10⁻⁵、1×10⁻⁴。三档均报告。[阈值登记](thresholds.json)

## 采样和停止

1. 每条轨迹沿用单窗 20→20。历史监督为当前已测的 20 帧物理速度减去上一个窗口当时归档的原生 DiPred 预测。读取时按发布收据核对内容哈希。首窗没有这份历史残差，从达标率分母排除。
2. 使用 `research/revealed_residual_ts/model.py` 的 `selected('ts', seed)` 和原 DDIM 采样器。种子为 42、7、109，每个窗口沿用原四条噪声。固定步对照为原来的两个时刻 1、0.5 的最终干净估计。从同一条路径的 0.5 状态按原 DDIM 转移一次，到锁定的 0.125，再归档未来残差潜变量 `z0`。此时噪声系数约为 0.193864。该点的首次读出是第二个对照。
3. 在固定时刻保持模型、历史观测、历史噪声和当前 DiPred 预测不变。只对未来潜变量求历史重建 MSE 的梯度，每条噪声单独归一化梯度和回溯。仅接受历史 MSE 严格下降的试探。每次网络前向同时返回历史残差重建与未来干净残差。
4. `epsilon` 单位是**原始速度单位的平方**。对 u、v、20 帧及 32×64 个网格点等权取均值。初值或任一次接受的读出满足 MSE ≤ ε 时，立即归档同次读出的未来残差和加回原生 DiPred 后的预测。入点即达标记 0 次更新。梯度为零、回溯用尽、更新预算用尽等有独立状态，保留最后一次接受的预测与轨迹。整批发布完成并校验后，评分才打开当前窗口的未来 20 帧。
5. 单条噪声先与自身两个对照配对。四样本结果平均四份物理残差再加回 DiPred，四条全部达标才计作该窗口、该权重种子达标。达标率包括所有符合历史协议的窗口。未来改善指同样本物理 MSE 严格下降，持平计入达标但没有改善。未达标样本保留未来评分，但不支持对达标效果的判断。

## 源验证与基线

五条源轨迹各取三个事先指定的窗口，每个窗口用三组冻结权重和四条原始噪声，共 180 条路径。源验证仅用历史重建误差选定时刻及步长。诊断的 12 次更新用于比较设置。正式运行查找首次达标点，初始步长 0.25，最多回溯 12 次，最多接受 33 次更新。原单条及四条平均预测在这些窗口与历史归档的逐值最大差均为 0。源验证入点 MSE 中位数为 0.00005699，四分位范围为 0.00002560 至 0.00010686。设定及权重 SHA 见 [settings.json](settings.json)，核对记录见 [original-replay.csv](results/original-replay.csv)。

原三层 Simple Residual 由 `research.residual_mechanism.common.base_model` 加载，评估时冻结。既有协议发布的 B1 基线单独保留；种子 7 的 B1 与原三层模型权重有差异。历史 B1 在 selection、locked12、historical22、short 的未来物理 MSE 分别约为 109.61、157.16、101.60、487.69 × 10⁻⁶。逐列原值见 [published-simple-residual.csv](results/published-simple-residual.csv)。

## 运行和输出

每条轨迹首个可评估窗口已按锁定设置预计算。共归档 480 条路径，其中 locked12 有 144 条。磁盘上保存了低噪声状态、历史条件、首次历史和未来读出以及原固定步读出。重新载入后，480 条路径的历史与未来读出均逐值相同，原固定步四样本预测与历史发布的最大绝对差为 0。清单只记录文件、种子、帧位置、路径数、哈希及对照重放差值。原始张量位于本地归档。见 [首窗归档清单](results/first-window-archive.csv)。

在具有原数据和权重的环境下，`python -m research.ts_residual_threshold.entry` 可重建或校验首窗归档。正式运行自动从已有归档恢复，保留生成初态时实测的采样和首次读出耗时。在固定时刻求梯度或试探更新时若耗尽 GPU 显存，记录 `resource_exhausted` 并归档最后一次接受的读出。

在仓库根目录运行，使用原实验的 HDF5、冻结权重和带哈希收据的原生 DiPred 发布缓存。多档阈值可以共享同一条仅由历史损失决定的更新轨迹。每档在各自首次达标时单独记录时间并发布同次前向的预测。联合运行在同一窗口各档预测和两个对照都归档后读取未来真值。最初以独立进程运行的首批窗口，每个进程在自己这一档的预测和对照归档后读取未来真值。两种运行共享冻结设置。单独传入一个数值也可运行。

```bash
source research/ts_residual_threshold/env.sh
python -m research.ts_residual_threshold.experiment --epsilon 2.5e-5 5e-5 1e-4
for epsilon in 2.5e-5 5e-5 1e-4; do
    python -m research.ts_residual_threshold.summary --epsilon "$epsilon"
done
python -m research.ts_residual_threshold.audit_fields
python -m research.ts_residual_threshold.comparison
python -m research.ts_residual_threshold.figure
```

主评估集为 locked12。selection、historical22、short 各自单列。每个权重种子的有效窗口数依次为 selection 145、locked12 348、historical22 638、short 12。每套权重和初始噪声均保留。完整面板含 13,716 条路径，其中 locked12 占 4,176 条。

- `results/eps-*/{role}-{seed}-draws.csv.gz` 含每条路径的起止历史 MSE、更新及试探数、达标状态、噪声种子、各方法未来 20 帧的物理 MSE 及 u/v 分量。耗时单位为秒，按同一批次中每条路径到首次停止的墙钟时间记录，共享采样与前向的耗时不可跨路径相加。
- 同目录的 `*-ensembles.csv.gz` 记录每窗口四条噪声的达标数、是否全达标及平均预测得分。`attainment.csv` 给出分母、达标数和比例。`paired.csv` 给出达标子集及全体的配对差，先在文件内平均，再给各文件相同权重。`outcomes.csv` 对两个对照分别给出分类，也报告同时优于二者的数量。
- `DIPRED_THRESHOLD_ARCHIVE` 可指定大型逐窗发布数组的本地存储位置。默认在仓库的 `.cache/ts-residual-threshold`。数组保留低噪声初态、三个预测、停止时的历史和未来残差、两个三层基线中的原模型预测及三种四样本预测。每窗收据记录 SHA-256。逐次回溯轨迹汇总为 `trace.csv.gz`。重新运行相同设置会核对已有发布并续跑。
