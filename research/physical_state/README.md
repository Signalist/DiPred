# 物理状态依赖残差演化实验

[研究结论](REPORT.md) · [主实验登记](protocol.json) · [第二轮登记](followup.json) · [全部数据表和权重](results)

## 研究起点与数据

TS 父提交为 `3f72b6de122c9a825e5b0113ddadbd7c97b4ba78`。先前 `others` 的提交为 `333934b60b56f6faf97aedd3bd7d1d0ca79c2583`，本机 `../DiPred-DY` 保留 `origin/others`。对应源目录是 `../Forecast/Runtime/recoverability_20261118`，发布副本在 `../Forecast/Runtime/tmp/recoverability_publish/research/realpde_six_routes_20261117/recoverability_20261118`。两个目录的 benchmark.py 与分支相应文件的 Git blob 都是 `9c63da7a683d67c46f9f0710127aff36a1a4047f`。[others 原研究](https://github.com/Signalist/DiPred/tree/333934b60b56f6faf97aedd3bd7d1d0ca79c2583/research/realpde_six_routes_20261117/recoverability_20261118)

沿用 TS 的整轨迹哈希、物理网格、两个速度分量和冻结原生 DiPred。翼型为 41 个拟合文件、5 个源选择文件、12 个主评估文件和 22 个历史复核文件，各组 Re 组互斥。拟合文件各一个起点，其余翼型各两个。7 条外域数值受控圆柱各一个起点，采用相同的物理时间间隔 0.02。每次预测只给初始 20 帧，再发九块。已有开发记录与主干接触史需保留，特别是历史 22 条含 10 条旧校准和 12 条旧测试。不同模型或分支的旧划分名称可能不同。[轨迹身份](../ordered_feedback/source-lock.json) · [跨几何清单](../ordered_feedback/transfer-lock.json) · [接触史](../ordered_feedback/results/lineage.csv)

## 发布

在 TS 根目录配置相同的历史依赖。输入是 CUDA 或 CPU 的原速度 float32 张量，形状为 `[N,2,20,32,64]`。下例的两种候选用于重演研究。原已确认参照可用 `arm='reference'` 发布。

```python
from research.physical_state.stream import Forecast
from research.physical_state.delay import DelayForecast
from research.physical_state.common_only import SharedForecast

free = Forecast(first_twenty, 'A', arm='physical')
trajectory = [free.issue() for _ in range(9)]

online = Forecast(first_twenty, 'B', arm='physical')
for j in range(9):
    published = online.issue()
    archive(published)
    online.reveal(receive_complete_block(j))

latent = DelayForecast(first_twenty, 'A', kind='physical')
compact = SharedForecast(first_twenty, 'A', arm='shared')
```

`archive` 与 `receive_complete_block` 代表应用端的先发布、后测量接口。A 的真实残差仅作训练标签或离线评分。A 实际读入上一出版场减上一原生预测。B 的冻结在线专家根据自己的已兑现误差继续更新，新头读入已揭示场减上一原生预测。因而 B 新头的当前输出不改变下一原生预测。第一次无历史残差时填零。冻结模型、历史代码对象与可访问数据的准备方法沿用[原 TS 推理环境](../ordered_feedback/README.md)。

## 复现顺序

在原项目可访问 RealPDE HDF5、PIV_ARCHIVE 的环境执行。仓库内已有拟合状态和全量分数，只重放推理可跳过对应 fit。重新拟合会写入本目录的 results，宜使用独立工作树。第一个命令恢复 TS 既有模型依赖。新代码使用项目原有 GPU 环境和 NumPy、pandas、Matplotlib、PyArrow。没有从测试数据估计归一化参数。

```bash
python research/autoresearch_error_context/bootstrap.py
source research/ordered_feedback/env.sh
pkg=research.physical_state
python -m "$pkg.fit"
python -m "$pkg.score" short selection
python -m "$pkg.score" long selection
python -m "$pkg.score" short locked12 historical22 cylinder7
python -m "$pkg.score" long locked12 historical22 cylinder7
python -m "$pkg.diagnostics"
python -m "$pkg.information"
python -m "$pkg.efficiency"
python -m "$pkg.phase"
python -m "$pkg.reset"
python -m "$pkg.parameter_grad"
python -m "$pkg.fork"
python -m "$pkg.probability"
python -m "$pkg.baselines"
python -m "$pkg.issued_fields"
python -m "$pkg.delay" fit
python -m "$pkg.delay_diagnostic"
python -m "$pkg.delay" score selection locked12 historical22 cylinder7
python -m "$pkg.on_policy"
python -m "$pkg.pulse_policy"
python -m "$pkg.common_only"
```

CL 比较使用其独立 Python 进程和冻结提交，在 TS 的每个原始起点重新发布 42、7、109 三组权重。同一组织的 DiPred 仓库中，若本地没有该提交，可先取 CL 分支历史。已有对应 checkout 时直接使用。

```bash
git fetch origin CL
git worktree add --detach .cache/physical-state-cl d121e8fed003eff4642035b2b9f5353d2c5247ca
python -m research.physical_state.cl_reference .cache/physical-state-cl
python -m research.physical_state.summarize
python -m research.physical_state.mechanism_tables
python -m research.physical_state.clock_tables
python -m research.physical_state.mechanism_plot
python -m research.physical_state.tables
```

## 结果文件

| 文件模式 | 含义 |
|---|---|
| `weights-{A,B}.json`、`fit-lock.json` | 物理、残差和乱序局部算子及所有短窗和强参照读出。JSON 为实际可加载权重 |
| `delay-*.pt`、`delay-lock.json` | 八个冻结卷积编码器、解码器和校准系数；fit 表保存全部优化步 |
| `short-*-frames/blocks.csv.gz` | 相同已发布历史上的 20→20 探针。A 的各探针共享旧强模型的历史。frame 是该次起报在原九窗序列中的位置 |
| `long-*`、`delay-*`、`cl-*`、`ts-*`、`base-*` 的帧和窗表 | 独立连续 180 帧。A 用自身实际出版场。B 共用已校验的强参照磁带或在线运行；每个 B 窗输入为上窗实测 |
| `summary.csv`、`contrasts.csv`、`conditions.csv`、`file-scores.csv.gz` | 整轨迹等权汇总、配对自举、按 Re 结果以及每个文件的完整/均值/动态/高频/末 60 帧 MSE |
| `efficiency-*`、`information-*` | 5、15、41 文件训练预算；输入屏蔽采用独立重训，完整矩阵和嵌套文件次序随表归档 |
| `*-states.csv.gz`、`latent-*.npz`、`issued-*.csv.gz` | B、R、C、X、P 的统计量、源 PCA 基、AR 矩阵与数据外预测。states 用原参照路径，issued 用新物理头的真实路径与同一源坐标 |
| `*-complement.csv.gz`、`phase-*.csv.gz` | 导数与投影交叉项，以及使用未来残差的局部幅值、时间相位、空间平移 oracle |
| `*-gradients.csv.gz`、`parameter-grad-*.csv.gz`、`fork-*.csv.gz` | 源验证真未来梯度诊断与各面板已执行的共同根分叉 |
| `prob-*.csv.gz` | 经验四成员逐格点 CRPS、点 MAE、集合极差宽度和范围覆盖。冷启动的四成员重合 |
| `reset-*`、`delay-diagnostic-*` | 同样本数的跨边界与窗内算子对照；冻结时延编码器的输出能量、潜状态有效秩和真实历史 oracle |
| `common-*` | 事后删除所有预训练演化特征并重训；shared 只留四个共有去均场特征，amplitude 只留参照的时间波动 |
| `pulse-*` | A 第五窗单次修正的事后匹配分叉，四个后续窗共用同一强预测器；可用 pulse_policy.PulseForecast 在线发布 |
| `on-policy-*` | 在 A 自身写回路径和旧参照路径上等量重拟合的源验证复查 |
| `score-audit.csv`、`verification.json`、`SHA256SUMS` | 帧—窗一致性、协议边界、数值重放误差和产物校验 |

TS 用冻结权重 42、两步采样和四个成员，噪声按文件、起点、窗口和成员编号固定。B 使用已揭示的上一块，A 中的 TS 是把上一出版场当作历史的闭环适配。概率表还将同一 TS 扰动去中心后移到强参照和新物理头的点中心；A 中这些扰动随各自的回填历史变化。

按文件先平均起点、窗和通道，配对区间对完整文件做 5,000 次重采样。控制头拟合使用同一批状态、相同的格点抽样和确定性正规方程。新实现的连续帧曲线与原始数据表都保留。原始测量及大型主干沿用既有授权来源和检查点。小型新权重均随本目录提交。初次物理探针的选型前权重见提交 0fa28a441。最终 fit-lock 反映移除两个源文件末尾空白行后的哈希，权重哈希保留原值，verify 会重新求解全部主探针系数。

## 追加数值圆柱复核

在历史七条圆柱结果后，按既有元数据排除旧拟合、校准及评估文件，锁定所有符合时距、长度与数据访问条件的剩余文件。全部使用同一起点 19、初始 20 帧和九个未来窗口。可在相同环境运行以下命令。注册仅读取文件标识、形状与时刻；已经存在的登记须逐值相同。评分前剔除与前述面板或其他追加文件重叠的连续 20 帧。原始场不随此次提交分发。

```bash
python -m research.physical_state.reserve_panel
python -m research.physical_state.extra_eval .cache/physical-state-cl
python -m research.physical_state.extra_legacy
python -m research.physical_state.verify
(cd research/physical_state/results && sha256sum -c SHA256SUMS)
```

[追加规则](extra_protocol.json) · [解码速度前的文件与权重清单](extra-panel.json) · [全部追加整轨迹配对结果](results/extra-contrasts.csv) · [各文件条件与成绩](results/extra-files.csv)

extra_eval 生成开封前指定的对比、逐帧与逐窗误差。extra_legacy 补充旧方法及八系数头覆盖。两项评估使用同一组 26 条文件，各自的对比表分别保存。[A 次级对比](results/extra-coverage-A.csv) · [B 次级对比](results/extra-coverage-B.csv)
