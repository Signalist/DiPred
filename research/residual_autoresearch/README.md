# 冻结 DiPred 的残差传播、闭环训练与实测更新

[中文研究报告](REPORT.md) · [预登记与晋级规则](program.md) · [部署候选](results/deployment.csv) · [机制证据](results/mechanisms.csv) · [实验逐项记录](results/experiments.csv) · [确认前冻结清单](results/lock.json)

## 从现成权重复核

仓库根目录加载原 CL 环境。数据依赖为翼型速度 HDF5 和受控圆柱速度 Arrow 文件。用 `DIPRED_DATA_ROOT` 指定翼型目录，用 `PIV_ARCHIVE` 指定含 `controlled_cylinder/hf_dataset/numerical` 的归档根目录。研究目录仅发布小型来源清单、逐帧指标与研究头权重。完整的原始 DiPred、SimpleRes 和 CL 基础头沿用仓库中已固定的文件。运行环境及外部项目许可证见执行记录。[执行记录](execution.md) · [数据依赖与来源哈希](results/sources.json) · [全部长窗的物理输入哈希](results/long-input-hashes.csv) · [原数据准备方式](../temporal_residual/README.md)

```bash
source research/temporal_residual/env.sh
ar=research/residual_autoresearch
bash "$ar/reproduce.sh" verify
python -m research.residual_autoresearch.analysis
python -m research.residual_autoresearch.mechanisms
python -m research.residual_autoresearch.figures
```

以上汇总和作图使用已归档的小型数组，不访问原始速度场。冻结校验逐文件检查 SHA-256。针对现成权重重跑物理评分时，在独立检出中先将发布的 `results/ledger.jsonl` 移到工作树外备份，让此次复算按独立预算记账；再把想复核的 **确认集** `results/legal/*.npz` 移到工作树外备份，运行 `bash "$ar/reproduce.sh" confirm`。有权重而没有物理数据时，仍可验证冻结清单、重新统计和作图。

## 从头训练与冻结

另建 worktree，保留仓库中其他研究的已发布权重、各数据清单和参考指标。原数据准备命令如下。已有符合 SHA 的缓存可直接复用。原始数据和 CUDA 均需本地可访问。

```bash
source research/temporal_residual/env.sh
python -m research.temporal_residual.data fit validation calibration test
python -c 'from research.temporal_residual.external import prepare; prepare()'
```

在这个**独立检出**中将本研究的 `results` 改名备份，保留同级源码、原研究目录和数据缓存，然后执行四个阶段。第一阶段含源数据重放、独立拟合、物理审计及冻结，后续阶段只按冻结清单运行。每轮计算使用一张 GPU。给定相同物理输入与版本，发布回执可按字节核对。重新拟合时由新检出生成自己的权重文件和锁。运行中断后可按台账中的规范命令续跑。校准和确认标签的访问顺序在完整脚本中可查。[完整命令](reproduce.sh) · [实验命令与种子](results/experiments.csv)

```bash
ar=research/residual_autoresearch
bash "$ar/reproduce.sh" source
bash "$ar/reproduce.sh" verify
bash "$ar/reproduce.sh" confirm
bash "$ar/reproduce.sh" tables
```

## 推理

下例回放源校准为指定任务选中的研究头。实际达到部署标准的协议见部署表中的 `KEEP_DEPLOY`。批数据轴为 `[N, 2, 20, 32, 64]`，通道顺序为物理速度 u、v。对于 C，调用方发出当前结果后取得实测帧，内部保存的发布副本用于计分。

```python
from research.residual_autoresearch.deploy import Predictor
from research.residual_autoresearch.lock import verify

def selected(task, head_seed=271):
    kind, updates = verify()["selected"][task].split(":")
    return Predictor(kind, head_seed, int(updates), task)

prediction20 = selected("short").predict(history)
prediction180 = selected("unobserved").predict(history)
stream = selected("lttta")
stream.reset(history)
for measured_source in measurement_callbacks:
    publish(stream.issue())
    scores_by_frame, scores_by_window = stream.score_and_reveal(measured_source())
```

## 研究索引

| 证据 | 文件 |
|---|---|
| 源校准、翼型历史面板和跨几何结果 | [锁定主比较与通道功率](results/primary.csv) · [各协议完整物理指标](results/aggregate.csv) · [轨迹配对区间](results/paired.csv) · [种子](results/seeds.csv) · [工况](results/regimes.csv) |
| 各窗口、通道、频谱、相位与功率 | [窗口及通道](results/blocks.csv) · [每文件每窗口](results/file-window.csv.gz) · [每次发布的逐帧数组与哈希](results/legal/) |
| 真实状态注入、每帧微扰及双帧挑战 | [独立 Oracle 入口](oracle.py) · [逐提前量曲线](results/oracle/state-leads.csv) · [双状态与初始化](results/oracle/anchor-inertia-effects.csv) · [轨迹交叉拟合](results/oracle/innovation-effects.csv) |
| 样本来源、主干梯度和审计 | [物理计分规范](evaluation.json) · [梯度核验](results/gradient-check.json) · [源审计](results/audit-source.json) · [最终审计](results/audit-final.json) · [独立重训](results/refit.json) |
| 请求成本与模型容量 | [新增及总参数](results/capacity.csv) · [单轨迹端到端延时](results/timing.csv) · [全部评估计时](results/inference.csv) · [实际资源](results/resources.json) |
| 溯源、负结论、恢复 | [追加式台账](results/ledger.jsonl) · [模型](results/models/) · [原始文件校验和](results/artifact-hashes.csv) · [负结果实现](patches/state-teacher-and-rollout.patch) · [严格重训差异](patches/refit-tolerance.txt) |

每个部署数组含 `frame[起点, 窗口, 通道, 提前量, 指标]` 和 `window[起点, 窗口, 通道, 指标]`。指标名称按数组中的 `frame_keys`、`window_keys` 解码。每条长轨迹的批次号、窗号、实际输入和已发输出的 SHA-256 存于 `receipts`。基础参考来自旧 CL 的同名归档，缺少的源参考已另行计算。[固定物理计分](../observable_dynamics/score.py) · [补齐的源校准数据](results/reference/)

结构公式、原研究事实的适用范围、对照条件和统计口径见[方法与识别条件](METHOD.md)。最初的部分运行记录将 Python 模块写为短名；可执行的完整模块路径保存在 experiments.csv，原始台账原样保留。
