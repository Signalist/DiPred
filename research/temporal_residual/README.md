# DiPred 时序残差研究

[研究报告](REPORT.md) · [研究记录](RESEARCH_LOG.md) · [预测协议](protocol.json) · [确认前冻结的模型与 SHA-256](results/lock.json)

代码使用 DiPred 的确定性四步主干与已发布的三层 SimpleRes。输入为物理单位的速度张量，形状为 `[N,2,20,32,64]`，通道顺序为 u、v。运行下列命令时，工作目录为 DiPred 仓库根目录。

## 使用冻结模型

```python
from research.temporal_residual.deploy import Predictor

short = Predictor("short", seed=42)(history)              # [N,2,20,32,64]
free = Predictor("unobserved", seed=42)(history)          # [N,2,180,32,64]
stream = Predictor("lttta", seed=42)
stream.reset(history)
for _ in range(9):
    issued = stream.issue()
    publish(issued)                                      # 调用方发布预测
    measured_block = receive_measurements()              # 随后接收这 20 帧测量
    mse_by_channel_and_lead = stream.score_and_reveal(measured_block)
```

流式应用应先发布 `issued`，待测量到达后再调用 `score_and_reveal`。该接口以保存的发布场计分，然后更新下一窗输入。部署默认使用校准集选出的模型。完全无观测接口在内部连续回填九次，调用者只传初始观测。实例还支持 `method="raw"` 和 `method="simple"`。

## 重建实验

本次使用 A100 80 GB、Python 3.8 和仓库的 PyTorch、h5py、pandas、NumPy、Matplotlib 环境。数值圆柱流使用 PyArrow。通过 `DIPRED_DATA_ROOT` 指定翼型原始 HDF5 目录，通过 `PIV_ARCHIVE` 指定包含 `controlled_cylinder/hf_dataset/numerical` 的目录。仓库默认路径与本次共享环境一致。学习所需的文件清单、已拟合权重和参考指标随分支发布。完整复训应在另一个 CL checkout 中将本研究的 `results` 移作备份，建立空的 `research/temporal_residual/results` 后按序运行。已发布结果的物理复核可以跳过全部训练步骤。

```bash
source research/temporal_residual/env.sh
pkg=research.temporal_residual
python -m "$pkg.data" validation fit calibration
python -m "$pkg.diagnose" geometry probe geometry-calibration
python -m "$pkg.screen" 42 7 109
python -m "$pkg.neural" 42 7 109
python -m "$pkg.conditional" 42 7 109
python -m "$pkg.tiles" 42 7 109
python -m "$pkg.controls" 42 7 109
python -m "$pkg.hindcast" 42 7 109
python -m "$pkg.relationships"
python -m "$pkg.episode" 42 7 109
python -m "$pkg.long_controls" 42 7 109
python -m "$pkg.evaluation" short calibration
python -m "$pkg.evaluation" short calibration conv40 envelope orderless tile16_phase tile16_envelope tile16_fixed hind_refit hind_defect hind_overlap hind_both
python -m "$pkg.evaluation" long calibration
python -m "$pkg.evaluation" long calibration conv40 tile16_phase hind_both episode_current episode_anchor episode_prior episode_complete episode_mean
python -m "$pkg.extra_long" calibration
python -m "$pkg.feedback" calibration
python -m "$pkg.precision"
python -m "$pkg.budget"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q research/temporal_residual/test_protocol.py
python -m "$pkg.lock" register
python -m "$pkg.final_score"
python -m "$pkg.feedback" test
python -m "$pkg.summarize" calibration test cylinder
python -m "$pkg.figures" confirmed
python -m "$pkg.audit_release"
```

已发布权重的复核可在独立 checkout 中使用 `python -m "$pkg.lock" verify`，按 `data` 命令重建三个源缓存，再执行 `final_score` 和 `audit_release`。源缓存较大，保存在仓库内的 `.cache/temporal_residual`。原始 HDF5 与 Arrow 分片按只读方式打开。冻结校验绑定本次模型文件、代码及源数据回执的字节哈希。独立重新训练时应生成自己的冻结清单，浮点内核和序列化环境可能影响字节级结果。

## 结果索引

| 文件 | 观测单位与含义 |
|---|---|
| `source-*.json` | 原始轨迹、起点、物理切片和冻结主干摘要 |
| `cosine*.csv.gz`、`eigenspectrum*.csv.gz`、`spatial-spectrum*.csv` | 按文件分出的 20×20 帧对、模态和频谱；未加 calibration 后缀的是源验证五文件 |
| `conditional-probes.csv.gz`、`relationships.csv` | 离线真残差 Oracle、可部署输入探针、逐窗相似性和可恢复误差 |
| `spectral-screen-*.csv`、`neural-*.csv`、`conditional-*.csv`、`controls-*.csv`、`tiles-*.csv`、`hindcast-*.csv` | 完整筛选、负结果、参数匹配、训练时约束和推理干预 |
| `short-*.csv.gz`、`long-*.csv.gz` | 每行是一条轨迹、起点、通道、提前量；给出物理 MSE、窗内动态误差、高频误差和左右半场误差 |
| `receipt-*.csv` | 每批轨迹逐窗的输入和实际发布场 SHA-256 |
| `feedback-*.csv.gz` | 自己回填和沿 SimpleRes 路径发布的对照，逐窗给出误差、场波动和修正能量 |
| `summary-*-contrasts.csv.gz`、`summary-*-groups.csv.gz` | 模型与对照的配对区间、胜出文件数、名义 Re 分层和逐组剔除敏感性 |
| `summary-*-files.csv.gz`、`summary-*-leads.csv.gz` | 每文件或逐提前量的三种子结果，保留种子身份 |
| `models/`、`inference-cost.csv`、`precision.csv`、`release-audit.json` | 权重、推理资源、复数乘法的批形状敏感性和从原始场重新发布的审计 |

报告中的补充源域检查通过 `python -m research.temporal_residual.source_checks` 重建。空间实例和回填功率图通过 `python -m research.temporal_residual.field_figures` 生成。
