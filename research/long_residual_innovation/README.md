# 从 20 帧观测自主预测 200 帧

输入是一段连续的物理速度场 `[batch, 2, 20, 32, 64]`，通道顺序为 u、v。每次采样 20 帧、发布 20 帧，下一次冻结主干读取上一块实际发布的全部预测。默认输出 `[batch, 2, 200, 32, 64]`。同一个入口也能生成 20、100、400 或 600 帧。末两种是固定 200 帧权重的外推。[实验结果与局限](REPORT.md) · [当前推荐权重](results/recommendation.json)

```python
from research.long_residual_innovation.predict import Forecast

model = Forecast(seed=42)
pred200 = model(history)
pred600 = model(history, horizon=600)
```

也可以从仓库根目录运行命令。输入、输出文件均为单个 PyTorch 张量。

```bash
python -m research.long_residual_innovation.predict observed.pt forecast.pt --horizon 200
```

## 重放与重训

参考设备为单张 A100-SXM4-80GB，环境为 Python 3.8、PyTorch 1.14.0a0+44dac51、CUDA 12.0、NumPy、pandas、h5py、Matplotlib。使用 TS 检出的原始主干、恢复的 SimpleRes、历史权重及 `train_real` 中的原始 HDF5；可用 `DIPRED_DATA_ROOT` 指定该目录。代码逐帧校验物理时间间隔为 0.02，速度在空间取原项目的 32×64 网格。来源核查需要含所列历史提交的 TS 仓库和旁边的 DiPred-DY 检出，后者可用 `DIPRED_DY_ROOT` 指定。新训练使用 41 个文件的全部八个登记起点；分布诊断只在其中每文件两个固定起点计算。[权重和数据清单](results/sources.json) · [原始缓存及权重说明](../residual_mechanism/README.md)

从仓库根目录运行以下命令。原始数据可访问时，上游模块能生成缺少的训练缓存。默认读取已经发布的实验结果。为独立重训，可先把 `DIPRED_INNOVATION_RESULTS` 设为一个新的空目录，各次运行都使用该目录。若直接复核发布结果，保留默认路径，运行最后的审计即可。

```bash
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
pkg=research.long_residual_innovation
python -m "$pkg.sources"
python -m "$pkg.replay"
python -m "$pkg.train"
python -m "$pkg.controls"
python -m "$pkg.strong"
python -m "$pkg.decision"
python -m "$pkg.score"
for arm in mean318 archived_direct corr; do python -m "$pkg.probe" "$arm"; done
python -m "$pkg.evidence"
python -m "$pkg.pulse"
python -m "$pkg.gap"
python -m "$pkg.direction"
python -m "$pkg.summarize"
python -m "$pkg.summarize" fork
python -m "$pkg.gap" summarize
python -m "$pkg.cost"
python -m "$pkg.cost" --repeat-timing
python -m "$pkg.audit"
python -m "$pkg.direction" verify
```

## 文件与指标

- [研究协议](protocol.json)、[追加的匹配训练](control-protocol.json)、[历史强直接模型起点与部署选择规则](strong-protocol.json) 记录了训练和选模条件。每组只用 5 个文件选检查点。24 次训练的逐步验证 CSV、时间、选中权重和哈希位于 [results](results)；原始验证损失保留物理单位。[选模清单](results/selected-checkpoints.csv) · [训练成本](results/training-cost.csv) · [独立入口测速](results/inference-cost.csv)
- [frames](results/frames) 中每个压缩 CSV 对应一个队列、模型、种子。主键为 file、start、channel、lead。lead 从 1 数起，MSE、去块均值误差、相邻增量误差、预测与真值波动功率均在空间取平均。第一帧的增量以最后一帧观测为起点。peak 保留绝对峰值，failure 在非有限或峰值超过该起点 H0 最大绝对值的 100 倍时置位。
- [blocks](results/blocks) 保留每块、起点、文件、通道的带符号内积 A、能量 Q、参照误差及均值和动态分量。simple、prior、direct、archived、corr 分别使用独立滚动的 SimpleRes、318、验证选定全场直接头、历史长期直接头和种子 42 的 CORR。local 单独使用被测模型在其自身当前历史上的 F。四个等面积区域按行半区、列半区编号。[按提前量、区域和通道的方向分解](results/direction-by-lead-region.csv.gz)
- [forks](results/forks) 是实际干预。root 为干预块 1 至 10，offset 为从干预起的块偏移。每块均记录四种干预的分通道 MSE、均值、动态误差、峰值和失败。分叉在末端可达物理第 300 帧，使第十次干预后也有完整 100 帧可评分。所有尾部都只用冻结的自主 SimpleRes。[分叉区间](results/switch-intervals.csv) · [每个文件的路径分解](results/fork-by-file.csv.gz)
- [file-seed-channel](results/file-seed-channel.csv.gz) 保留文件、名义 Re 组、原始 Re、攻角和种子；[paired](results/paired.csv) 按完整文件配对抽样，CORR 的比较限制在共同种子 42。Re 组逐一删除的范围与单文件占绝对变化的最大份额同时给出。短文件单列。不同提前量的可用性按实际 HDF5 长度登记。[队列和时域覆盖](results/horizon-eligibility.csv)
- [全部逐帧曲线](results/lead-curves.csv.gz)、[全部逐块分解](results/block-curves.csv)、[离线 CORR 替换实验](results/historical-factorial.csv)、[未筛除的失败记录](results/failures.csv)、[分叉失败记录](results/fork-failures.csv)、[数值复核](results/audit.json)。

发布版本可在本研究目录执行 `sha256sum -c SHA256SUMS`，逐一校验报告、代码、权重和原始结果。独立重训的运行耗时和压缩文件字节可随环境改变，物理数值和反馈关系由审计命令分别检查。
