# 复现

从仓库根运行。依赖与上一轮相同。实测数据仍从原 RealPDEBench 比赛 HDF5 目录读取。A100 计算使用确定性 cuBLAS 设置。PyTorch 1.14 开发版的训练和缓存参与本次评分。小型 checkpoint、训练轨迹、拟合探针、单案例场和协议归档随仓库发布。原始实测文件与 3.1 GB 历史 Backbone 缓存沿用已有位置。

## 用已发布权重重放

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
report=reports/predictable_residual
previous=.cache/residual-research
replay=.cache/predictable-residual-replay
raw=/path/to/realpdebench-competition/data/train_real

mkdir -p "$replay/statistics" "$replay/figures"
tar -xf "$report/statistics/study_artifacts.tar.gz" -C "$replay"
python -m research.predictable_residual.verify "$report"
python -m pytest -q research/residual_research/test_diagnostics.py \
  research/residual_20to20/test_protocol.py research/structured_residual/test_protocol.py \
  research/predictable_residual/test_oracles.py
python -m research.predictable_residual.evaluate "$raw" "$previous" "$replay" "$replay/statistics"
cp "$replay/phase_case.npz" "$replay/statistics/"
python -m research.predictable_residual.summarize "$replay/statistics"
python -m research.predictable_residual.rollout "$raw" "$previous" "$replay" "$replay/statistics"
python -m research.predictable_residual.figures "$replay/statistics" "$replay/figures"
```

`previous` 由[上一轮复现命令](../residual_research/reproduce.md)生成或从原评估缓存复用。重放时检查冻结模型及 HDF5 签名、历史预测缓存 SHA-256 和每个滑窗的起点。异硬件重放如产生不同的预测缓存字节，需要把它作为数值复现实验重新确认与发布队列的一致性。正式归档绑定同一份原预测。Excel/CSV 中的低频、中频和高频均按全网格归一化，可相加得到全场物理误差。两张大表随发布按轨迹无损分卷，重放可用 records 模块重新分卷。推理计时由 CUDA 同步后测定单窗 35 次循环平均。卷积 MACs 不包括差分、门乘、激活和加法。

只向部署入口提供 `torch.Tensor[batch,2,20,32,64]`，物理单位 u/v。冻结主干可验证权重签名，应用选择时锁定的头。

```bash
python -m research.predictable_residual.predict observed.pt "$previous" "$replay" forecast.pt \
  --arm M5 --seed 42
```

## 从同一物理轨迹重训

```bash
run=.cache/predictable-residual-retrain
mkdir -p "$run"
python -m research.predictable_residual.corpus "$raw" "$run/corpus"
python -m research.predictable_residual.probes "$previous" "$run"
python -m research.predictable_residual.phase "$previous" "$run"
python -m research.predictable_residual.pod "$previous" "$run/pod_selection.csv"
python -m research.predictable_residual.train "$run/corpus" "$run/models"
python -m research.predictable_residual.protocol "$previous" "$run"
```

冻结记录保存全部 33 个 checkpoint 及训练收据的哈希。正式历史重放使用归档中的选择记录。评分重启前修复了两个输出错误。案例归档的元数据键与 NumPy 参数重名，标量 Oracle 误将约束解和无约束解合并。两次修订保留冻结的权重、校准值、选择标准与部署评分。 [修订记录](statistics/freeze_erratum.json)
