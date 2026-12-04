# 20→200 历史反馈的误差分解与轨迹适应

[中文研究报告](REPORT.md) · [预登记及转向门槛](protocol.json) · [参考文件与物理坐标指纹](results/registry.json) · [固定权重选点](results/A0-freeze.json) · [在线更新率选择](results/freeze.json)

从 DiPred 根目录运行，复用相同的历史训练流、验证流和六个既有评估面板。前两轮说明包含原始数据位置、缓存生成及上游权重的恢复命令。历史 HDF5 目录可通过 `DIPRED_DATA_ROOT` 指定，RealPDEBench 的三个原始 Arrow 域通过 `PIV_ARCHIVE` 指定。需要 PyTorch/CUDA、NumPy、pandas、h5py、PyArrow、Matplotlib 和 Pillow。[上游恢复](../memory_age/README.md) · [历史数据缓存](../horizon_scale/README.md)

```bash
export PYTHONPATH="$PWD/../Forecast/Runtime/.deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python -m research.horizon_scale.package restore
python -m research.window_transfer.package restore
python -m research.memory_age.package restore
python -m research.feedback_components.package restore
python -m research.feedback_components.package check
```

**使用冻结发布权重复算。** 先恢复或重建上一轮的四个角色缓存。如果还要逐位核对历史发出场，按 memory_age 的 README 重建其本地 issued 文件。复算会生成自己的实际耗时、训练和优化器快照、分数与图，发布哈希校验应在重新写出这些文件之前进行。

```bash
python -m research.feedback_components.library acquire
python -m research.feedback_components.decompose
python -m research.feedback_components.score A0
python -m research.feedback_components.score A1
python -m research.feedback_components.verify A0 assessment external long expanded
python -m research.feedback_components.verify A1 assessment external long expanded
python -m research.feedback_components.diagnose
python -m research.feedback_components.causal
python -m research.feedback_components.cost
python -m research.feedback_components.analyze
python -m research.feedback_components.summary
python -m research.feedback_components.package example
```

**从零训练。** 在独立 checkout 使用空的本轮 results 目录，先运行下列命令，再按照上面的顺序采集参考库与评估。两个冻结步骤均只用 fit/selection 作决策。新参考文件在元数据登记、固定权重及在线超参数封存后才读取速度。训练的完整曲线、顺序哈希和最佳 epoch 在 `results/fits/<arm>/<seed>/fit.json`。发布训练日志保留了参考名单尚未生成时的一次冻结失败；随后复用校验过的拟合结果完成封存。

```bash
mkdir -p research/feedback_components/results
python -m research.feedback_components.library register
python -m research.feedback_components.common
python -m research.feedback_components.train
python -m research.feedback_components.online
```

**指标与物理场。** 每个 `results/scores/<A0或A1>/<角色>/<种子>/<文件>.csv.gz` 与同名 NPZ 一一对应。每行是一条已经发出的预测。`parts[row,band,channel,component]` 针对每一段重新取时间平均；`lead[row,channel,lead,metric]` 保留全部 200 帧的物理 MSE、map 参照 MSE 和锚定到 H 末帧的时间增量 MSE；`spectrum[row,channel,bin]` 是误差的时间 DFT 均方能量。轴名和分段名称均在 NPZ 内。Native、C0、两种 map 家族与 GF 均按完全相同的起报复算。`parts` 以选定 map 为 ref；`decomp-*.csv.gz` 专门以 C0 为 ref 分解 map。额外的 `attribution/<role>/<seed>.npz` 以整窗均值为基准逐帧列出方向、能量与交叉项；交叉项在单帧可以非零，整窗平均为零。[原始分数](results/scores) · [逐帧归因](results/attribution)

本地 `.cache/feedback-components/issued` 保存全部 float32 实际预测，单个文件按 CSV 的 offset 定位，单位为形状 [10,2,20,32,64] 的整场。同一目标上完全相同的输出共用 offset。`conditions` 保存每次揭示前的 H、B、旧 B、旧 R、valid 和双时钟；当前 Y 在各方法发出之后单独写入。多图读取按同文件先前的条件与揭示重建。`adaptive` 保存每次发出前的小状态、更新过的 head 和 Adam 状态，CSV 记录快照哈希、更新数与标签数。`reference` 保存预登记参考库的带配对旧预测和空间平均残差。仓库提供一条第四窗的完整可下载示例。[示例及核验哈希](results/example) · [全部发布文件清单](results/artifacts.csv)
