# 每 20 帧揭示真值的残差预测

本研究实现**具有窗口级延迟标签的监督式在线适应**。一轮只发出一个完整 20 帧物理速度预测。外部评分器先存档并评分，再将真值交还给 corrector。下一轮以这 20 帧真值重新起报。[实验报告](REPORT.md) · [协议](protocol.json) · [状态机](stream.py)

## 从发布权重预测

命令从仓库根目录执行。使用项目的 PyTorch、CUDA、h5py、pandas、NumPy、Matplotlib 与 Pillow。本次运行用 A100。先恢复权重。

```bash
export PYTHONPATH="$PWD/../Forecast/Runtime/.deps:$PYTHONPATH"
tar -xzf research/revealed_residual/results/models.tar.gz -C research/revealed_residual/results
```

```python
from research.revealed_residual.predict import OnlinePredictor

predictor = OnlinePredictor(arm="DY-M1", seed=42, adapt=True)
predictor.reset(observed_history)  # [1, 2, 20, 32, 64], physical u/v
base, correction, issued = predictor.predict()
# Save and score this exact forecast before providing its delayed observation.
predictor.reveal(observed_next_block)
next_base, next_correction, next_issued = predictor.predict()
```

在下一条物理轨迹上重新调用 reset。Simple-M1、DY-M1、IF-single-M1 均可选择。adapt=False 固定离线参数。底层评估器读所有臂共享的冻结缓存 B，公共推理入口从 H 重新调用原生 backbone。GPU 批量可能改变浮点末位，缓存回放核验使用与建缓存相同的批量形状。

## 复现顺序

建议在独立的干净检出中运行。实测源数据路径可通过 DIPRED_DATA_ROOT 指定。数据按原 DY 文件名单从 HDF5 读取，不依赖上轮离散起点拼接。以下模块将新结果写入本研究的 results，固定块与已发出的完整浮点数组存入仓库根目录下的 .cache/revealed-residual。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python -um research.revealed_residual.data fit selection
python -um research.revealed_residual.train 42 Simple-M0 Simple-M1 DY-M0 DY-M1
python -um research.revealed_residual.study pilot
python -um research.revealed_residual.train 42 IF-single-M1 Simple-last Simple-raw SimpleWide-M1
for seed in 7 109; do python -um research.revealed_residual.train "$seed"; done
python -um research.revealed_residual.study tune
python -um research.revealed_residual.check_stream
python -um research.revealed_residual.check_if
python -um research.revealed_residual.study freeze
python -um research.revealed_residual.data assessment
for role in assessment selection; do
  python -um research.revealed_residual.study "$role"
  python -um research.revealed_residual.analyze "$role"
  python -um research.revealed_residual.audit "$role"
done
python -um research.revealed_residual.cost
python -um research.revealed_residual.package
python -um research.revealed_residual.transfer
python -um research.revealed_residual.ledger
```

## 数据与核验

- 每个角色的 cache.json 保存文件内容指纹、每轮真实时间、H、B、Y 哈希、采样和 backbone 的权重校验值。每个实际 B 只生成一次并注册。
- 每个 **角色/方法/种子.npz** 按文件名索引，数组轴为 **轮、通道、提前量、指标**。最后一轴依次为 Native 物理 MSE、实际发出场的物理 MSE、两倍内积与修正能量。每个方法目录的 events.csv.gz 有全部预测和更新记录，k 从 0 开始，时序图的 round 从 1 开始。
- 每个本地 issued 二进制文件以 float32 顺序存储 **轮、字段、通道、提前量、高、宽**。两个字段依次为 C 和 B+C。B 保存在共享缓存。发布包提供所有字段的 SHA-256、逐帧指标，以及一个可直接读取的真实完整轮示例。检查时从完整数组重新计算全部 MSE。
- 发布的 paired.csv.gz 对全程、首轮、首轮后、前十轮、末十轮分别给出双向配对比较。by-Re、channel、lead、by-seed、trajectory 和 window 文件给出细分结果。incremental.csv.gz 的方向、能量来自两种方法**实际发出场之差**和参考方法的剩余误差。
- 离线选点及训练成本保存在各种子目录的 JSON，在线每轮耗时在事件表，另有按相同批量单独测量的共同主干、corrector 前向、揭示更新及整周期成本。[验证调参记录](results/tuning.csv) · [未来标签扰动与重置测试](results/causality.json)
