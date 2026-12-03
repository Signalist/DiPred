# DiPred 固定主干的 I/F 残差修正

在 RealPDEBench 的实际 DiPred 预测上训练并比较五种修正器。联合全轨迹监督相对继续训练终点目标降低了评估集平均 MSE。相对 SimpleRes 的改善较小，配对区间跨零。往返相对按相同目标训练的单次 F 收益接近零。 [实验结论](REPORT.md)

## 数据与复现

`DY` 以 `pdf` 的 `05b324e` 为基线。沿用真实数据切片、四次零初始噪声的冻结 DiPred、训练统计量及已发布的 C0。所有本轮方法共享真实的物理预测缓存。训练、验证、评估按物理轨迹和 Re 档互斥。缓存回执逐切片核对原发布的 SHA-256。 [20→20 原协议](../residual_20to20/README.md) · [冻结主干](../structured_residual/core.py) · [实验配置](protocol.json)

| 角色 | 轨迹数 | 每条轨迹起点 | 窗口数 |
|---|---:|---|---:|
| 正式拟合 | 41 | 40、200、400 | 123 |
| 正式验证，Re 16500 | 5 | 40、220 | 10 |
| 历史开发集评估，Re 6300、7575、26700 | 12 | 40、220 | 24 |
| 单种子初筛 | 拟合 18、验证 5 | 均为 40 | 18 + 5 |

每个起点截取连续 40 帧，沿用空间切片 `[..., ::2, ::2]`。张量布局为 `[B, 2, 20, 32, 64]`，两通道是物理速度 `u`、`v`。前三个角色沿用 `pdf`。初筛只进一步减少拟合和验证窗口，正式运行使用完整角色。

在仓库根目录运行。依赖 Python、PyTorch、NumPy、h5py、Matplotlib 和 pytest。实测使用 Python 3.8、PyTorch `1.14.0a0+44dac51`、CUDA 12.0、A100 80 GB、NumPy 1.22.2、h5py 3.11.0 和 Matplotlib 3.6.2。在这台集群上可将 `../Forecast/Runtime/.deps` 加入 `PYTHONPATH` 以加载 h5py。

```bash
set -o pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export DIPRED_DATA_ROOT=/path/to/realpdebench-competition/data/train_real
run=.cache/dy-residual-replay
mkdir -p "$run"

python -m pytest -q research/dy_residual/test_mechanism.py | tee "$run/mechanism-synthetic.log"
python -um research.dy_residual.train prepare "$run" | tee "$run/prepare.log"
python -um research.dy_residual.train pilot "$run" | tee "$run/pilot.log"
python -um research.dy_residual.train fit "$run" | tee "$run/fit.log"
python -um research.dy_residual.evaluate validate "$run" | tee "$run/validate.log"
python -um research.dy_residual.evaluate freeze "$run" | tee "$run/freeze.log"
python -um research.dy_residual.evaluate assess "$run" | tee "$run/assess.log"
python -m research.dy_residual.summarize "$run" "$run/figures"
```

`freeze` 将拟合回执、验证分数、诊断、采样时刻、源码及检查点校验值写入冻结清单。评估入口先重验这份清单，再读取评估轨迹，生成同一份 B 缓存。训练时将真实未来用于 A 的插值标签、B 的终点标签及明确指定的真实终点输入，以及 C 的 20 帧标签。C 的预测函数只接收归一化的 `(H, B)` 和固定调用时刻。

## 成果与已发布检查点

[全 20 帧逐帧 CSV](results/per_frame.csv) · [MSE 图](results/lead_mse.png) · [相对 backbone 修正率图](results/lead_correction_rate.png) · [主结果及采样消融](results/scores.csv) · [逐轨迹配对区间](results/paired.csv) · [训练成本](results/training_cost.csv) · [推理成本](results/inference_cost.csv)

[训练日志](results/fit.log) · [种子 42 独立复跑](results/reproduce-seed42.log) · [真实数据初筛](results/pilot.log) · [合成梯度单测](results/mechanism-synthetic.log) · [评估日志](results/assess.log) · [原始物理误差数组](results/assessment-scores.npz) · [验证诊断](results/validation-diagnostics.json) · [文件校验](results/SHA256SUMS)

重画已发布结果时可直接读取发布的分数和回执。归档的原始误差以 `[窗口, 预测步, 通道]` 保存，窗口顺序见相应 `cache-*.json`。

```bash
release=research/dy_residual/results
(cd "$release" && sha256sum -c SHA256SUMS)
python -m research.dy_residual.summarize "$release" .cache/dy-residual-plots
```

独立预测入口接收一个已保存的物理历史张量。下例从归档恢复全部正式检查点后，选用种子 42 的联合模型。入口校验选中权重，从历史生成冻结主干的 20 帧预测，并输出同形状物理张量。 [权重归档](results/models.tar.gz) · [历史输入验证日志](results/predict.log)

```bash
release=research/dy_residual/results
run=.cache/dy-residual-predict
mkdir -p "$run"
tar -xzf "$release/models.tar.gz" -C "$run"
cp "$release/freeze.json" "$run/"
python -m research.dy_residual.predict "$run" DY-path-joint 42 observed.pt forecast.pt
```
