# Diffusion-TS 式历史引导的 DiPred 20→20 实验

历史重构梯度确实改变了未来残差采样。三种子上，正引导略改善同一联合模型的单样本预测，四样本均值的改善区间跨零。两种联合模型在整段和末帧的 MSE 均高于冻结 DiPred 和既有 SimpleRes。 [研究报告](REPORT.md)

[20 帧 MSE 曲线](results/lead_mse.png) · [20 帧相对 backbone 修正率](results/lead_correction_rate.png) · [完整逐帧 CSV](results/lead_mse.csv) · [逐轨迹、起点、帧、通道原始 CSV](results/assessment_windows.csv)

## 数据、代码与版本

以远端 `pdf` 的 `05b324e` 为起点，沿用 [已有 20→20 入口和 C0](../residual_20to20/README.md)。每个窗口读取连续 40 帧并在原网格上取 `[..., ::2, ::2]`，得到 `[B,2,20,32,64]` 输入与同尺寸标签。固定主干四次去噪调用，零初始噪声。修正器的拟合、选择和评估按轨迹及 Re 档互斥。评估轨迹来自历史开发集。

| 角色 | 轨迹 | 起点 | 窗口 |
|---|---:|---|---:|
| 拟合 | 41 | 40、200、400 | 123 |
| 验证，Re 16500 | 5 | 40、220 | 10 |
| 评估，Re 6300、7575、26700 | 12 | 40、220 | 24 |

轨迹、Re、起点、观测与标签切片 SHA-256、缓存 SHA-256、主干及代码校验见 [拟合](results/fit.json)、[验证](results/selection.json)、[评估](results/assessment.json)。同一原始数据根目录为 RealPDEBench 的 `data/train_real`。重建的 157 个物理残差块逐位复现旧缓存。冻结 backbone 和三个 C0 的所有 960 项逐窗口、逐帧、逐通道评估 MSE 也各自逐位复现。C0 为既有 `Corrector('C')`，权重从先前发布的 `models.tar.gz` 读取与验签。

项目溯源中，`corr` 远端 `28a7423` 的流向坐标实验以 `raw + c` 和额外主干特征作为后续修正输入。当地 `pdf` 的 `70c3c01` 研究使用隐空间和闭环反馈。两条线的预测入口与本任务不同，已发布的单窗 `pdf` 结果提供严格匹配的冻结主干、C0 权重、分组配置和原始评分归档。 [corr 流向坐标实现](https://github.com/Signalist/DiPred/blob/28a7423e12a5b507c0d1171dfab95941dcbe2d1d/Corrector-no-gt/error_transfer/single_window_flow_coordinates.py) · [单窗权重和归档清单](../residual_20to20/results/manifest.json)

## 在仓库根目录复现

需要 RealPDEBench HDF5、PyTorch、NumPy、h5py、Matplotlib 和 pytest。参考环境为 Python 3.8、PyTorch `1.14.0a0+44dac51`、CUDA 12.0、A100 80 GB、h5py 3.11.0、NumPy 1.22.2 和 Matplotlib 3.6.2。集群 Python 的 h5py 从实验环境路径加载。其他安装可使用能正常 `import h5py` 的环境。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
data=/path/to/realpdebench-competition/data/train_real
run=.cache/diffusion-ts-replay

python -m pytest -q research/diffusion_ts/test_mechanism.py
python -um research.diffusion_ts.run prepare "$run" --data "$data"
for variant in joint masked_history; do
    for seed in 42 7 109; do
        for mode in fit validate diagnose; do
            python -um research.diffusion_ts.run "$mode" "$run" --variant "$variant" --seed "$seed"
        done
    done
done
python -um research.diffusion_ts.assessment freeze "$run" --variants joint masked_history
python -um research.diffusion_ts.assessment assess "$run" --data "$data"
python -um research.diffusion_ts.summarize "$run" "$run"
```

代码先验证观测和标签的切片校验值，再从观测生成 B。采样噪声、训练种子、优化更新数与参数网格列在 [协议](protocol.json)。`freeze` 校验验证回执并绑定所选权重和实现哈希。评估入口读取冻结回执后才打开评估数据。重作评估可从 `results/` 恢复发布检查点和回执到新运行目录，保留 `freeze.json` 原样。

只重画已发布结果时可省去数据、训练和 GPU。

```bash
python -m research.diffusion_ts.summarize research/diffusion_ts/results .cache/diffusion-ts-plots
(cd research/diffusion_ts/results && sha256sum -c SHA256SUMS)
```

发布的检查点可直接读取原物理量纲的 20 帧观测张量。入口先生成 B，再按相邻 JSON 中验证最优的强度（含 0）发布单样本或四样本均值。以下用种子 109 的联合模型演示其正引导路径。所有输出含完整 20 帧。

```bash
python -m research.diffusion_ts.predict research/diffusion_ts/results/joint-109-lock.json \
    observed.pt forecast.pt --draws 4 --noise-seed 218243
```

源码模块负责 [联合模型与采样](model.py)、[原数据入口](data.py)、[训练及验证](run.py)、[冻结与评分](assessment.py) 和 [结果汇总](summarize.py)。发布目录含六个被选中的权重、18 个训练回执、完整验证网格、验证梯度、冻结清单及分析表。只保存来自数据的评分统计和切片校验，原始 HDF5 仍由 RealPDEBench 提供。
