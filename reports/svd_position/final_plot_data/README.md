# ABCD 数值数据读取

从仓库根目录运行下列命令。验证和绘图只依赖 Python、NumPy 和 Matplotlib。

```bash
python -m research.svd_position.completion_data verify
python -m research.svd_position.completion_figures --out /tmp/dipred-abcd
```

绘图默认生成 Fig. 1–11 的 PNG 和 PDF。传入 `--figures 1 2 3 4 6 --formal-only` 可选择正式核心图。保存在仓库的 [代表图](../complete_figures/) 包括 typical 案例的 u 分量面板及正式训练、梯度、逐 Lead 和热力图。

```python
from pathlib import Path
from research.svd_position.completion_data import Data

data = Data(Path("reports/svd_position/final_plot_data"))
run = data.manifest["formal_scan"]["A"][2]
observed, case = data.observed("typical")
fields = data.fields("typical", run)
step = next(data.training(run))

# Float32, [u/v, lead 1–20, y, x].
u_lead4 = fields["pred_final"][0, 3]
gt_source = observed["truth_source"]
history_source = observed["history_source"]
layer_cosines = step["layerwise_gradient_cosine"]
```

| 路径 | 用途 |
| --- | --- |
| [manifest.json](manifest.json) | 新文件 SHA-256、大小、数组 shape/dtype、各案例帧索引、统一色标、各图选择及旧数据引用 |
| [coverage_matrix.csv.gz](coverage_matrix.csv.gz) | 95,760 行，逐 run × case × field × channel × lead 指向原始数组 |
| [figure_coverage.csv](figure_coverage.csv) | Fig. 1–11 × A/B/C/D × u/v × 三案例 × 训练阶段。SHARED 表示训练日志或总体统计按配置共享 |
| [formal/](formal/) | 新运行注册表、真实历史输入、修正数组、逐窗口与逐轨迹误差、逐 Lead 汇总、配对置信区间 |
| [training/](training/) | 每次更新的原始日志和可区分的逐分量重复实验日志 |
| [validation/final.json](validation/final.json) | 新运行第 600 步更新后的物理验证 MSE 和逐验证窗口统计 |
| [diagnostics/](diagnostics/) | 全谱、累计能量、有效秩、前五主模态、相邻 Lead 主角与子空间距离，以及代表性模型的浅层和深层原始 latent 张量 |
| [../plot_data/](../plot_data/) | 原有 122 个配置的位移修正、历史 SimpleRes、共享真值和冻结 DiPred，外加模型网格与源网格的 x/y |
| [../statistics/](../statistics/) | 原有正式训练、幅值校准、筛选验证、Foil 逐轨迹结果及跨几何实验 |

新的输出每个 run 只保存物理 `corrector`。读取器从共享 `truth` 和 `dipred` 在 float32 中计算 `res = truth - dipred`、`pred_final = dipred + corrector` 和 `error_after = truth - pred_final`。全部 20 帧在每个分片内连续保存，切分按案例和位置。源 64×128 历史场和真值覆盖原观测网格，正式推理网格为既定步幅 2 的 32×64。预测、修正及误差只在真实推理所用网格上存在。无实体或流体边界掩码的案例在清单标记 unavailable。原目录的 `measurement_valid` 只记录测量有效性。

每条日志的 `step` 是本阶段更新编号。公共热身使用全局步 1–300。约束训练使用 `global_step = 300 + step`。训练 MSE 和逐步验证 MSE在更新前记录，最终验证收据在第 600 步更新后记录。每个受约束配置的 λ 固定。实际梯度比的分母为 SVD 与 MSE 梯度都存在的参数上的 MSE 范数。`clip_before` 是裁剪函数返回的范数，`clip_after_bound` 是原日志上界，读取器按 PyTorch 的裁剪系数重算 `clip_after`。λ=0 的 SVD Loss 和 SVD 梯度为空值。

Fig. 6 的原始训练曲线保留实际产生归档权重的日志。`formal_component_mse.csv.gz` 另存 17 条控制重复实验的分量 MSE。它们各自的联合 SVD Loss 与 Total Loss 也逐步保存，`formal_component_receipt.json` 记录与原始曲线及最终参数的差异。按分量作图时，后两列仍是同一次重复实验的联合目标。

物理 SVD 以 4×4 patch 的 pixel-unshuffle 展开两个速度分量，通道顺序为 `[component, dy, dx]`，每个 Lead 的矩阵为 32×128。latent SVD 按原 32 个学习通道及 8×16 的 patch 网格展平。主空间距离和主角使用相邻 Lead 的前四个左奇异向量。每个分量的流场图用同一案例下跨位置、运行与全部 20 个 Lead 的对称色标。速度与残差各有独立的共同范围。

逐 Lead 的 95% 配对区间对同一批测试轨迹成对重抽样 5,000 次。物理误差和幅值校准使用相同样本。幅值系数仅由验证数据拟合。历史 Foil 评估的轨迹、帧索引、来源哈希和推理输入边界见 [正式评估收据](formal/all_origin_receipt.json)。原始数据只包含预测所需的 20 帧已观察速度及冻结 Backbone 输出，未来真值在预测生成后进入计分。
