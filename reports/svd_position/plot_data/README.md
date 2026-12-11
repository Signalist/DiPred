# SVD 位置研究绘图数据

本包保存三个真实翼型窗口。各位置、各强度和各训练阶段共用相同窗口，每个窗口保存完整的 20 帧 u/v。图中五列取 Lead 4、8、12、16、20，真值放在最底行。案例按固定 P1 教师谱配置相对 DiPred 的窗口误差选取，含改善、普通和失败。选择发生在历史评分之后，用于示意。轨迹、起点、误差改善和可复算的选择规则见 [manifest.json](manifest.json)。

| 绘图编号 | 代码位置 | 实际约束对象 |
|---|---|---|
| A | P1 | Corrector 浅层特征 |
| B | P2 | Corrector 深层 latent |
| C | P3 | Corrector 输出的物理残差 |
| D | P4 | DiPred 与 Corrector 的最终预测场 |

注册表中原名 `B.rho.0` 的配置是同架构无约束对照。图表中编号 B 指深层 P2。`SimpleRes` 是 λ=0 时要展示的历史修正场，实际具有非零输出。同训练预算的扫参统计使用注册表登记的同架构 MSE 对照。

## Fig. 1–5 流场

每个案例有一份共享数组和按位置、训练阶段切分的修正数组。通过 `cases[case].outputs[run_id]` 找到对应文件和数组键。共享的 `truth` 与 `dipred` 同网格。确定性还原 `res = truth - dipred`、`pred_final = dipred + corrector`、`error_after = truth - pred_final`。方法键同时关联位置、损失定义、实际 λ、目标 ρ、种子、训练阶段和相应训练记录。

- Fig. 1 的六行为 DiPred、Res、Corrector、DiPred+Corrector、Error After、Truth。使用 `simple_res` 和 `best_validation`。
- Fig. 2–4 依次使用 `corrector`、`pred_final`、`error_after`。λ 曲线应按 `objective`、`mode`、`phase` 和种子筛选，再按 `lambda_value` 排序。固定 λ 试验为 12 步，校准 ρ 筛选为 40 步，正式训练为 600 步。各图末两行为 Res 和 Truth。
- Fig. 5 使用 `matched_rho.runs` 或 `best_validation`。同 ρ 比较采用目标初始梯度比 0.12 的 40 步筛选，每个位置按选择集 MSE 取一个配置。最佳验证组在各位置的正式同损失、同强度三种子结果中按种子均值选胜者，用种子 42 展示。实际每步梯度比见训练表。

```python
from pathlib import Path
from research.svd_position.plot_data import LEADS, read_case

root = Path("reports/svd_position/plot_data")
fields, window, config = read_case(root, "typical", "SimpleRes")
u = fields["corrector"][0, [lead - 1 for lead in LEADS]]
print(u.shape, window["frame_indices"])
```

共享 `truth_source` 保留未插值的 64×128 PIV 实测网格。配对评分和方法输出使用冻结 DiPred 原有的 32×64 网格。网格坐标和时间索引保持源精度。速度值保留数据原物理尺度，源 HDF5 没有逐变量单位属性或翼型固体掩码。字段 `measurement_valid` 只表示该点的 u/v 实测值有限。源文件若提供实体掩码则使用其原网格对应值。

流场按原始 x/y 坐标及几何长宽比摆放。按案例、速度分量分别设置速度和残差两套共享色标。`color_abs_max` 是全 20 帧、全部 λ 与方法共同的绝对最大值，色标范围为 `[-limit, +limit]`，裁剪比例为零。使用 `RdBu_r`，不插值。官方竞赛图明确使用红蓝发散色谱表示正负涡量，`RdBu_r` 是本数据包的绘图选择。 [RealPDEBench](https://realpdebench.github.io/) · [RealPDE Competition](https://realpdecompetition.github.io/#data)

## Fig. 6–11 训练和定量

- **Fig. 6** 使用清单里的 `training_trace`。各记录含全部实测更新步、训练 MSE、更新前验证 MSE、原始 SVD Loss、加权 SVD Loss 和 Total Loss。300 步共享热身见 `warm-P0.csv.gz`。其后每个分支从第 301 步起计，原始 `step` 从 1 计。不同损失定义下的原始 SVD Loss 仅在各自定义内解释。
- **Fig. 7** 使用相同训练记录里的梯度范数、实际比率、全局余弦和逐层字段。读取 `weighted_svd_grad_norm` 与 `weighted_applied_svd_grad_norm` 可区分投影前后的实际梯度。
- **Fig. 8–9** 的完整 1–20 帧测试曲线取 `formal_test_by_track_seed_lead_channel` 或其汇总。按相同速度分量、Lead、轨迹和种子比较 DiPred 和 SimpleRes。版式为 5:2。筛选配置和三例的所有实际输出均可使用 [window_scores.csv.gz](window_scores.csv.gz)。
- **Fig. 10–11** 的原始 λ/ρ 敏感性及同预算改善取 `lambda_rho_validation`，正式整体成绩用 `formal_test_metrics` 和 `formal_paired_effects`。热力图的历史 SimpleRes 基准可使用正式表的 `simple_gain_pct`。筛选表的 `same_step_gain_pct` 使用同预算无约束头基准。验证集的各精确窗口 MSE 已在 `selection_window_scores` 中保存，切换基准时按相同窗口重算，避免混用验证集合或 12/40/600 步训练。
- 共享和修正分片中的 `__sigma` 和 `__cum_energy` 均为真实场的 32 个奇异值和累计能量，逐帧保留。A/B 分片额外含激活 tap 的谱。方向和幅值使用 `a = mean(res × corrector)`、`q = mean(corrector²)`，由 `2a - q` 重建 MSE 收益。正式逐轨迹统计和案例评分均发布这两项。

[清单](manifest.json) 包含分片哈希、维度、类型、训练记录和上游数据路径。本包独立读取和校验只需 NumPy。生成端复用原冻结权重和实测数据。仓库中的读取命令如下。

```bash
python -m research.svd_position.plot_data verify reports/svd_position/plot_data
```

完整研究结论见 [SVD 中文报告](../final_research_report.md)。
