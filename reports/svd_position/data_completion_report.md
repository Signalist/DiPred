# SVD 位置研究绘图数据补全报告

## 交付范围

以 `pdf` 分支的 `6bd8b048fc7494069903aa76b09d37f2a104274e` 为基线。原有数据验证通过，122 个配置全部复用，包含 82 个常规筛选、2 个扩展筛选、36 个 600 步正式训练配置与 2 个历史 SimpleRes 配置。Fig. 1 直接复用原先按三个种子验证集结果选择的各位置代表。Fig. 2–4 及 Fig. 6 的正式扫描复用其中 5 个非零约束配置和 1 个严格匹配的零权重对照，补训 11 个配置。累计可读 133 个配置。

已有历史场、色标和逐运行输出的缺口属于整理及导出。Fig. 1 的数组已存在，补齐了绘图入口、索引和代表成图。三个案例的连续 20 帧历史观测来自原 HDF5，新增正式输出及代表 latent 来自已核验的模型推理。新增运行的历史测试覆盖 12 条轨迹，每条 829 个合法预测起点，导出 5,280 条轨迹 × 配置 × Lead × 分量记录。三个案例分别独立核对了 1,320 条新增窗口误差记录与测试评估收据。源数据与模型网格范围见 [读取说明](final_plot_data/README.md)。

## 正式扫描

所有 11 个新增配置固定 Seed 42、同一批训练与验证窗口、初始化、归一化、批次顺序和 AdamW 热身状态。复用共同 300 步热身后，每个配置执行 600 步，共 6,600 次新的正式更新。λ 以相同八个热身批次的梯度范数校准，之后固定。共同严格对照是 `full.42.B.rho.0`。左侧展示行中的历史 SimpleRes 有真实非零修正场。

| 位置 | 目标 | 正式目标 ρ | 实际 λ（同顺序） | 原有档位 |
| --- | --- | --- | --- | --- |
| A / P1 浅层特征 | P1-teacher | 0.03, 0.12, 1, 3 | 0.000408482, 0.00163393, 0.0136161, 0.0408482 | 3 |
| B / P2 深层 latent | P2-sub | 0.01, 0.03, 0.12, 0.48 | 0.000435401, 0.00130620, 0.00522481, 0.0208992 | 0.03 |
| C / P3 物理修正输出 | P3-spectrum | 0.03, 0.12, 0.48, 1 | 0.000450499, 0.00180200, 0.00720799, 0.0150166 | 0.48 |
| D / P4 最终预测场 | P4-spectrum | 0.01, 0.03, 0.12, 1 | 0.313957, 0.941870, 3.76748, 31.3957 | 0.01, 1 |

D 保留已观测到明显退化的 ρ=1 端点。它在历史测试的双分量逐 Lead 平均 MSE 为 1.29546×10⁻⁴，比匹配对照的 1.16128×10⁻⁴ 高约 11.55%。其余三档聚焦较低约束区间。所有位置共同的 ρ=0.12 用于 Fig. 5，其中 λ 跨位置不同。Fig. 5 同时保留原三种子验证选型和纳入本次补训后的 Seed 42 正式验证选型。研究对比来自历史测试，样本级效果和轨迹配对区间可单独读取。

显式固定 λ 的压力实验只有 12 步，校准 ρ 的筛选与扩展筛选为 40 步。它们与正式 600 步优化的参数状态、验证对照及测试覆盖不同。图件按 phase、mode、objective 和 Seed 分组，扩展筛选中只有 A、B 的既有补充档。不同目标的 λ 和不同 Seed 的校准权重不能作为同一条权重扫描。

## 完整性矩阵及数据位置

流场图固定显示 Lead 4、8、12、16、20，数值分片保留 Lead 1–20。三个案例为 `improvement`（13950_20.h5，起点 610）、`typical`（13950_0.h5，起点 635）和 `failure`（3750_20.h5，起点 498）。原选择规则基于固定的 A 方法收益分布，涵盖改善窗口、中间窗口与失败窗口。跨几何的 Controlled Cylinder 流场和指标已有独立发布。全部流场采用原坐标、等轴单位比例和 `RdBu_r`，共同色标在清单中有精确值。样式参考 [RealPDEBench](https://realpdebench.github.io/) 和 [RealPDE Competition](https://realpdecompetition.github.io/)。

| 图 | 正式 A/B/C/D | u/v | 三案例 | 筛选覆盖 | 原始数据 |
| --- | --- | --- | --- | --- | --- |
| 1 修正过程 | 全部 | 分图 | 全部 | 正式代表和历史 SimpleRes | [旧案例共享场和正式切片](plot_data/) |
| 2 Corrector | 每位置 4 档 + 两种对照 | 分图 | 全部 | 固定 λ、校准 ρ、A/B 扩展，分别输出 | [旧分片](plot_data/)、[新增修正](final_plot_data/formal/) |
| 3 最终预测 | 与 Fig. 2 相同 | 分图 | 全部 | 同 Fig. 2 | [Fig. 2 同源数组及恒等式](final_plot_data/README.md) |
| 4 剩余误差 | 与 Fig. 2 相同 | 分图 | 全部 | 同 Fig. 2 | [Fig. 2 同源数组及恒等式](final_plot_data/README.md) |
| 5 跨位置 | 同 ρ 及两套验证选型 | 分图 | 全部 | 原 40 步同 ρ 仍可读 | [代表配置索引](final_plot_data/manifest.json) |
| 6 训练损失 | 每位置 4 档 + 匹配对照，每档 600 步 | 原训练为联合目标，重复实验逐分量 MSE | 配置级共享 | 独立训练图 | [原始日志](statistics/training/)、[新增及逐分量日志](final_plot_data/training/) |
| 7 梯度 | 全部 | 对双分量损失的梯度 | 配置级共享 | 原逐步日志可读 | [原始日志](statistics/training/)、[新增日志](final_plot_data/training/) |
| 8–9 逐 Lead 误差与修正率 | 全部 | 分图 | 案例和完整测试均可读 | 筛选验证数据独立 | [正式评估](final_plot_data/formal/)、[历史窗口评分](plot_data/window_scores.csv.gz) |
| 10 筛选热力图 | 四位置常规，A/B 扩展 | 逐分量原值可读，默认图为联合分数 | 验证集共享 | 固定 λ 与校准 ρ 分图 | [筛选网格](statistics/screen_grid.csv)、[逐窗口验证误差](statistics/selection_scores.csv.gz) |
| 11 正式测试热力图 | 全部 | 分图 | 测试轨迹统计 | 正式 600 步 | [正式逐 Lead 评分](final_plot_data/formal/test_by_lead_channel.csv) |
| 全谱、主模态和方向分解 | 全部 | 物理谱使用联合 u/v patch 矩阵 | 全部 | 旧筛选谱可读 | [旧分片全谱](plot_data/)、[高阶诊断](final_plot_data/diagnostics/) |

可机读的 [Figure × A/B/C/D × u/v × case × phase 矩阵](final_plot_data/figure_coverage.csv) 和 [配置级覆盖矩阵](final_plot_data/coverage_matrix.csv.gz) 随仓库发布。原有场与新输出用共享索引读取。重新计算误差时与两套归档评分逐项核对。读图无需下载模型权重或读取完整训练数据。

## 验证和限制

1. `python -m research.svd_position.plot_data verify reports/svd_position/plot_data` 核对原始发布。
2. `python -m research.svd_position.completion_data verify` 核对 SHA-256、形状、索引、训练阶段、公共热身、逐步损失、速度恒等式及测试 MSE。
3. `python -m research.svd_position.completion_figures --out /tmp/dipred-abcd` 可生成完整的 PNG 和 PDF。

Foil 源观测为 64×128，冻结 DiPred 和这项研究的模型在 32×64 网格预测。两分量原始观测保留 64×128，预测数据保持模型完整输出分辨率和物理尺度。原 Foil 文件缺少实体/流体 mask 和速度分量单位属性，测量有效性独立标记。本次新增文件无模型权重、Checkpoint、优化器状态、完整原始训练集或 Git LFS 指针。文件按窗口和位置切分。

正式训练的原始 Loss 联合计算 u、v。逐分量 MSE 通过从相同热身状态重复测量 17 个正式配置补齐，共 10,200 次诊断更新。重复实验的原始日志单独发布，其联合 Loss 与各自 MSE 使用同一次运行。其中 12 个重复实验通过逐步日志和最终参数容差检查，5 个复用配置出现超容差差异。精确恢复这 5 条旧轨迹逐步分量 MSE 所需的逐步权重或分量日志当时没有留存。逐步数值及最终张量差异见 [重复实验收据](final_plot_data/training/formal_component_receipt.json)。

数据发布提交可在 `pdf` 分支用 `git log -1 --format=%H -- reports/svd_position/final_plot_data/manifest.json` 定位。
