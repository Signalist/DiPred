# 复现逐帧空间子空间实验

从 `Corrector-no-gt/` 运行。沿用父目录的工作区布局、CUDA 环境、冻结 DiPred、训练模板与既有两种模拟修正权重。历史 HDF5 由 `flow.py` 按轨迹名查找。Git 分支提供本轮训练权重和开发集结果。本轮环境为 PyTorch 1.14.0a0、NumPy 1.22.2、pandas 1.5.2、Matplotlib 3.6.2 和单张 A100 80 GB。原始流场依赖见[父实验的复现说明](../REPRODUCE.md)。

## 从训练集重建

```bash
source env.sh
mkdir -p spatial_subspace/results spatial_subspace/weights
python -m spatial_subspace.diagnose
python -m spatial_subspace.train --arms A B C D E --seeds 42 109
python -m spatial_subspace.projection
python -m spatial_subspace.projection --axis location
python -m spatial_subspace.audit
python -m spatial_subspace.localize
python -m spatial_subspace.modes
python -m spatial_subspace.matched_modes
python -m spatial_subspace.mechanism --seeds 42 109
```

逐帧诊断会生成 E 使用的训练 Gram 矩。投影估计器使用种子 42 的 A，在训练轨迹上拟合。每个文件的两个开发起点均以 20 帧真实历史初始化。未来场只用于计算诊断目标与事后评分。模型训练时按当前缓存历史重发主干，建立该输入对应的监督残差。

## 用随附权重复算无观测滚动

```bash
source env.sh
python -m spatial_subspace.rollout --names native analogsplit analogdiagonal
python -m spatial_subspace.rollout --names A B C D E A_lock B_lock C_lock D_lock E_lock --seeds 42 109
python -m spatial_subspace.rollout --names project_raw_estimated project_raw_prior project_raw_pooled project_raw_shrink project_remaining_estimated project_remaining_prior project_remaining_pooled project_remaining_shrink
python -m spatial_subspace.rollout --names location_remaining_estimated location_remaining_prior location_remaining_pooled location_remaining_shrink location_remaining_shrinkprior location_remaining_shrinkpooled
python -m spatial_subspace.summarize
python -m spatial_subspace.figures
python -m spatial_subspace.verify_results
python -m spatial_subspace.cost
```

`common.issue` 把每个 20 帧块的输出作为下一次输入。`*_lock` 将每个候选的窗均修正替换为同一历史上 analogsplit 的窗均修正。两条策略之后会产生各自的历史。`prior` 是按训练阶段和提前量估计的固定投影，`pooled` 是当前预测块内共享的估计投影，`shrink` 只把候选的逐帧能量调到与投影后相同。

## 结果表

| 文件 | 观测单位及含义 |
|---|---|
| `relations_{train,development}_{native,analogsplit}.csv` | 每条轨迹、起点、窗口、残差类型、Patch 方向和秩的能量、各配对重合度、谱隙与有效率 |
| `offline_projection.csv`、`offline_location.csv` | 两种共同历史上每个窗口的重建能量、预测投影误差、等能量缩放比较及方向重合。前者覆盖所有窗，后者抽取第 1、2、5、10、20 窗 |
| `individual_modes.csv`、`matched_modes.csv`、`remaining_regions_leads.csv` | 主模态与主子空间的区别、不同 Patch 步长，以及按初始化活跃区和提前量分层的结果 |
| `training_*.csv`、`predicted_subspaces_*.csv` | 各臂训练梯度与有效性，每个种子的共同 A 开发历史上预测子空间的时间重合和真值对齐 |
| `frames_*.csv`、`windows_*.csv` | 按文件、起点和提前量的逐帧双分量 MSE，以及窗均误差、波动误差、能量、相关性 |
| `trajectory_scores.csv`、`closed_loop_{summary,paired}.csv` | 按文件配对的时段统计。轨迹级区间合并同一轨迹的两个起点，对 A–E 先配对种子再重采样 |
| `audit.json` | Patch 逆变换、能量恒等式、退化谱梯度、闭环历史及重新发布主干检查 |

表中 `first` 是从 1 开始的预测窗首帧，`start` 是原轨迹中的零基初始化位置。离线 `oracle_lag1` 在每个窗首取了回绕占位，使用其 `*_leads2to20` 或 `overlap2to20` 列进行相邻比较。`oracle_lag10` 的循环索引在 20 帧窗内对应绝对距离 10。`unprojected` 表示全空间，重合度占位值 1 不参与对子空间的判断。所有百分比区间使用相同 12 条开发轨迹、5,000 次有放回配对抽样。
