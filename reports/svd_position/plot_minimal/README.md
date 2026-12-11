# SVD 位置与 λ 实验的最小绘图数据

此目录支持 A-1 至 D-4、E-1 至 E-3、F-1 至 F-5 共 24 张研究图表。只需本目录的 8 个文件即可读取所有数值。仓库的 `research/svd_position/plot_minimal.py` 提供校验及数据读取入口，运行时只需要 NumPy。

```bash
python -m research.svd_position.plot_minimal verify
```

| 图表 | 数据来源 |
| --- | --- |
| A/B/C/D-1 | 从 `configs.csv` 按位置读取 `is_best=1` 的 `array_index`，再读`shared.json` 和 `correctors.json` |
| A/B/C/D-2～4 | `shared.json` 和 `correctors.json` 及 `configs.csv` 中对应的同目标 Seed 42 配置。按实际 λ 排序，SimpleRes 共用一次 |
| E-1～3 | `shared.json` 和 `correctors.json` 及各位置验证集最佳配置 |
| F-1 | `training.csv` 中的原始目标 Loss，按 `config_id` 与 `configs.csv` 连接 |
| F-2、F-3 | `mse_by_lead.csv`。修正率为 `100 * (1 - method / dipred)` |
| F-4、F-5 | `lambda_sweep.csv` 与 `configs.csv`。F-4 按位置、目标和种子分组，F-5 使用四位置共有的八个目标 λ |

四位置的主扫描沿用 P1-teacher、P2-sub、P3-spectrum、P4-spectrum。λ 为训练时加在 SVD Loss 前的实际系数。旧正式实验的权重逐种子保留，以 `config_id` 对应 `objective`；投影梯度实验标记 `+projected`，筛选实验和非 SVD 目标不纳入本数据集。不同目标或随机种子的配置信息可使用表中对应列筛选。Seed 42 的同目标正式曲线包含已有 λ 和八个精确目标 λ。历史 SimpleRes 是四位置共用的 λ=0 展示与测试参照，DiPred 是未修正测试参照。两者都没有本次 SVD 训练日志。

最佳配置沿用 Seed 42 的正式验证选择口径，在已完成的常规 SVD 训练中按第 600 步更新后的物理验证 MSE（联合 u/v）最小值选择。同一配置在测试集的 v 分量结果只用于评估与展示。测试 MSE 覆盖冻结 Foil 测试的 12 条轨迹和每条 829 个合法窗口，先对每个窗口的物理网格点求均值，再在同一 Lead 上对所有窗口求均值。

`shared.json` 使用既有 typical 窗口的 `truth_v`、`dipred_v` 和 `lead`。坐标为实际评估网格的坐标，按本数据集的浮点精度保存。测量有效区与物理边界掩码是不同的数据。该窗口的源记录无物理边界掩码。`correctors.json` 的 `corrector_v[array_index]` 对应 `configs.csv`。空索引表示该行仅提供统计或运行状态。JSON 中的流场数值可按清单转换回原始 float32。数组的维度与索引见清单。读入后可计算以下场。

```python
res = truth_v - dipred_v
pred_final = dipred_v + corrector_v
error_after = res - corrector_v
```

所有流场保留物理尺度下的 v 分量及 Lead 4、8、12、16、20。清单中两组色标由同一批真实数组共同计算，残差组以零为中心。训练 CSV 中全局步 1–300 为热身，同一 Seed 的热身仅出现一次，关联见清单。正式更新为全局步 301–900，逐步验证为更新前记录，最终选模使用更新后的验证值。Loss 权重等式按原始 float32 计算精度核对。
