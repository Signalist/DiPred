# SVD 位置与 λ 实验的最小绘图数据

本目录提供 Fig1–Fig5 的真实流场及其关联统计。使用一条 typical 轨迹、v 分量、Lead 4、8、12、16、20 和完整的 32×64 评估网格。根目录的 NPZ 保留原始归档。只需下载清单和选定图表引用的 JSON/CSV 即可读取纯文本版。

```bash
python -m research.svd_position.plot_minimal verify
```

| 数据 | 路径或索引 |
| --- | --- |
| 共享参考流场与网格 | `fields/shared/<物理量>/lead_NN.json`，坐标使用 `grid.json` |
| 修正流场 | `fields/<位置>/lambda_<λ>/<配置>/corrector_v/lead_NN.json` |
| 训练 Loss | 清单的 `training.paths`，按配置定位位置和 λ 下的 CSV |
| 逐帧 MSE 与修正率 | `mse_by_lead.csv` 和 `correction_rate.csv`，Lead 1–20 |
| 配置与 λ 扫描 | `configs.csv` 和 `lambda_sweep.csv` |

`manifest.json` 的 `field_index` 用物理量或配置 ID 定位数组。`planes` 按帧记录 `[文件路径, 起始行, 结束行]`。行从零开始，结束行取开区间。逐行拼接后按清单的 dtype 转回原始数组。x 随列号递增，y 随行号递减。测量有效性数组记录观测状态，源记录缺少实体边界掩码。

四位置的主扫描沿用 P1-teacher、P2-sub、P3-spectrum、P4-spectrum。λ 为训练时加在 SVD Loss 前的实际系数。旧正式实验的权重逐种子保留，以 `config_id` 对应 `objective`；投影梯度实验标记 `+projected`，筛选实验和非 SVD 目标不纳入本数据集。不同目标或随机种子的配置信息可使用表中对应列筛选。Seed 42 的同目标正式曲线包含已有 λ 和八个精确目标 λ。历史 SimpleRes 是四位置共用的 λ=0 展示与测试参照，DiPred 是未修正测试参照。两者都没有本次 SVD 训练日志。

最佳配置沿用 Seed 42 的正式验证选择口径，在已完成的常规 SVD 训练中按第 600 步更新后的物理验证 MSE（联合 u/v）最小值选择。同一配置在测试集的 v 分量结果只用于评估与展示。测试 MSE 覆盖冻结 Foil 测试的 12 条轨迹和每条 829 个合法窗口，先对每个窗口的物理网格点求均值，再在同一 Lead 上对所有窗口求均值。

Truth 和 DiPred 在各配置之间共用。`configs.csv` 中的 `array_index` 对应 NPZ 内的数组位置。JSON 使用配置 ID 查找。剩余物理量由下列公式计算。

```python
res = truth_v - dipred_v
pred_final = dipred_v + corrector_v
error_after = res - corrector_v
```

所有流场保留物理尺度下的 v 分量及 Lead 4、8、12、16、20。清单中两组色标由同一批真实数组共同计算，残差组以零为中心。训练 CSV 中全局步 1–300 为热身，同一 Seed 的热身仅出现一次，关联见清单。正式更新为全局步 301–900，逐步验证为更新前记录，最终选模使用更新后的验证值。Loss 权重等式按原始 float32 计算精度核对。
