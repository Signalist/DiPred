# DiPred 单轨迹残差研究

[统一结果与适用范围](RESULTS.md) · [研究状态](CAMPAIGN_STATE.json) · [逐项实验账本](EXPERIMENTS.jsonl) · [研究决定](DECISIONS.md)

本分支从 `conditional-residual-transport@1db2baf9` 接续。源训练集 31 条轨迹、899 个窗口，源验证 15 条、60 窗。两个旧评估队列各 12 条、48 窗，都有研究使用史。新的实测圆柱和受控圆柱各 12 条、24 窗，两种主干在完全相同的输入和输出网格上评价。部署只输入物理速度数组，单个样本形状为 `[2,20,32,64]`，分布预测输出 `[K,N,2,20,32,64]`。研究数据、模型、分数按原始轨迹归并；新增起点不作为独立试验单位。

## 证据入口

| 问题 | 实现及训练 | 原始证据 |
|---|---|---|
| 预算、条件流与采样均值 | [预算报告](BUDGET_RESULTS.md) | [独立训练种子](budget_confirm_queries.csv.gz)、[推理代价](budget_issuance_timing.csv) |
| 高分辨率输入、绝对物理量和时变误差 | [点预测报告](FINE_RESULTS.md) | [模型与哈希](fine_manifest.json)、[机制对照](fine_mechanism_paired.csv) |
| 粗细生成、条件尺度与随机投影评分 | [生成模型报告](COUPLED_RESULTS.md) | [三种子文件配对](coupled_multiseed_pairs.csv)、[17 个运行](COUPLED_EXPERIMENTS.jsonl) |
| 相同 flow 的边际与区域目标 | [训练与采样](objectives.py) | [配对结论](objective_pairs.csv) |
| 时间核、条件协方差及直接条件均值 | [时间协方差](temporal_control.py)、[独立监督均值](location.py) | [时间协方差结果](temporal_pairs.csv)、[条件均值结果](location_pairs.csv) |
| 跨几何、跨主干与失效方向 | [冻结协议](TRANSFER.md)、[新面板哈希](transfer_freeze.json) | [原始逐窗口查询](transfer_queries.csv.gz)、[条件与目标交叉](centre_cross_windows.csv.gz)、[开封后点预测复核](post_panel_pairs.csv) |

近邻论文的先验、信息条件与本站适配见 [方法来源](NEIGHBORS.md) 和 [源码锁](SOURCES.lock.json)。P 衡量速度场物理 MSE，D 的主评分为等权区域查询 CRPS / 各查询训练尺度，T 单列边际和区域 0.95 pinball。Q6 是指定区域绝对误差的最大值；它的 CRPS 和 0.95 pinball 各自评价该标量的预测分布。

## 复现

在完整工程的 `research/residual_campaign` 执行。稀疏工作树可用 `DIPRED_CORRECTOR_DIR` 指定含 `flow.py` 的原研究目录，`DIPRED_SOURCE_ROOT` 指定含原生权重的 DiPred 目录。历史训练缓存沿用父协议的 `DIPRED_REFERENCE_CACHE` 和 `DIPRED_STATE_CACHE`。

```bash
source setup.sh
python verify_campaign.py
python budget_issue.py --help
python fine_infer.py --help
python coupled_issue.py --help
python issue_field.py joint observed.npy members.npy --members 32
```

训练与旧队列评分顺序如下，A、B、预算扩展的训练命令分别列于各自结果文档。

```bash
for seed in 42 7 109; do
    for arm in local joint score; do python objectives.py "$arm" --seed "$seed"; done
done
python temporal_control.py
python location.py
```

`location.py` 最后一步使用本地 transfer 缓存，首次完整重建时先运行下面的 `transfer.py issue`。

```bash
python register.py
python freeze_transfer.py
python transfer.py issue
python transfer.py score
python replicate_wide.py fit
python replicate_wide.py score
python centre_cross.py
python alignment_probe.py
python post_panel.py
python campaign_tables.py
python counterexample_tables.py
```

跨几何复现需要既有真实 Arrow 档案和竞赛 FNO。可通过 `PIV_ARCHIVE`、`REALPDE_KIT` 与 `CAMPAIGN_TRANSFER_CACHE` 指定位置。Git 中保存输入、真值窗口、权重和数据划分的摘要，以及逐文件分数。原始实测速度和本地二进制评估缓存保留在本机。权重以发布时的 SHA256 校验；重新训练后应另存运行目录以保留发布版本。
