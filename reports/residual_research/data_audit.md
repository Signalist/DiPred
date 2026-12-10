# 数据与实验审计

研究从远端 `pdf` 的 `05b324e2c` 开始，在独立工作树操作。本地另有分叉的隐空间实验 `70c3c01f8`。其中滚动闭环结果用作历史证据，直接 20→20 优先复用远端发布权重。原实验结果与权重保留。

## 对齐与尺度

`X_true` 是目标 u、v，`X_pred` 是冻结 DiPred 的预报，`R_true = X_true − X_pred`，`R_pred` 是修正器的物理量输出，发布量为 `X_pred + R_pred`。样本零基起点为 s，HDF5 读取观测 `[s,s+20)` 与目标 `[s+20,s+40)`。Lead 1 对应 s+20，Lead 20 对应 s+39。原始数组按时间、纵向、流向存储，64×128 网格每方向隔点抽样为 32×64，u/v 分通道。预测调用以 checkpoint 的 mean/std 标准化历史，使用零初始噪声乘子和固定四次去噪推导整个未来窗口，并按相同 mean/std 还原速度。修正器的尺度独立，由拟合集物理观测和标签估计。其输出只乘尺度，残差无需加均值。

## 数据角色

采用已发布的物理轨迹协议。41 条拟合轨迹来自 9 个名义 Reynolds 档，5 条选择轨迹来自 16500 档，12 条历史开发轨迹来自 6300、7575、26700 档。发布的直接预报语料分别有 123、10、24 个预测起点。原协议的 test 另有 12 条轨迹，分别来自 3750、13950、22875 档。它是已有历史访问记录的测试队列。正式比较对所有可用的连续 40 帧样本使用共同起点、原尺度 MSE 与同一主干输出。显著性由原始文件数决定，滑窗与种子属于文件内重复测量。

Foil 的攻角和 Reynolds 档用于工况比较。32×64 张量是翼型尾流测量窗口，网格外缘只能作为测量窗口边缘。现有 checkpoint 与数据加载只支持这组 u/v 场。不同攻角可比较，真实障碍形状、不同 PDE 需另外验证。

- [原直接预报数据加载](../../research/residual_20to20/data.py)
- [冻结主干、残差输出与闭环反馈](../../research/structured_residual/core.py)
- [冻结记录、输入切片摘要与历史档案](../../research/residual_20to20/results/)
- [原始物理轨迹清单](../../results/residual_dynamics/protocol.json)

## 核验结果及历史访问

运行审计校验发布的三个归档及成员 SHA-256、各角色原始记录前 200 帧身份、实体轨迹及 Reynolds 档互斥、各窗观测/目标的字节摘要。冻结模型的签名为 `834260c9838b058d3e415b1efbd3fa19f7998884a36e46d14d62b10ed3ad8cfe`。123/10/24 窗切片记录与出版回执完全一致。在现运行环境重算的真残差，最大点差不超过 4.44×10⁻⁵、相对 RMS 点差不超过 0.021%。数值逐位再现尚未达到，回放的 C0、CS、CM 在发布主干上逐窗 Lead MSE 最大差为 4.50×10⁻⁸。新各臂从同一重算主干出发。审计未检出错位、跨角色数据重叠或尺度错配。

原始访问台账只把 46 条原训练轨迹标作该 Backbone 的拟合记录，包括本轮的 5 条选择轨迹，故其独立性只适用于 Corrector 的拟合。12 条历史 test 轨迹没有 Backbone 拟合记录，曾用于已有研究评分。本轮 test 不进入 Corrector 的监督、尺度、超参数或 checkpoint 选择。正式校正增益使用这些数据时，应称为历史留出复核。

跨几何使用公开 RealPDEBench 受控圆柱 30 条实测轨迹，统一读取起点 0 与 2770，32×64 区域池化与原 Foil 隔点抽样的处理不同。圆柱仅用于冻结 Foil 模型的零样本结构描述。二维周期 Navier–Stokes 的缓存物理标签与原 64 条数值参考逐量对齐。PDEBench Burgers 128 条数值轨迹按 0、20、40 起点读取并核对已发出回归预测、原始数据与 checkpoint 身份。这两项用各自治理下的冻结主干，不能用于消去主干类型差异后的 PDE 归因。

- [重放审计回执](statistics/replay_audit.json)
- [跨域来源、维度、时间间隔和内容摘要](statistics/transfer_provenance.json)
- [原访问台账](../../Corrector-no-gt/wake_audit/results/record_history.csv)

原始 Foil 队列以本仓库原比赛数据切片的身份为准。RealPDEBench 当前官方数据更新后的翼型与版本不能由项目内部队列名代替。 [RealPDEBench 版本说明](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/blob/main/README.md) · [受控圆柱实验](https://realpdebench.github.io/datasets/controlled-cylinder/)

所有 70 条登记 Foil 轨迹的时间坐标单调，相邻采样约 20 ms。HDF5 中 Reynolds 数与攻角逐文件核对，采样格距与原主干训练暴露标记均单独记录。 [时间坐标和训练暴露回执](statistics/source_clock.json)

## 实验记录索引

| 队列 | 已用证据 | 作用 |
|---|---|---|
| 历史自主滚动 | 主干、C0、连续性、递推、打乱及均值幅值对照，发布的 200/400/600 帧配置、权重和训练回执 | 核查机制与自主历史，保留原协议的开发数据重复使用边界。 [归档](../../research/structured_residual/README.md) |
| 既有直接 20→20 | 45 份修正权重、编码器、训练日志与逐 Lead 评分，清单逐成员校验 | 同一次冻结预报下核查历史方法及梯度。 [发布清单](../../research/residual_20to20/results/manifest.json) |
| 本地隐空间分叉 | `70c3c01f8` 的重建、固定秩映射和反馈预测诊断 | 提供已有离线机制背景。本轮采用远端已发布的直接预报对照决定正式评价。 [已发布直接实验](../../research/residual_20to20/REPORT.md) |
| 本轮研究 | 来源校验、物理谱、跨域结果、复核全测试覆盖、共享热身消融和幅值解析对照 | 详细命令和归档位置见复现文档。 [复现实验](reproduce.md) |
