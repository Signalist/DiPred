# 帧间修正的开发记录

协议沿用 20 帧观测、每窗发布并反馈自己的 20 帧。翼型开发含 12 条记录、3 个 Re，受迫圆柱开发含 15 条记录、2 个 Re。先平均每条记录的起点，再在每个 Re 内平均记录，最后各 Re 等权。不同起点共享工况，种子 42 的结果只用于开发。此前翼型及受迫圆柱的历史确认集均已有使用史。目前下列开发比较只读取训练和开发流场。

| 假设及判别 | 受迫圆柱 FNO，1–200 帧 MSE | 翼型 DiPred，1–200 帧 MSE | 下一项决定 |
|---|---:|---:|---|
| 提前五帧起报的主干修订量可以预测误差。比较全局有序回归与保留分布的无序回归。 | 0.001617 / 0.001697 | 0.0003283 / 0.0003214 | 两者均落后于简单修正。根据相似源轨迹选择局部误差。 |
| 在邻近训练片段中联合迁移整段有符号残差。对照有序、无序及只加块内波动。 | 0.001114 / 0.001120 / 0.001103 | 0.0002941 / 0.0002937 / 0.0002944 | 圆柱波动项有小幅收益，翼型有序优势未成立。保留完整路径作为比较。 |
| 按空间频带学习复数时空响应。 | 首窗 0.0002344，强修正 0.0002777。361–400 帧升到 0.04399。 | 361–400 帧 0.001676，强背景 0.0003379。 | 同一起点生成两种预测历史，强制两者的残差变化与预测基准变化抵消。 |
| 成对历史约束，使用初始频谱和合法参考限制增量幅值。 | 有序 0.001678，无该约束 0.001397，简单交接 0.001128。361–400 帧有序改善至 0.002152。 | 固定半幅神经修正为 0.0002894，普通背景 0.0002947。两者作为不同基线。 | 圆柱的长期放大减轻，200 帧仍不如简单修正。改为局部时间位移，并以多窗实际轨迹损失训练。 |

时间位移试验使用主干和参考在每个预测帧前后 1、4、8 个采样点的场差。每窗估计一组空间系数，修正表示为这些差的线性组合，与平均场、逐帧幅值校准一起拟合。跨窗训练每次展开三窗，每 80 次优化刷新完整 400 帧历史。对照包括相同参数量的纯对称邻域和重新训练的无序输入。同一系数反号隔离方向。源训练前缀的数值核对见 [后窗损失对前窗的梯度](results/window_gradients.json)。此处的时间差特征不提供未来实测。

## 复现

从 Corrector-no-gt 目录运行。数据、冻结主干和参考资产沿用目录内原有的复现流程。FNO 主干种子与本轮起点及修正头训练种子分别记录。开发的逐窗文件保留每一帧的 MSE 和块内均值、波动及内积；窗口编号 t 从零开始。

```bash
source env.sh
python -m error_transfer.study fit forced
python -m error_transfer.study score forced --arms native strong mean open reference ordered unordered gap_unordered no_shadow reverse ordered_first
python -m error_transfer.neighbors fit forced
python -m error_transfer.neighbors score forced --arms local invariant level ac reverse first
python -m error_transfer.response fit forced
python -m error_transfer.response score forced --arms ordered unordered real_fit reverse real_only level ac first
python -m error_transfer.paired fit forced --arms ordered unordered plain independent
python -m error_transfer.paired score forced --arms ordered unordered plain independent reverse uncapped half base first
python -m error_transfer.check_gradient
python -m error_transfer.lag_filter fit forced --arms signed symmetric invariant
python -m error_transfer.lag_filter score forced --arms signed symmetric invariant reverse
python -m error_transfer.summary error_transfer/results/forced_dev_400_42.csv.gz
```

翼型将域名换为 `dipred`，首项基线只使用 `native strong mean`。固定半幅比较用 `paired score dipred --arms base`。局部残差库需保存与训练来源配套的 POD 和轨迹，辅助信息及其检索开销属于模型成本。
