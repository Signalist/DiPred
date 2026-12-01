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

## 受迫圆柱上的后续判别

初始窗的宽频时空修正确实能改善之后的自由推进。在相同条件轨迹估计器上，仅改变最初一次发布，正确顺序、重新训练的无序、反转修正序列及零增量的 1–200 帧 MSE 分别为 0.0010861、0.0010940、0.0011486、0.0011156。第 361–400 帧四者收敛到约 0.0022525。在当前实现中，后期中心更依赖固定的源参考，不能将这项初始化收益解释为远期仍能识别瞬时相位。

- 峰值频率与三阶谐波拟合解释受迫训练记录的 44%–94% 的 16 模态速度波动能量。利用初始观测及第一次神经预报匹配源相位后，沿径向和切向投影整窗的参考差。开发 400 帧 MSE 为 0.001574，简单交接为 0.001721，重训无序为 0.001555。长期收益尚无法归因于切向修正。
- 对短时间的源轨迹延续，比较 4 个连续五帧区间的联合误差回归及逐区间拟合。受迫圆柱 200 帧分别为 0.001111 与 0.001096，完整的时间协方差在这个读出中没有独立净收益。
- 给每个训练文件拟合从初始观测和首个模型预报到各未来提前量的条件均值。仅拟合 12 个输入坐标，未来场使用 16 个空间模态。将只使用初始条件的路径与每窗重估的增量分开测量。前者在按 Re 留一的四个训练主干副本上校准后，开发 1–200、161–200、1–400 帧 MSE 分别为 0.001087、0.001467、0.001533。每窗重估在相同训练条件下使 200 帧 MSE 升至 0.001257。模型副本只在离线校准时使用。主干种子 42，训练副本仍按原 750 步课程。
- 按多个源轨迹对预测修正的方向一致程度给每个模态赋权，与仅幅值和仅提前量的同宽回归比较。三者的 1–200 帧 MSE 分别为 0.001220、0.001164、0.001192。这一规则尚无独立价值。
- 初始修正的跨时传递直接从训练记录估计。将源记录首窗实测和其条件均值之差投影到十个方向，拟合后续各提前量的剩余量。在应用中传入首窗**预测**与条件均值之差。加入该项后，受迫开发 1–200 帧的配对点估计只从 0.001135 降到 0.001134。当前重估的主干分歧反而稀释了初始化收益。

时滞条件估计沿用湍流条件速度场估计与线性逆模型中的二阶统计思想。本轮的待检验部分是已发布窗口及后续主干重算如何改变这些关系。[Adrian，Conditional eddies](https://asu.elsevierpure.com/en/publications/conditional-eddies-in-isotropic-turbulence/) · [Penland 与 Sardeshmukh](https://journals.ametsoc.org/abstract/journals/clim/8/8/1520-0442_1995_008_1999_togots_2_0_co_2.xml)

```bash
source env.sh
python -m error_transfer.trajectory_gain bank forced
python -m error_transfer.trajectory_gain fit forced
python -m error_transfer.trajectory_gain score forced --arms joint separate shared misordered independent
python -m error_transfer.phase_transport bank forced
python -m error_transfer.phase_transport fit forced
python -m error_transfer.phase_transport score forced --arms joint diagonal unordered amplitude no_preview reverse no_phase independent
python -m error_transfer.conditional_path prototypes forced
python -m error_transfer.conditional_path bank forced
python -m error_transfer.conditional_path fit forced --arms ordered unordered no_preview anchor agreement magnitude stage_only flat_agreement
python -m error_transfer.conditional_path score forced --arms ordered unordered no_preview anchor agreement magnitude stage_only flat_agreement independent reverse
python -m error_transfer.crossfit
python -m error_transfer.conditional_path fit forced --arms ordered unordered anchor --crossfit
python -m error_transfer.conditional_path score forced --arms ordered unordered anchor reverse --crossfit
python -m error_transfer.pulse_probe forced
python -m error_transfer.innovation bank forced
python -m error_transfer.innovation fit forced --crossfit --arms ordered unordered no_carry no_pulse no_current
python -m error_transfer.innovation score forced --crossfit --arms ordered unordered no_carry no_pulse no_current reverse
```

## 受迫圆柱候选冻结

主候选每窗都计算原生主干。首窗在空间频带中估计有符号的联合修正。后续窗口用初始化和第一次主干预报检索训练轨迹的条件速度路径，保留 16 个速度模态，正交补的背景取匹配源记录的长期均值。每个速度通道分阶段拟合两个标量，分别乘当前整场参考与主干之差、初始化平均场与源背景在正交补内之差。在种子 42 的末阶段，两个通道的第一系数约为 0.750 和 0.741，发布场继续保留当窗主干。删除后续主干、开环使用原始主干历史、移除首次谱修正和重训无序时间输入均作为独立对照。

开发网格取两个 Re 的 15 条文件，每 420 帧开始一次 400 帧预报，共 135 次发布。种子 42 的 1–200 帧 MSE 分别为主候选 0.0010911、重新训练的无序 0.0011115、无后续主干 0.0012126、自主主干开环 0.0011291、之前的重训开环 0.0011485、简单交接 0.0011630。主候选和交接在 161–200 帧分别为 0.0015158 与 0.0015142。四个历史确认 Re 及全部比较已固定，文件内容列于 [确认清单](results/freeze_forced.json)。选模时未使用本轮模型在这些记录上的分数。

```bash
source env.sh
python -m error_transfer.projected means forced
python -m error_transfer.boundary_path first forced
python -m error_transfer.modal forced --crossfit
python -m error_transfer.compare_paths forced --arms modal_ordered_oof modal_unordered_oof modal_prior_oof modal_open_oof modal_no_pulse_oof native strong open
```

`first` 只拟合真实初始化的 20 帧边界响应，种子 42 的翼型独立重建与早期拟合的对应权重最大绝对差为零。强 FNO 的跨拟合只发生在离线标量校准，部署使用一个完整训练的冻结主干。其余数据、源原型和条件路径库的重建命令见前节。其他训练种子将 `--seed 7` 或 `--seed 109` 同时传给 `first`、`modal` 和评分命令。
