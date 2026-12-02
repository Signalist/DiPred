# DiPred 残差空间子空间与演化算子实验

本目录独立研究两个问题。逐帧真实主干残差的局部空间方向有多稳定？约束神经修正的方向或学习其逐帧演化，能否降低闭环发布误差？所有对比使用 `corr` 的 DiPred checkpoint，实验入口只有初始 20 帧可观察。开发集同时用于选择正则强度和评价三个正式种子。

## 复现

从 DiPred 仓库根目录执行。PyTorch/CUDA、NumPy、h5py 用于实验，pytest 用于检查。报告脚本用 NumPy，绘图另需 Matplotlib。本机的 h5py 3.11.0 位于 `OLD/REALPDE/WEN/FREE/runtime/py38`，需要时将该路径加入 `PYTHONPATH`。完整输入记录见原 [DiPred 划分](../../results/residual_dynamics/protocol.json)，实际读取片段及内容哈希写入新运行的 `provenance.json`。

```bash
export DIPRED_DATA_ROOT=/path/to/realpdebench-competition/data/train_real
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

python -m pytest -q research/structured_residual/test_protocol.py
python -u -m research.structured_residual.run smoke --out .cache/structured-residual-smoke
python -u -m research.structured_residual.run full --out .cache/structured-residual-full
python -m research.structured_residual.analysis.report \
  .cache/structured-residual-full .cache/structured-residual-report
```

`native` 只执行主干诊断，之后可在同一输出目录继续 `full`。`tune` 只执行调参，`formal` 读取同目录的正则选择文件后执行正式实验。完整训练结果以 `training.json` 原子落盘为准。重新执行会验证既有权重和输入哈希，跳过已完成的训练臂。未完成的训练臂从其共享热身权重重跑。分析默认要求三个种子全部完成，只有明确传入 `--partial` 才读取部分结果。

## 预测协议

- 原模型由 [Native](core.py) 加载，数据流使用原 [DynamicsDiffusion20](../../reliability/networks.py)。起始 `corr` 提交为 `c8db0282a5e08ce7ee6b4537cc0650fb43cb0a65`。checkpoint SHA-256 为 `834260c9838b058d3e415b1efbd3fa19f7998884a36e46d14d62b10ed3ad8cfe`。权重和归一化与原训练打包一致的历史核对见 [来源说明](../../results/residual_dynamics/README.md)。
- 沿用原主干零初噪单路径，随机数生成器种子 500000、初噪乘数 0。采样每窗调用一次，内部四次去噪，标签依次为 99、66、33、0。使用 checkpoint 的 u/v 均值、标准差与增量尺度。训练和评估均使用 float32，主干保留确定性 cuDNN 和禁用 TF32 的原设置。
- 三类 CNN 都收到初始 20 帧、本窗历史 20 帧、同一主干完整预报 20 帧。C 使用一次联合输出直接学两通道完整修正。R 的首帧由共享上下文和首帧主干预测生成，后续用本窗自产的上一修正、当前主干对和上下文递推。R 的首帧每窗重算。R_no_prev 的状态入口改读本窗相邻主干预测差分，当前和上一主干帧已在 R 和 R_no_prev 的共同输入中。其权重规模和计算图与 R 匹配，状态运算保持可训练。
- 唯一发布结果是主干加完整修正。后续历史只取实际发布结果。每个缓存刷新前使用该臂当时的冻结快照重新滚动，每个标签为真值减去该快照在实际发布历史上的主干输出。跨窗口停梯度，窗口内的 R 递推反传完整。一次缓存内模型继续更新，因此缓存属于该策略在本阶段开头的参数，而后续阶段刷新同一策略。唯一全家族共享的主干训练缓存是初始观察历史上的首窗。
- 训练损失在固定空间均匀权重下对通道使用训练集方差的倒数。训练窗口重叠时统计通道均值、标准差只计一次物理帧。模型没有模板、教师、参照未来、低秩投影或推理期平滑。

## 方法与对照

| 臂 | 架构 | 训练目标或对照 |
|---|---|---|
| Native | DiPred | 无修正 |
| C0 | 联合 CNN | 完整残差监督 |
| CT | 与 C0 相同 | 加相邻修正的原尺度平方差分 |
| CS / CM | 与 C0 相同 | 分别加子空间或可辨识模态正则 |
| R0 | 学习算子 | 完整残差监督 |
| RS / RM | 与 R0 相同 | 分别加子空间或可辨识模态正则 |
| CS_shuffle / CM_shuffle / RS_shuffle / RM_shuffle | 各自保留架构 | 重训并打乱 19 对，每帧参与次数逐个匹配，全部避开真实相邻边 |
| R0_no_prev / RS_no_prev / RM_no_prev | 与 R 参数量相同 | 重训并去掉上一修正输入 |

输入原网格 64×128，经原项目的 `::2,::2` 抽样成 32×64。每帧独立形成 32×128 的 patch 矩阵。行以 u、v 通道和 patch 内行列排序，列为每个空间 patch 的位置。对 (RR^T/n) 求特征分解得到左奇异方向。用特征值除以总能量计算谱能量分布，报告谱熵有效秩及参与率。截断谱隙及 top-k 内最小谱隙均以首特征值为尺度。RMS 小于 0.0001 或所需相对谱隙小于 0.01 的帧退出相应统计或损失。零有效配对时该批正则的值和梯度为零，完整监督仍参与训练。

子空间损失的梯度只需要 top-k 与其正交补之间的谱隙。可辨识模态使用含内部方向的特征向量微分。离散一对一分配最大化平方内积总和，梯度通过获选项的平方内积传回。结构正则只作用于 C 和 R 的**完整修正**。诊断同时计算真实残差原尺度和扣除其窗均值的版本，扣均值只用于离线测量。默认秩 4、4×4 patch，另检验秩 2 和 2×2 patch。相邻、滞后、窗边界、同起点远距随机配对、同工况另一闭环起点远距配对及同 Re 不同攻角均单列。每个精确 Re/攻角组合只有一条原始轨迹，同工况另一滚动起点仍共享原轨迹。

C 家族对同一随机种子载入逐位相同的监督热身权重与优化器状态。R 家族亦如此。移除依赖臂与 R 同初始参数及批次序列，并单独完成监督热身。各臂固定为 500 个首窗热身步骤，之后 4 次自身缓存刷新，深度为 5、10、20、20 窗，分别优化 500、500、750、750 步。学习率、批量、梯度裁剪等见 [protocol.json](protocol.json)。缓存分叉后保留各策略自身的主干输出。梯度校准在同一组训练批次上测量数据损失和正则对参数的梯度范数，将正则系数换算到预指定比例 0、0.03 或 0.12。各类正则及其打乱对照各自测量范数。训练日志记录覆盖率、梯度、修正能量、有效秩和每阶段评分。

调参用种子 313，在开发集 200 帧 MSE 比较三个比例。零比例与各自架构的监督臂共享等价运行。即使零获胜，也保留最佳正比例参加三种子的机制对照，结果同时报告含零选择和最佳正值。正式评估使用 7、42、109 三个未参与选强度的训练种子，同一开发队列。

## 评价与数据使用史

**主要指标**为原物理单位的前 200 帧 MSE。空间点及通道等权，在文件内平均两个起点，再对 12 个文件等权。相对改善以 C0 为分母。误差还按 checkpoint 的固定通道尺度标准化。分段、逐通道、逐 Re、逐攻角及逐文件结果全部保留。600 帧队列同时支持 200 和 400 帧，三个时域都使用相同的 12 条轨迹、起点 40 和 220。窗均值与去均值误差按正交分解报告，相关性定义为去窗均值内积除以两者范数乘积。跨窗误差比较发布边界处的时间增量与真实增量。边界汇总从第 21 帧开始。共同历史诊断每个种子锚定该种子的 C0 闭环历史，本窗 Native 共用一次，各臂分别输出修正。

统计先合并同文件内所有起点。种子均值先在每条轨迹内合并种子，再以原文件 ID 为单位配对重采样 5000 次，给出描述性 95% 区间及改善/恶化条数。逐种子结果同样保留。该区间反映当前开发队列内的轨迹变化，调参选择和跨工况泛化有额外不确定性。

原 DiPred 使用的轨迹级划分为 46 个训练、12 个开发、12 个历史测试。原项目还有独立用于校准的轨迹，亦有短记录和上游质量排除项。原 [主干与残差实验](../../results/residual_dynamics/README.md) 已报告历史测试分数，后续 [Corrector-no-gt 报告](../../Corrector-no-gt/REPORT.md) 也明确记载此前使用。本实验训练用原训练文件，开发用原开发文件，二者按 Re 分组隔离。代码只对这两组打开 HDF5。源协议中的测试条目只作身份与历史审核。已知的外部翼型记录亦有既往使用或工况关联，见 [外部实验日志](../../Corrector-no-gt/error_transfer/LOG.md)。当前实验没有已证实未使用且适用于同一冻结主干的确认队列，结论限于开发集探索。

## 原始证据定位

每个运行的 `native/`、`tuning/<seed>/<arm>-<ratio>/`、`formal/<seed>/<arm>-<ratio>/` 具有原始输出和元数据。`closed_loop.npz` 中 `mse`、标准化 MSE 和修正能量为起点×逐帧×通道，窗指标为起点×窗口×通道，谱统计为起点×逐帧。每行对应 `cohort.csv`。每个 trained 目录的 `model.pt` 与 `training.json` 绑定，`development_selection.json` 记录全部强度尝试。共同历史结果为 `common_history.npz`。分析脚本生成可读表和逐文件 SHA-256 清单。

可单独导出部署预测或测量完整 400 帧闭环开销。`--arm` 接收上文含训练回执与权重的目录，输入为原物理量纲 `[B,2,20,32,64]` 张量。

```bash
python -m research.structured_residual.analysis.replay predict initial.pt prediction.pt --arm /path/to/trained_arm
python -m research.structured_residual.analysis.replay bench .cache/structured-residual-full .cache/structured-residual-bench.csv
python -m research.structured_residual.analysis.plot .cache/structured-residual-report .cache/structured-residual-report
python -m research.structured_residual.analysis.data_audit .cache/structured-residual-report/data_audit.json
```

当前证据见 [研究报告](REPORT.md)。

## 均值与幅值补充对照

选择种子 313 的 R0 相对 C0 的前 200 帧 MSE 从 0.00030846 降至 0.00029205。均值误差减少 0.00001590，去均值误差仅减少 0.00000051。这个单种子分解决定了追加对照，三个正式种子的结果未参与追加决定。

[CA](analysis/amplitude.py) 使用同样的合法完整窗口和真实残差监督，学习每格点、每通道的窗均值修正及窗内共享的主干波动增益。增益由 CNN 学习，固定值和真实窗均值均未进入模型。CA、C0 和 R0 分别有 30,283、30,304 和 29,764 个参数。CA 保留相同上下文初始化、批次序列、学习率、优化和自身闭环缓存预算，输出头独立热身。该对照只做三个正式种子，不在开发集追加正则扫描。

```bash
python -u -m research.structured_residual.analysis.amplitude .cache/structured-residual-full
python -m research.structured_residual.analysis.verify_run \
  .cache/structured-residual-full .cache/structured-residual-report
```

将三种子的方向一致性、完整轨迹配对区间、后续帧和末段表现同时用于判断稳定收益。机制证据还需符合差分、打乱、重训移除依赖或均值和幅值对照的对应比较。单个领先种子或窗口不作稳定结论。

完整输出通过校验后，可按训练种子分包原始结果和权重。每个压缩包的文件内容会按运行清单逐项核验。归档不包含输入轨迹或未来真值场。

```bash
python -m research.structured_residual.analysis.release \
  .cache/structured-residual-full .cache/structured-residual-full-summary \
  research/structured_residual/results/release
```

在空目录解开每个 `*.tar.gz` 即可恢复运行目录结构。模型权重路径为 `formal/<seed>/<arm>-<ratio>/model.pt`、`tuning/313/<arm>-<ratio>/model.pt` 或 `amplitude_control/<seed>/CA-0/model.pt`。训练与评估脚本所需的 `training.json`、分来源的评估数组、训练热身及所有可用输出随对应压缩包保存。`artifact_manifest.json` 记录原始文件哈希，`release_manifest.json` 记录包与汇总表哈希。`training_evidence.csv` 提供各阶段的实际梯度校准、有效覆盖、损失和用时。`correction_geometry_summary.csv` 提供各修正器输出的配对相似度。

`paired_window_mechanisms.csv` 在原始物理轨迹层面先平均起点与对应窗口，再计算各方法相对 C0 及机制对照的带符号差值和配对区间。均值误差、波动误差、预测波动能量、相关、修正能量和跨窗边界误差各用原指标单位。首窗没有可用的前一发布边界，因此该区间不报告跨窗误差。

独立推理基准另计实际执行的 Conv2d 和 Linear 乘加次数，包含四次主干去噪器和递推修正的全部 19 步。该计数不包含归一化、激活或其他逐元素运算，钩子在耗时和峰值显存测量前移除。训练证据表另列缓存主干调用数、缓存样本窗数和优化器实际消费的样本窗数，并记录每阶段缓存与优化用时。
