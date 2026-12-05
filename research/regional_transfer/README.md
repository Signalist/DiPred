# 固定 DiPred 的多区域风险与点修正

[研究报告](RESULTS.md) · [所有已登记任务](TASKS.md) · [预登记](protocol.json) · [数据使用史](results/file-use.csv) · [权重与发布核验](results/provenance.json)

每次只读取真实历史 H（u/v 各 20 帧），从冻结 DiPred 的零初噪声四步轨迹得到 b，在同次主干的内部特征上运行冻结直接头得 v。R=Y−b，E=Y−v。点修正发布 v+d；概率模型以 v+m 为解析均值，以逐点标准差 s 和共享相关矩阵 K 定义剩余场。预测器不接收未来或 Re，跨窗没有适应。增加成员只改变分布的数值近似；正式点预测始终取解析均值。

## 数据、研究历史及拟合权限

沿用父提交 `3a26fa7b40dd250e32920b6a90ae5fed27d60062`。原拟合文件 31 条、7 个 Re、899 窗。源验证 15 条/3 个 Re/60 窗，旧开发 12/3/48，历史 12/3/48。四组原始发布均核验 SHA-256。额外选取原联合研究从未使用过的两个完整 Re，共 10 条、40 窗。其文件名、SHA 与几何在评分前登记。各外层文件四个起点等权。真实速度单位沿用文件，未指定 SI 标定。时间间隔 0.02，原场 64×128 下采样为 32×64；仅按数组几何称左中右。核验了当前实测目录的全部文件名、已登记重复、各区域有限值及空间变化。[数据清单](results/inventory.json) · [新增发布回执](results/additional-issues.csv) · [网格核对](results/geometry.csv) · [区域支持](results/supports.csv)

- 主干梯度训练使用原始 47 条训练文件的前 200 帧，包括本研究的原 fit 与 source_selection。新增两个工况属于该主干原 calibration 分组，之前在其他 DiPred 研究中用过；它们提供本研究之外的查询迁移证据。没有新增采集的完全独立实测数据。
- 冻结正式 SimpleRes、强直接头和旧幅值头在原 31 条上拟合，曾使用原源验证选检查点。新中心/尺度在其中 23 条、5 个整 Re 上拟合。另 8 条、2 个整 Re（11420、24204）只供新两阶段模型估尺度与相关。训练内对照使用同一对中心/尺度头，仅在其梯度拟合文件重估标定。校准组的上游冻结点预测有训练使用史，因此证据限于二阶段校准。原源验证只做新策略选择，旧开发、历史及追加工况只做冻结后评分。点修正研究保持原 31 条拟合和全源验证。各环节的逐文件布尔值可查。[归属表](results/file-use.csv)
- 三个 8×8 区域和早、晚各五帧构成六个等权 u 任务；同样报告 v。两项对比分别为右晚减左晚、中晚减中早。新查询使用平移后的 8×8 晚段与 4×16 早段，各有 320 个同权格点时刻。[配置](protocol.json)

## 概率模型与识别对照

独立、四轴可分离和双因子模型严格共用每窗点中心与标准差图。四轴模型使用分量、提前量、行、列四个相关；双因子使用分量×行（64）和提前量×列（1280）。父版本将各因子向单位阵缩 5%。匹配对照先恢复未缩因子，最终场相关统一为 0.95K+0.05I，保留单位对角且正定。完整场采样用独立白噪声混合实现；稠密 81920 方阵无需实例化。解析投影使用 wᵀΣw，差值包含 −2cov。另以最多 640×640 的显式子矩阵核对每个登记查询，覆盖两通道、两种结构和两种收缩方式。[因子谱](results/factor-spectra.csv) · [显式核验](results/dense-projection-check.csv)

区域直接参照使用区域逐点尺度的 RMS 作条件偏移量。P4 仅拟合一个共享比例（每通道独立）。P5 为六个任务分别拟合，P6 使用相同六个尺度及其校准文件标准化剩余误差的 6×6 二阶矩，相关最终向单位阵缩 5%。因此 P5、P6 的六个单量 CRPS 必须相同，区分它们的信息在有符号差值中。P4、P5 用跨任务零相关作显式差值基线。双通道各有自己的直接模型，主任务不要求联合 u/v。六次留一任务的共享模型仅从其他五个任务拟合每通道系数；新增两种几何直接使用六任务的共享比例。场模型的训练曾见过区域格点标签，这些是**未专项拟合的查询**。

重新拟合的逐点尺度使用原 Lwide 结构、绝对误差监督，种子 42、1800 次更新，固定末步，标准差下限 0.0002。条件中心按通道与提前量用岭拟合单位化的常数、基底、末观测、自末观测变化、原直接修正和相邻提前量增量。解析解每文件等权，岭强度 0.01。M0 为原中心。固定宽度平移仅测位置贡献，同时报告在新剩余误差上重估因子的 M1。M2 用同一中心、同一尺度头分别只换对角标定、只换相关及同时更换。最后根据源验证锁定是否加中心及使用哪组尺度标定，所有 M3 结构使用相同锁；M3 因子及直接六维模型均在 8 条校准轨迹上，使用修正后的剩余误差估计。Gaussian 均值偏差仍可能进入剩余误差二阶矩，实测相关、候选模型条件相关和抽样相关各有定义。[源选择](results/lock.json)

概率原始表的每行是一条真实起点、通道、区域或对比、方法和成员数。包含真实量、预测中心、标准差、q05/q50/q95、两个尾部、中央覆盖、宽度、3 个 pinball 及 CRPS。Gaussian 使用解析定义。有限成员采用包含自配对的经验分布 CRPS 和线性插值样本分位；4、32、128 成员来自同次上限 128 的前缀。原生集合用父实验的 DDIM 噪声种子，4 与 32 成员评分逐窗对齐旧中央任务。跨区域的主指标先在文件内平均六项和各窗口，之后文件等权。95% 区间采用相同轨迹配对重抽 5000 次；同一 Re 内文件也可能相关。[固定区间与胜出文件数](results/paired.csv.gz)

## 点预测

同一种 3314 参数的局部网络在充分训练的 `simple_fit_42_best.pt` 与强直接 `direct_long_42_best.pt` 上输出修正。每个基底有完全相同输入、容量及更新预算的自由输出臂。差分臂对输出减去复制边界 3×3 局部平均。数据抽样、AdamW、1500 步、75 步验证间隔和含零步选点沿用父实验，种子 42。强直接两臂复用已发布权重并重新评分。早期输入缓存的 `simple` 字段对应另一读出，因此从正式 SimpleRes 权重和同次 b 重算；三个旧队列的最终基底逐窗 MSE 已与指定版本核对。保留逐提前量、窗均值/动态与五个正交 DCT 频带的方向项、功率和净收益。[点权重选择](results/point-gate.json) · [逐帧](results/point-windows.csv.gz) · [逐频带](results/point-bands.csv.gz)

## 复现

在本分支仓库根目录执行。依赖 CUDA PyTorch、NumPy、SciPy、pandas、h5py、matplotlib。完整 checkout 使用自带 Corrector-no-gt；稀疏 checkout 可以把 DIPRED_CORRECTOR_ROOT 和 DIPRED_SOURCE_ROOT 指向同版可用路径。DIPRED_DATA_ROOT 指向含真实 HDF5 的目录。父实验的两个缓存可按 [reference_error_states](../reference_error_states/README.md) 和 [residual_state_20x20](../residual_state_20x20/README.md) 恢复；默认 /tmp/dipred-reference-error-states 与 /tmp/dipred-residual-state-20x20。DIPRED_REGION_CACHE 可指定附加队列派生缓存位置。

```bash
source research/regional_transfer/env.sh
p=research/regional_transfer
python "$p/data.py"
python "$p/fit.py"
python "$p/evaluate.py" source
python "$p/evaluate.py" outer
python "$p/point_screen.py"
python "$p/members.py"
python "$p/summary.py"
python "$p/bias.py"
python "$p/structure.py"
python "$p/tables.py"
python "$p/audit.py"
python "$p/final_checks.py"
python "$p/publish.py" observed.npy forecast.npz --arm separable --members 32
```

`publish.py` 只接受真实历史，可输出解析点预测和已登记查询分位；整场模型可额外生成完整物理速度场。六维直接模型只定义登记的六个均值和两个差值，其两个额外几何的标准差记为缺失。发布数值、父版本逐窗结果、GPU 实测成本、配置与模型文件指纹见[最终审计](results/provenance.json)和[成本](results/costs.json)。
