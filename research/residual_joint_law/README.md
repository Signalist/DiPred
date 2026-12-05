# 冻结 DiPred 的空间差分修正与联合区域风险

[研究结论](RESULTS.md) · [预登记](DESIGN.md) · [研究地图与 p95 追溯](EXPLORATION_LOG.md) · [下一实验](NEXT.md) · [推理入口](predict_residual_law.py)

## 数据与发布协议

20 帧物理速度 X，形状 [N,2,20,32,64]。冻结原始 DiPred、通道归一化和原生 99/66/33/0 四步。主协议起始噪声为零，一个样本一次主干轨迹。其输出为 b；冻结的强直接头从同次原生内部特征生成 v。点候选从合法的 X、b、v 生成增量 d，预测 v+d。概率候选把原始残差 y−b 建模为均值 v−b 加上随机剩余误差；其点预测取 v。训练/评估分别把真实未来用于拟合/事后计分。在线推理函数只接收 X，窗口内和跨窗均无真值揭示。

主数据沿用 full-field-context 的分割。31 条拟合文件共 899 窗，源验证 15 条 60 窗，旧开发及历史各 12 条 48 窗。选步只用指定源验证。估计、评分均按原始文件等权，重复起点及种子在同一文件内处理。95% 配对区间为固定选择下 5,000 次文件重采样，三个评估组均有使用史。冻结基础模型和幅值头共用历史拟合文件，后续的三次删文件重新估计只检验二阶段稳定性。[真实输入散列和起点](../reference_error_states/inputs.json) · [原始缓存、特征身份与分割](../residual_state_20x20/results/cache.json) · [部署与权重核验](verification.json)

## 模型与公平对照

- 点修正各臂共用 3×3 卷积与逐点输出，使用两个分量的四个历史时刻、参考预测相对历史均值、直接修正、参考相邻增量与提前量。首帧增量用末观测。空间差分为网络输出减去相同输出的复制边界 3×3 平均。两个模型均为 3314 个训练参数，零增量初始化，保持相同原始信息、样本、更新数与训练目标。AdamW 学习率 0.001、默认衰减 0.01、梯度范数上限 2，每步 8 窗，共 1500 步，每 75 步含零步按源验证全窗物理 MSE 选步。每个种子的两臂抽样顺序相同，种子 42、7、109。完整逐更新日志和训练权重随分支发布。两次确认训练每臂约 3–8 秒（缓存已载入，包含同任务并发时段）。正交 DCT 分带、有符号内积与去时间均值后的误差用于诊断；预报评分遵守原格点、原时刻。
- 概率路线复用上一研究的局部 |e| 网络（训练预算 1800 步）。下限 0.0002 后按拟合文件等权的 E[(e/s)²] 开方为每通道/提前量重新标定。独立、可分离、联合均使用这一张相同的逐点尺度图。分别积累标准化误差的二阶矩阵，按对角标准化，每个估计因子 5% 收缩到单位阵。可分离模型用分量、时间、纵坐标、横坐标四因子。联合模型用 64×64 分量–纵坐标矩阵和 1280×1280 时间–横坐标矩阵，仍是两块之间的可分离近似。因素由训练窗估计，个案条件化来自尺度和原直接头。抽样对新高斯白噪声作 Cholesky 变换后按格点乘尺度。没有存储真实误差场供部署检索。
- 固定区域标量模型把区域内逐点尺度的 RMS 乘以训练系数约 0.465，通过拟合期间的区域标准化二阶矩一次求得。同步程度与幅度两臂在其上研究条件尺度，各拟合截距与两个斜率，原文件等权的高斯负对数似然，每个斜率的平方惩罚系数为 0.05。预测只读取 X 与 v 的区域特征。区域上下界指未来平均速度，置信水平由名义分位指定。所有这些预测使用训练数据监督，没有蒸馏。
- 原生零噪声用同一份 b。原生随机对照另行运行原版正噪声 DDIM 参数与四次相同步长，以独立噪声同时发出 1、4、8、32 成员。原生成员使用各自的主干调用，未进入主协议的均值或协方差估计。全部集合固定用成员均值或全体成员计算经验分布评分。经验 CRPS 为含自配对的经验分布 CRPS；随成员数变化，故同时报告解析、等成员和接近等延迟比较。
- 三种协方差各需一次矩估计，没有迭代梯度训练。额外三次按文件删约三分之一重拟合；区域回归用固定 L-BFGS 求解。对于未裁去的完整协方差，保存的是各轴/轴对矩阵，全部参数共约 6.3 MiB。每次部署一遍主干、一次直接头，点候选额外一次点网络，概率候选额外一次尺度网络，多个成员共同使用该次输出。所有采样都是残差抽样，不更新冻结主干、不用仿真未来指导。
- A100-SXM4-80GB 单窗 GPU 预热 4 次、同步 30 次取中位，模型已载入，不计磁盘 I/O。强直接 7.63 ms、差分 8.27 ms、区域标量 8.07 ms。可分离和联合模型的解析发布分别 8.19、8.16 ms；联合模型发出 32 个完整物理场成员 8.37 ms。原生随机 1/4/8/32 条轨迹分别 6.10/7.78/11.31/23.17 ms，使用批量并行。时钟差异约零点几毫秒不宜解释成固定加速比。[耗时、CLI 往返与协方差抽样检查](verification.json)

## 重放

完整 checkout 中使用以下命令。独立推理需要发布的主干及直接头、上一版本风险头和本目录权重，只读取观测。训练和评分需使用同版本上游真实流场和缓存；生成步骤在[数据准备](../reference_error_states/README.md)。稀疏 checkout 可使用同版 Corrector-no-gt 外部源码目录与 env.sh。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
cd "$repo_root/research/residual_joint_law"
export PYTHONPATH="$PWD/../full_field_context:$PWD/../reference_error_states:$PWD/../local_wave_crossings:$PWD/../signed_error_dynamics:$PWD/../local_error_source:$PWD/../observed_wake_modes:$PWD/../residual_state_20x20:$repo_root/Corrector-no-gt:$PYTHONPATH"
python point.py
python fit_law.py
python scoring.py
python native_control.py
python region.py
python spectral.py
python point.py --seed 7
python point.py --seed 109
python summarize.py
python point_confirmation.py
python verify.py
python check_delivery.py
python predict_residual_law.py observed.npy forecast.npz --arm separable --members 32
```

入口接受单条或批量观测，输出保留批维。--arm difference --model-seed 7 可复现另一个点预测种子；--arm regional_scalar 直接给区域均值、标准差、q05、q95；--arm joint 可生成多个整场速度成员，--seed 只设置新噪声种子。真实源验证、旧开发和历史的首批四个窗均已从观测重新计算，对照区域 CRPS 与点 MSE。原缓存用批量四窗生成，改成单窗推理可出现约 6.6×10⁻⁶ 的最大速度浮点差；相同单窗命令行输出逐元素相同。[各臂独立重放](release_replay.csv)

原始文件按后缀区分。point*.csv.gz 中的原始逐帧各尺度项报告 E[e²]、E[d²]、E[ed]、2E[ed]−E[d²]，full_centered_mse 为整场去时间窗均的误差，跨频带重复该列，汇总时只取一次。gaussian_windows、native_windows、member_windows 和 region_windows 是逐文件/起点的概率评分。structure_windows 保存均方谱能量及未中心化相关，独立评估时间、空间和跨分量。case.npz 的样本与误差均以 v 为参考。
