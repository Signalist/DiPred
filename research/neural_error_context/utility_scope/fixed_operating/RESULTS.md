# 固定工况下 DiPred 的剩余方向价值

在冻结 DiPred 的 20→20 预测中，原实测源的主干提供了可利用的历史外方向。普通学习型组合已经获得其中相当大的一部分。在同一个普通岭组合之后，拆开窗均与帧间动态的两个新系数只带来约 **0.02%** 整窗 MSE 改善。现有证据将瓶颈收窄到新增方向，而非只缺一个更灵活的系数网络。[实验登记](PROTOCOL.md) · [强组合之后的对照](RIDGE_RESULTS.md)

## 同窗方向与公平比较

用同一个纯历史空间重训作为中心，分别扣除五个历史预测方向后，比较实际 Native、等秩历史神经过渡方向和空间移位方向。源验证用 63 个原始文件、372 个窗口。数值两种采样间隔分别保留，共 11 个域–采样单元。新读出额外剔除和验证同时出现的同域参数组，共移除 196 个训练窗口，剩 2,003 个。冻结上游仍沿用已记录的训练史，参数组剔除约束本轮新拟合。各神经读出含 1,633 个可训练参数，同样采样 24 窗口、训练 900 步。第 0 步精确复现冻结中心，第 2 个优化步骤首层获得非零梯度。[源窗口](training_scope.csv.gz) · [训练与权重身份](fit_identity.json)

| 方法 | 相对纯历史空间重训的整窗改善 | 相对同窗普通岭的整窗改善 |
|---|---:|---:|
| 有符号接口对齐 | +1.26% | −4.55% |
| 无符号接口对齐 | +2.09% | −3.68% |
| 仅活动与方向能量 | +0.95% | −4.89% |
| 等容量纯历史方向 | +0.40% | −5.47% |
| 源训练集固定主干系数 | +3.02% | −2.69% |

分数按原始文件等权、域和采样间隔的风险比取几何平均。较好的无符号组相对原实测纯历史中心改善 21.82%，仍比原实测的 Native 高 2.55%、SimpleRes 高 3.73%、强直接高 4.20%、普通岭高 7.48%。其相对纯历史中心的整窗去均动态改善为 2.12%，固定系数为 2.74%，普通岭为 5.09%。强历史参照、经验逆误差、FFORMA6、普通岭和凸组合均在完全匹配的窗口上保留。持久性、窗均、SimpleRes 和其他既有对照来自已发行的逐窗回执并按文件、成员、起点、采样间隔和逐帧索引精确连接；发布线性只在已有全覆盖的单元出现。Native、强直接和 FFORMA6 的原始逐帧结果在本轮和已发出回执中一一相同。普通岭因批处理有微小数值差，原始文件整窗相对最大 0.049%；新增分支在同一轮复算的中心上成对评分。[完整物理数值](domains.csv) · [逐文件和种子](files.csv.gz)

原实测源的 Native 历史正交方向在真实标签择优下，一个 [-1,1] 系数可改善纯历史整窗 **23.45%**，独立历史方向的相同上限为 **1.43%**。去窗均之后，动态误差的独立择优上限仍为 **20.59%**。普通数值圆柱采样倍数 1 的整窗上限为 1.83% 对 1.65%，倍数 2 为 2.03% 对 0.98%。允许分别选局部时空系数后，Native 在 11 个单元全部超过这条历史方向，剪切仍被空间移位对照超过。这些上限仅针对被检验的分量和系数范围。对照无法证明任意历史模型都学不到这一方向。[真值方向上限](oracle_domains.csv) · [原始窗口](oracle_windows.csv.gz)

## 固定几何、时间间隔和观测活动

不访问未来误差时，先用观测运动和 Native 残余方向能量选取同一原始文件和采样间隔内高、低符号一致性的窗口，要求预测区间不重叠，最近活动量最大比为 1.35。实际配成 122 对、244 窗口。原实测源的高对齐相对低对齐，整窗方向上限高 2.22 个百分点，文件区间 −4.79 到 +11.32 个百分点；再要求方向能量比不超过 1.35 后，变成 −1.31 个百分点。受控圆柱两个采样间隔分别为 −1.51 和 −1.04 个百分点。普通岭对高低对齐的变化也有反号。这些结果不支持把符号一致性作为跨条件的预测指示量。[配对名单](legal_pair_ids.csv) · [配对差与文件区间](conditional_summary.csv)

受控数值圆柱的 48 个窗口覆盖三个留出 Reynolds 数、六个原始文件和两个已发行时间间隔 0.02/0.04 秒。频率为发布元数据中的外部振动频率。两个 Re=1781 条件下，同一训练域固定系数在 0.02 秒对纯历史恶化约 51%–55%，在 0.04 秒改善约 2%。上下两种频率方向一致，说明对这两组文件来说时距的差异比频率分组更显著。没有对这六个文件单独拟合系数。近静止剪切子集的历史误差极小，归一化百分比对分母敏感，整窗绝对误差与不利配对全部保留。[受控条件绝对值](controlled_conditions.csv) · [配对物理量](conditional_pairs.csv) · [发布方的控制频率和原始采样说明](https://realpdebench.github.io/datasets/controlled-cylinder/)

独立推理在真实原实测观测上从头运行，含主干模型调用一次、四次去噪，纯历史模型零次。相对原缓存的物理速度最大差分别为 6.72×10⁻⁶ 和 1.20×10⁻⁵；单窗 A100 中位数分别为 117 和 85 ms。两套原始输出使用完整 20 帧。保留零输出检查、训练梯度、增量能量、首帧/前五帧/末五帧、lag1/lag4 以及实际重建后的波动相关。旧外部队列保持原角色，只有源验证用于以上判断。[推理核对](issue_audit.csv) · [波动指标](issued_domains.csv)

[原实测完整 20 帧 MSE](figures/source_selection_source_stride1_mse.png) · [原实测相对 Native 修正率](figures/source_selection_source_stride1_correction.png) · [全部 5:2 图](figures/) · [逐帧原始数据](physical_leads.csv.gz)

## 复现

```bash
source ../shadow_operator/env.sh
export PYTHONPATH="$PWD:$PWD/..:$PYTHONPATH" OPENBLAS_NUM_THREADS=1
python operating_data.py source_selection sim_validation valid fit sim_fit train
python fit_operating.py
python score_operating.py
python audit_fixed_operating.py
python ridge_boundary.py
python audit_ridge_boundary.py
python verify_fields.py
python plot_operating.py
python issue_fixed_operating.py observed_20.npy predicted_20.npy
python issue_ridge_boundary.py observed_20.npy ridge_prediction_20.npy
```

输入物理速度形状为 `[2,20,32,64]` 或 `[N,2,20,32,64]`。复用版本化冻结缓存。局部上限脚本第一次因张量维度不符在计分前退出，修正后从首个角色重跑。首次独立回放容差比既有单窗与批次差异还小，核查原始预测差和绝对物理误差后重跑；始终保留真实四次与零次调用断言。[首次局部运行](extract_local_shape_rejected.log) · [首次回放](issue_replay_rejected.log) · [旧基线批次差异](score_control_tolerance_rejected.log)
