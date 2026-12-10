# 单轨迹 DiPred 查询与空间修正方向

冻结原始 DiPred，观测过去 20 帧，输出未来 20 帧物理速度。实验确认一条可从单次 DiPred 输出取得的空间方向能改善实测开发集上的神经修正。收益随工况变化。固定纯历史中心时，三种子整窗物理 MSE 相对同输入同容量的历史方向头下降 **10.06%**，数值圆柱则升高 **1.68%**。该版本在实测上比普通学习型组合高 **19.65%**，比 SimpleRes 高 **15.31%**。12 条新确认文件继续封存。

## 严格去掉主干的对照

以独立的冻结历史 H+ 和历史状态头生成共同中心，两个局部切向、观测内回测、物理尺度和训练抽样也固定。历史版用旧 H 给查询分支供特征，单轨迹版用当前 DiPred 预测。两者均有 21,650 个可训练参数，每个头 900 次更新。四个缺口两侧分别为 2087 个拟合窗和同样的 356 个选模窗，每对的两个数值查询文件均排除在新头拟合与选模之外。旧中心的全查询及屏蔽查询另做对照，后者仍运行一次 DiPred。冷启动输出与相应冻结中心一致。

| 原始文件队列 | 训练工况 | 仅替换查询的配对 MSE 改善 | 文件自举 95% 区间 | 原始文件 |
| --- | --- | ---: | ---: | ---: |
| 实测源 | 保留相近工况 | 0.57% | 0.47% 至 0.64% | 15 |
| 实测源 | 等量移除相近工况 | 0.59% | 0.47% 至 0.68% | 15 |
| 数值圆柱 | 保留相近工况 | −0.28% | −0.50% 至 −0.17% | 8 |
| 数值圆柱 | 等量移除相近工况 | 0.11% | −0.27% 至 0.38% | 8 |

四折共享的实测结果按 15 个原始文件汇总。数值同权重替换查询会退化 1.10% 至 1.79%，而历史查询独立重训后恢复了这一差值。相近工况保留时，零主干历史版相对自身中心降低数值 MSE 7.92%，等量排除时误差高 0.20%。该对照区分查询依赖、重训后的主干净价值及工况覆盖。旧全查询在相同纯历史中心之外使用了不同的上游预报，整条管线的差距同时包含中心效应。原始参数、三种子逐文件及早末段见 [查询配对表](query_seed_pairs.csv) 和 [主轨迹屏幕](screen/physical_leads.csv.gz)、[两种子复核](repeat/physical_leads.csv.gz)。

## 同查询与同容量下的第三方向

第三方向由纯历史中心的空间曲率或相对该中心的 DiPred 偏离构造。先从方向上投影移除已有历史库和两条切向的张成分量。两者都保留二条共享切向并增加一个有界有符号系数，每个模型 21,819 个可训练参数。主比较的两臂都读取同一次 DiPred 查询及相同历史 context，区别是第三条可执行方向及其自身的投影坐标。第三方向退化时各自按数值秩独立归零。完全纯历史版使用历史曲率和历史查询。全部头用固定尺度加权的完整物理 MSE，从零增量开始，保留训练首步后的非零状态梯度。全池拟合 2199 个窗并在 372 个开发窗选择权重。额外用最高两条圆柱文件做两套独立的新头拟合与选模，避免该组测试标签进入对应头的选择。

| 范围 | 第三条 DiPred 方向对比同查询历史方向 | 动态 MSE 改善 | 一帧增量改善 | 末五帧改善 |
| --- | ---: | ---: | ---: | ---: |
| 15 条实测开发文件 | **10.06%** | 11.74% | 6.42% | 9.24% |
| 8 条数值圆柱开发文件 | **−1.68%** | −0.33% | 0.18% | −1.82% |
| 全部 63 条开发文件，分层汇总 | **−0.30%** | 0.62% | −0.27% | −0.56% |

实测三种子整窗分别下降 10.06%、10.37%、9.74%，文件配对区间为 7.84% 至 11.40%。窗均场及去窗均动态分别改善 6.97% 和 11.74%，一帧和四帧增量分别改善 6.42% 和 11.05%。首帧只有 0.50%，区间跨零。波动能量相对历史方向增加 21.74%，相关保留在原始表中。实测物理 MSE 约为 (1.49\times10^{-4})，同查询历史方向约为 (1.65\times10^{-4})，普通组合为 (1.24\times10^{-4})。相对冻结纯历史中心改善 12.33%，相对强 H 改善 11.81%，相对经验加权改善 40.55%。相对 Native、SimpleRes、强直接分别退化 14.00%、15.31%、15.83%。数值圆柱上优于整窗强直接基线和普通组合，但与同中心的历史方向相比慢快合计退化。高工况的两条留出文件中，覆盖相近工况时退化 3.71%，成组阻断时退化 2.92%，阻断组慢倍率的末五帧退化 7.76%。这两条文件只能提供失败实例。详见 [三种子逐文件统计](action_seed_pairs.csv)、[首轮档案](learned_action/scores.json) 和 [复核档案](learned_action_repeat/scores.json)。

先做了共同活跃区等秩的真值辅助诊断。原始纯历史中心下，相对第三条历史方向，第三条 DiPred 方向的可达下限在实测降低 12.78%，在数值圆柱降低 2.45%。随后固定各自已学习的前两个系数，实测上删除第三系数使 10.37% 的学习增益缩为 0.30%。把前两个系数固定为同查询历史头的输出并用真值仅拟合第三系数，DiPred 方向在实测改善 12.43%、数值圆柱仍有 2.87% 的可达优势。实际数值部署退化与这个正杠杆并存。数值圆柱上 DiPred 第三系数与其可行最优符号的一致率为 62.97%，低于历史第三系数的 75.61%。真值诊断定位了读出误差和可用几何上限，所有未来真值均隔离于诊断与训练监督。 [等秩诊断](action_space/paired.csv)和[固定前两系数的分解](learned_action/third_isolation_summary.csv)

## 普通组合中心的后续验证

实测最强普通学习型组合固定为共同中心，再生成同样二条共享方向与第三方向。用未来真值仅在离线拟合系数时，相对同秩历史第三方向，DiPred 第三方向在实测和数值圆柱分别再减少 **3.36%** 和 **5.61%** 的 MSE。相对未修正的组合的可达改善分别为 25.54% 和 27.00%。这个诊断说明强中心上仍有几何余量。 [完整可达比较](strong_base_bridge/paired.csv)

按预登记训练了两个 900 更新、相同信息与容量的神经头。固定组合中心的实测误差仍优于新头 0.41%，同查询历史方向也略优 0.22%。数值圆柱新头比自身组合中心低 12.02%，比同查询历史方向低 1.15%，仍比已登记的强历史预测器高 75.82%。全部 63 条文件的分层结果相对同查询历史头为 −0.04%。在强实测中心上，离线的方向余量未变成可部署收益。在数值圆柱上，改善普通组合未跨过强历史参照。两者均限制晋级。 [真实预测配对](strong_base_learning/paired.csv)和[完整物理逐帧](strong_base_learning/physical_leads.csv.gz)

## 可复核记录

- 主结果按原始文件和采样倍率先汇总，再对配对风险作分层比较。置信范围在各数据源内按原始文件自举，种子平均后计算。旧实测源已用于校验与选模，全部为开发证据。冻结上游中心也带有之前的开发暴露。两个采样倍率各自保留，公共物理时刻另存于查询对照表。
- [实测二十帧 MSE](learned_action_repeat/pooled_source_rate1_mse.png)、[相对 Native 的修正率](learned_action_repeat/pooled_source_rate1_correction.png)、[数值圆柱快倍率 MSE](learned_action_repeat/pooled_numerical_cylinder_rate1_mse.png)及[相对 Native 的修正率](learned_action_repeat/pooled_numerical_cylinder_rate1_correction.png)均使用全部真实逐帧值，图幅 5:2。物理量级、去均、窗均、lag1、lag4、波动能量和相关均可从训练和评分 CSV 查得。
- 两轴的真历史管线在入口禁止 DiPred 构造和前向时同缓存逐值一致。三轴同样核验。单轨迹臂在每样本恰有四次原生去噪，使用同一原生预测做特征，缓存训练无新增主干调用。八个真实数值窗上，在线与缓存最大绝对偏差低于 (3.3\times10^{-4})。单窗口延时见[查询审计](issue_audit.csv)、[方向审计](learned_action/issue_audit.csv)及[强中心审计](strong_base_learning/issue_audit.csv)，GPU 为 A100，计时为预热后中位数。缓存、样本抽样、权重哈希、匹配的 900 次优化和分支梯度有独立回执。
- 该读出使用因果前缀注意力，每步保留当前帧特征的直接路径。当前证据定位在可执行的有符号空间方向，尚需独立证明递推状态和跨条件泛化。没有把任何旧系统输出作为监督标签。

```bash
source history_env.sh
python fit_history.py --output screen
python score_history.py --output screen
python fit_history.py --output repeat --seeds 7 109 --arms history_query native_query
python score_history.py --output repeat
python summarize_history.py
python action_space.py
python learn_action.py
python score_action.py
python learn_action.py --output learned_action_repeat --scopes all --seeds 7 109
python score_action.py --output learned_action_repeat
python summarize_action.py
python isolate_action.py
python audit_history.py
python audit_action.py
python strong_base_bridge.py
python learn_strong_bridge.py
python audit_strong_bridge.py
python verify_history.py
python issue_true_history.py screen/gap3_near/history_query_42 observed.npy forecast.npy
python issue_action.py learned_action/all_42 native3 observed.npy forecast.npy
python issue_strong_bridge.py native3 observed.npy forecast.npy
```

独立入口的输入支持 `[2,20,32,64]` 或批量形式，单位沿用冻结主干的数据协议。发布内容包含首种子导入冲突日志及其修复后的审计，避免把执行故障归为预测失败。
