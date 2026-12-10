# 在强等权场值上学习实测残差

新增 15 条开发原件、60 个训练窗口后，在完全相同的等权预报底座上训练直接、分歧方向内、分歧方向外和无符号方向外四组等容量神经头。三种子复核未得到可以跨实测面板并迁移到旧 Poitiers 的神经增益。严格按来源组留出估计的岭回归两段缩放，是当前更强的小样本参照。它修复了大部分首帧过度修正，在原实测面板有约 2.20% 整窗改善，扩展面板收益仍不确定，旧 Poitiers 仍未超过固定等权。

## 源原件和冻结预测

15 条原件有旧开发使用史，均不在支撑等权预报的两套最终修正头的拟合清单内。每条取原来两个预登记观察末端，每个末端按 0.02 和 0.04 秒两档形成 20→20 窗口。两套神经预测和对应强等权场在读取训练未来速度前写入并绑定哈希。观察及随后训练标签与既有数值、实测开发档案的 60,307 个完整帧和现有格点局部块比较，均无拒绝。该核验限于现有投影、格点和已知训练档案。上游预训练范围没有由这项检查证明独立。四折固定排除对应 Reynolds 组，允许的拟合窗口依次为 56、48、40、36。没有打开独立确认。 [观察排重](source/observed_disjoint.json) · [实际发行](source/issue.json) · [标签排重](source/target_disjoint.json)

新增发报只针对这 60 个训练窗口，与两支预测器共用每窗 [99,66,33,0] 四次原生去噪，共 240 次。旧评估及 Poitiers 全部走已经发行的缓存，没有增发。实际头的同窗固定等权点分数与上一阶段缓存逐帧相符。 [冻结场缓存回执](source/predictions.json) · [正式协议](PROTOCOL.md) · [最终核验](verification.json)

## 同容量网络及简单学习参照

四组均为 5,424 参数、完全同样本阶梯和 20 帧真实速度损失。沿向量组把学习到的修正投到两套预报差上；方向外组逐提前量去掉这条全场分量。无符号组只改变已有观测内的回测符号。直接组保留同一输入但无投影。零增量初始化、梯度、晚发报输入的因果前缀和真实场上的投影数值检查均通过。先验主评价为第 144 次更新，48 与 432 次仍保留。三种子共 48 个真实拟合、20,736 次优化更新。 [模型数值核验](model_audit.json) · [原实测配对](scores/repeat/measured_original/paired.csv) · [扩展实测配对](scores/repeat/measured_expanded/paired.csv)

下表以固定等权的 20 帧物理 MSE（原面板 0.0011914，扩展面板 0.0014209 m²/s²）为分母。正值表示降低错误。所有行均汇总三个种子的原件风险。

| 方法 | 原实测面板 | 扩展实测面板 | 旧 Poitiers 掩码 |
| --- | ---: | ---: | ---: |
| 直接神经修正 | +2.21% | −1.36% | −3.72% |
| 方向内神经修正 | +1.43% | −0.96% | −0.36% |
| 有符号方向外神经修正 | +0.97% | −0.81% | −3.63% |
| 无符号方向外神经修正 | +0.98% | −0.65% | −3.33% |
| 同输入岭回归 | +2.18% | +0.73% | −1.47% |
| 两段缩放岭回归 | +2.20% | +1.09% | −0.29% |

直接头原面板的组配对区间为 [−1.44%, 3.18%]。有符号方向外组相对同输入直接组多错 1.27% [−2.11%, −0.64%]，相对无符号方向外只差约 0.02%。扩展面板同类差值无稳定优势。长训未补足，种子 42 的方向外头在第 432 次更新时扩展面板多错 2.91%，主评价时多错 0.23%。掩码 Poitiers 上四个神经头都未超过固定等权点。 [旧设施配对](poitiers/paired.csv) · [实际动作对齐与能量](scores/repeat/measured_original/action_terms.csv)

岭回归用同一物理字段及观测内回测作为输入，在来源原件内分组留出选择惩罚。原面板收益 [0.87%, 2.44%]，扩展面板 [−2.66%, 2.99%]。同样本同惩罚，无符号岭回归的两个整窗降幅为 2.17% 与 0.80%。原与扩展面板中，有符号岭的方向外分量都产生约 0.8 个百分点的净改善，原面板尚有约 1.36 个百分点来自方向内分量。这一分解不支持神经方向外头的独立胜利，也没有证实回测符号的额外价值。对 Poitiers 完整预测场做相同投影，再用登记的逐帧有效测速掩码评价，只有方向内分量时多错 0.17%，只有方向外分量时多错 1.29%。方向外场的跨设施符号与适用区域仍是阻点。 [岭回归对照](matched_ridge/scores/repeat/measured_original/paired.csv) · [方向内外贡献](ridge_signature/scores/measured_original/utility.csv) · [旧设施方向对照](poitiers_action/paired.csv)

## 早期幅值校准

未缩放岭回归的首帧相对固定等权多错 8.94% 和 13.77%。来源内双层组留出形成每条原件的完全组外残差，再用这些真实速度监督估计并锁定最简缩放系数。两段缩放的前五帧系数介于 0 和 0.29，后十五帧介于 0.63 和 1.00。保持原场的时间顺序和方向后，两个旧实测面板的首帧代价缩小至 0.61% 与 0.82%，整窗降幅变为 2.20% [1.23%, 2.54%] 与 1.09% [−1.34%, 2.71%]。旧 Poitiers 仍多错 0.29%，对比固定等权的区间为 [−1.13%, 1.34%]。按真实未来单独为各提前量选缩放的离线上界只有 2.92% 与 2.71%。改幅可以解释很大部分首帧退化，跨设施方向退化还需要别的机制。 [组外缩放与上界](scale_diagnostic/scores/measured_original/paired.csv) · [扩展面板诊断](scale_diagnostic/scores/measured_expanded/paired.csv)

## 复现与阶段决策

保留原固定等权为跨设施实际参照，并新增同输入岭和固定源组缩放为简单学习参照。方向外神经候选不晋级独立确认。下一个可证伪问题是相同的外向量在同场改善、跨设施退化时，合法过去中是否有可迁移的方向条件。控制必须匹配单纯改幅及无符号观测，核对真实可观测的时钟与测量支撑。拟合或评分程序先后修复了本地缓存行对象的安全加载、回执字段命名与评分局部参数。完成的共享发报没有重新运行。 [实测 20 帧 MSE](figures/measured_original_rate1_mse.png) · [实测 20 帧相对 Native](figures/measured_original_rate1_correction.png) · [旧 Poitiers](figures/poitiers_rate2_mse.png)

    source env.sh
    (source ../mixed_piv_state/measured_archive_env.sh && python stage_refinement_fields.py observed)
    python audit_refinement_content.py observed
    (source ../mixed_piv_state/measured_archive_env.sh && python stage_refinement_fields.py issue)
    python finish_refinement_issuance.py
    (source ../mixed_piv_state/measured_archive_env.sh && python stage_refinement_fields.py target)
    python audit_refinement_content.py target
    python audit_refinement_model.py
    for seed in 42 7 109; do
      python fit_field_refinement.py --seed "$seed"
    done
    python score_field_refinement.py --seeds 42 7 109
    python ridge_field_refinement.py --mode fit --seeds 42 7 109
    python ridge_field_refinement.py --mode score --seeds 42 7 109
    python ridge_signature_check.py
    python calibrate_refinement_action.py
    (source ../mixed_piv_state/measured_archive_env.sh && python poitiers_refinement.py freeze)
    python poitiers_refinement.py predict --seeds 42 7 109 --arms direct span outside unsigned_outside matched_ridge matched_ridge_unsigned uniform_scale two_band_scale
    (source ../mixed_piv_state/measured_archive_env.sh && python poitiers_refinement.py assess)
    (source ../mixed_piv_state/measured_archive_env.sh && python poitiers_action.py)
    python plot_field_refinement.py
    python verify_refinement.py
