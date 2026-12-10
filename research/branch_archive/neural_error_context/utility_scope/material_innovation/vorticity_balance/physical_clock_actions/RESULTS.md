# 物理时钟、动作方向与跨设施监督

固定 DiPred 一次四步发行和强逆 MSE 底座 V，本轮完成 **19,680 次**训练更新。保持相同动作方向并从合法观测学习幅值，使既有普瓦捷回放相对 V 的整窗 MSE 从高 **0.70%** 收窄到高 **0.12%**。重排真实时钟、单档监督迁移和旧设施原件留一训练也未超过 V。实际瓶颈集中在跨设施可预测的修正方向，旧设施经原掩码评分的细网格离线投影仍有约 48% 的可达空间。 [外部回放表](facility/poitiers/paired.csv) · [设施留一](score_facility/paired.csv) · [方向上限](facility_ceiling/paired.csv)

## 同一物理时刻的方向与幅值

同一原件同一观测边界，逐值核对快慢档共有过去和十个真实未来目标。交换只发生于离线审计。实测快档在共同提前量下原有动作比 V 低 2.37% MSE。保留其方向、换用慢档的动作能量，结果为 +2.40%。保留其能量、换用慢档同一物理时刻的方向，结果变为 −0.66%。实测慢档依次为 +0.22%、−0.04%、−0.37%。数值面板中，共同时刻交换方向的退化明显小于颠倒时间或直接按帧号交换，但仍弱于自身的方向。时距不同的预测即使面对相同目标，剩余误差也受各自冻结发报影响。 [共同物理目标及有符号效用](audit/common_leads.csv.gz) · [原件等权汇总](audit/common_summary.csv)

在旧普瓦捷，冻结动作的两倍真实对齐约为 V 误差的 1.96%，修正能量为 2.66%。整窗 MSE 因而上升 0.70%。按已用真值做逐窗非负标量上限，可以降低 0.91%，允许标量出现负值也只到 0.96%。前八个真实物理提前量 0.10–0.80 秒原动作表现为 −0.27%，后段为 −0.85%。两个区间都存在过修正。真值辅助量始终与发报隔离。 [原始分解及时间段](audit/poitiers_summary.csv)

## 合法时间索引与幅值学习

在三折相同批次、种子 42、480 步下，以当前窗的观察特征时间重新索引同次 DiPred 发报的特征。完整时间模型、只改提前量标签、同介质错置时钟三臂在实测相对 V 依次改善 1.66%、1.68%、1.70%。真实时间模型相对原双分支在四个数值面板额外改善 0.16%–0.40%。仅留一个采样档拟合新增单读出时，实测未训练档相对 V 仍退化 1.72%–4.25%。共同物理时刻仍退化 1.69%–4.73%。两档共用的训练时钟转移没有修复这道差距。 [时间配对](score_clock_42/paired.csv) · [留出训练时距](score_unseen/paired.csv) · [真实窗口特征时间](fits/42/window_seconds.csv.gz)

只学习动作幅度时，源实测固定 V 上的已发点改善 1.69%，带签名回测的幅值头改善 1.65%，等能量运动 1.65%，只知时间与动作能量 1.66%，源内拟合的逐提前量表 1.71%。旧普瓦捷上，实际时间下的签名回测幅值头相对 V 为 −0.12%，运动 −0.23%，能量与时间 −0.31%。源等效时间下同一签名头为 −0.53%，实际时间的旧头直接重索引为 −1.23%。本轮检测出幅值可改善的空间，尚未有独立的回测方向收益。 [范数学习与固定对照](score_gain_42/paired.csv) · [固定制度的旧设施评估](facility/poitiers/paired.csv)

## 旧设施原件留一与表达空间

在此前已用的五个普瓦捷原件上，用固定权重初始化和相同 480 步预算逐原件留一。混合原源与旧设施监督在四个文件上相对 V 低 0.45%–3.56%。高 Reynolds 的 1359 原件误差反而增加 3.02%，加总后比 V 高 0.52%，比原已发动作低 0.17%，比旧强学习组合高 3.40%。仅用其他旧设施原件拟合时，整窗比 V 高 3.09%，原源继续训练为高 0.84%。混合拟合对原源留出实测仍比冻结 V 低 0.80%，比继续训练前的双专家高 0.86%。这里评估的是旧设施开发文件上的原件外推，独立确认仍封存。 [逐原件原始分数](score_facility/files.csv) · [原源配对评估](score_facility/source_paired.csv) · [拟合与留出的原件](facility_refit/train_originals.csv)

用真实外域标签做离线线性最小二乘，保持原有 4×4 投影和实际有效像素掩码。8×16 与 16×32 两个原解码空间中，V 的可达 MSE 降幅分别为 **35.57%**、**48.37%**。细格法方程相对残差的第 99 百分位小于 0.006。动作的合法方向对齐是本轮需要攻克的缺口。扩大解码空间、重排时间和只学习幅值均无法解释或填平该差距。 [掩码一致的真值辅助诊断](facility_ceiling/paired.csv) · [求解残差](facility_ceiling/normal_equation.csv)

## 发行和复现

实时入口在两种真实采样间隔各发一次原生四步预测，最大在线与缓存 RMS 差低于 3.5×10⁻⁶ m/s。未来帧读取计数为零。所有训练复用原生轨迹。旧设施和真值上限均单独写入已发行输入身份后评分。本轮两次评分兼容性失败分别修复了基准检查点选择、列表中的未发行图例。来源留出评分恢复了分组中的介质字段。 [在线回执](online/measured_42_intrinsic_clock_480/receipt.json) · [失败记录](failures/)

```bash
source env.sh
python audit_actions.py
python fit_clock.py --smoke
python fit_clock.py
python score_clock_actions.py clock
python fit_gain.py --smoke
python fit_gain.py
python score_clock_actions.py gain
python fit_unseen_cadence.py
python score_unseen.py
python replay_clock_actions.py
python issue_clock_action.py --audit
python fit_facility.py
python score_facility.py
python facility_direction_ceiling.py
python verify_clock_actions.py
```

单窗入口 `python issue_clock_action.py --input observed.npy --output predicted.npy --rate 2 --arm intrinsic_clock`。输入为物理速度 `(2,20,32,64)`。 [完整20帧 MSE](score_clock_42/measured_original_2_mse.png) · [相对 Native 的修正率](score_clock_42/measured_original_2_correction.png) · [旧设施完整曲线](facility/poitiers/curves.csv) · [相关工作](SOURCES.lock.json)
