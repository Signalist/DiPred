# 纯历史底座与 Native 相关底座的交叉对照

完全只读历史的三种子模型在九条已登记圆柱复放中，相对冻结强历史点的快、慢倍率整窗物理 MSE 分别低 **17.58%**、**11.50%**。与原 Native 相关底座加原生递推相比，纯历史版快倍率高 **2.45%**，区间跨零；慢倍率低 **1.86% [0.21%, 2.68%]**。在原六条开发文件，完全只读历史的版本相对同 Native 模型的快、慢倍率 MSE 分别高 **1.66%**、**2.36%**。复放九条为同设施相邻训练池中已经登记的开发文件，独立确认保持封存。 [设计](PROTOCOL.md) · [三种子和固定训练单位](records/receipt.json) · [完整配对结果](records/paired.csv)

| 三种子慢采样整窗配对 | 原六文件 | 九文件复放 |
|---|---:|---:|
| 零 Native 递推，相对自己的冻结历史点 | +5.84% | +11.50% |
| 零 Native 递推，相对零 Native 并行 | +1.78% | +4.49% |
| 同实际物理提前量，零 Native 递推相对零 Native 并行 | +5.20% | +3.44% |
| 原生查询，相对同一历史点上的历史查询 | +1.92% | +0.20% |

正值表示 MSE 更低。慢倍率共同物理时刻的两组零调用递推改善区间为 **[2.67%, 6.66%]** 和 **[0.60%, 6.58%]**。因此慢倍率的状态效果可以在没有 Native 的发行路径中出现。快倍率九文件中，强历史底座上的原生查询相对历史查询低 **3.44% [0.20%, 6.83%]**，相对原生空间错配高 **0.96%**，区间跨零。使原生与错配相对同一个纯历史输出的增量能量匹配后，原生两个倍率分别高 **1.25%**、**0.52%**，区间跨零。 [相同物理时刻](records/paired.csv) · [增量方向和零调用点](records/directed_utility_paired.csv)

## 普通组合参照已经取得大部分互补收益

同一个零 Native 递推与 Native 点各取一半，在九文件的快、慢倍率相对零 Native 单点分别低 **9.99%**、**5.94%**；真值每窗自由选择有界混合的上限为 **10.36%**、**6.07%**。六个原验证文件拟合的两个常数为 0.523 和 0.537，在九文件未胜各半权重。每块真值混合上限分别为 **12.04%**、**7.86%**。这些界限只用于判别条件化组合的剩余空间。

与两个成员均为 X-only 的递推、并行各半组合相比，Native 相关的各半组合快、慢倍率分别再低 **5.12% [2.92%, 7.50%]** 和 **3.98% [0.44%, 6.73%]**。保持左端点和各半权重，把右端点的新增原生查询换成匹配历史查询，结果只差 **0.70%**、**0.12%**，区间均跨零。成员数量和二次增量网络容量匹配，上游冻结底座的构造仍不同。这项证据支持 Native 相关预测点的互补性，还不足以将收益归给新增的原生查询或递推。 [组合参照协议](BLEND_COMPARATOR.md) · [逐文件物理配对](records/ordinary_blend_paired.csv) · [训练于原验证文件的常数](records/ordinary_blend_validation_weights.csv)

## 发行、首帧与资料范围

九文件上，零 Native 递推相对冻结历史点的首帧高 **20.97%**、**9.75%**。相对原 Native 底座递推，零 Native 版的慢倍率首帧低 **15.07%**。全部 59,760 条真实逐帧结果与 18 次现场窗–臂复算完成。零调用路径只实例化独立历史预测器、观察内回测和神经增量，不装载 Native。A100 单窗中位数为 **188–195 ms**；历史点加原生查询为 **194–200 ms**，原已发底座加历史查询为 **426–431 ms**。时差包含原已发底座的组合计算。迁移复放和组合诊断共用原档案的一次四去噪，不额外取样。 [真实调用与耗时](records/online.csv) · [发行核验](audit.log) · [原始得分](records/physical_leads.csv.gz)

[九文件快采样 20 帧 MSE](records/registered_replay_rate1_mse.png) · [快采样相对 Native](records/registered_replay_rate1_correction.png) · [慢采样 20 帧 MSE](records/registered_replay_rate2_mse.png) · [慢采样相对 Native](records/registered_replay_rate2_correction.png)

```bash
source env.sh
OMP_NUM_THREADS=4 python fit_anchor_factor.py
OMP_NUM_THREADS=4 python issue_anchor.py --audit
OMP_NUM_THREADS=4 python anchor_direction.py
OMP_NUM_THREADS=4 python ordinary_blend_reference.py
OMP_NUM_THREADS=4 python issue_anchor.py history_base_history observed_20.npy forecast_20.npy
```
