# 联合预测场的相位方向与提前量校正互补性

先用各原件的真实观测内误差估计有符号位移，再作用于 Native、纯历史及固定强场的局部空间梯度。每个方向都去掉此前实际校正所占的两个方向。相同物理范数上限下，学习这些方向的系数。错位和无符号头使用同容量、同更新和同窗口。独立的线性头是同样三条有符号方向的强近邻。 [正式协议](PROTOCOL.md)

## 完整 20 帧物理 MSE

表内是三种子 180 步主检查点的原件等权物理 MSE 降幅，正值表示改善。

| 有符号神经头相对参照 | 原实测 | 扩展实测 | 旧 Poitiers |
| --- | ---: | ---: | ---: |
| 源组两段校准等权 | +0.215% | −0.048% | +0.425% |
| 提前量相位读出 | −0.488% | −0.260% | −0.209% |
| 匹配空间错位头 | +0.356% | +0.123% | +0.856% |
| 匹配无符号头 | +0.220% | +0.076% | +0.582% |
| 有符号线性头 | −0.110% | +0.050% | +0.079% |

旧 Poitiers 上，匹配空间错位和无符号重训的组区间分别为 [0.253%, 1.389%] 与 [0.218%, 1.035%]。相对最强提前量相位读出的区间为 [−0.579%, 0.586%]。原实测相对提前量读出明确退化。方向约束产生了可测的正确配对效应，整体解仍未取得相对强参照的跨面板效果。旧 Poitiers 相对已有普通岭的 +1.64% 也不确定。 [原实测](results/comparison/measured_original/paired.csv) · [扩展](results/comparison/measured_expanded/paired.csv) · [旧 Poitiers](results/comparison/poitiers/paired.csv)

允许真实未来在相同全场作用预算内任选三维方向的离线上限，原实测、扩展、旧 Poitiers 为 1.64%、1.27%、2.46%，等秩错位分别是 1.39%、1.25%、1.98%。二者差别对扩展组仍不确定。作为单独的方向参照，之前固定同一校准点、用原始岭增量范数为上限的八维相位空间分别可达 6.15%、6.37%、8.05%。本轮预算还受估计位移自身能量限制，跨两个实验的差值同时包含方向和能量空间的变化。 [相同秩和预算的上限](results/comparison/poitiers/oracle.csv) · [已有八维上限](../../RESULTS.md)

## 对已经领先的实际读出再加独立修正

冻结已学头，逐提前量移除与提前量相位校正平行的分量。在相同岭范数总上限内，将自然幅值的正交余量加回提前量相位。正交增量的全场能量在三个学习头之间匹配。有符号头相对提前量相位的整窗变化为 +0.046%、−0.157%、+0.036%，三个面板都没有可复核的独立整窗收益。旧 Poitiers 相对错位校正的 +0.393% 仍存在，对提前量相位本身的区间则为 [−0.102%, 0.322%]。 [已发预测互补复核协议](COMPLEMENT_PROTOCOL.md) · [原件配对](complement/paired.csv)

## 数据、预算和复现

四折三种子，36 个同容量神经头与 12 个简单线性拟合，共 12,960 次真实优化更新。首次离线上限估计的浮点精度问题只影响评分，已保存的源拟合回放继续使用。评分过程中修复两个与既有包重名的导入。保留原始失败日志和相应的退出点。三个种子均在 96 个同设施和 35 个旧 Poitiers 的开发窗口评分，旧设施的两批新增预测均先锁定再读取现有目标。新增主干去噪和独立确认开封均为零。 [检查点与数据验证](verification.json) · [旧设施 MSE](results/figures/poitiers_rate2_mse.png) · [完整逐帧修正率](results/figures/poitiers_rate2_correction.png)

    source ../../../mixed_piv_state/measured_archive_env.sh
    source env.sh
    python fit_phase_transport_span.py issue
    python fit_phase_transport_span.py poitiers
    python score_transport.py
    python replay_lead_phase_complement.py issue
    python replay_lead_phase_complement.py score
    python verify_transport.py
