# 发报链上观测位移的对齐变化

配对冻结 Native、SimpleRes、发布强直接校正、纯历史、两支等权和等权加源组校准岭。每个原件用相同的 20 个未来真实目标、相同的观测位移和相同的逐帧全场修正 RMS。位移方向分别由各自预测场的空间导数生成。三种子分层保持一致，旧 Poitiers 使用打开过的原测速掩码。 [协议](PROTOCOL.md)

## 整窗物理误差与同场净收益

表内每列表示相对该行自身冻结点的 MSE 降幅。正值表示优于自身冻结点。最强点仍按物理 MSE 评价。

| 加回场 | 原实测 | 扩展实测 | 旧 Poitiers |
| --- | ---: | ---: | ---: |
| Native | −0.266% | −0.195% | +0.904% |
| SimpleRes | −0.287% | −0.188% | +0.835% |
| 强直接 | −0.273% | −0.200% | +0.808% |
| 纯历史 | −0.046% | −0.089% | +0.736% |
| 等权场 | +0.199% | −0.064% | +0.632% |
| 源组两段校准等权场 | +0.077% | −0.189% | +0.238% |

旧 Poitiers 上，修正后的 Native 与等权场绝对 MSE 分别约为 0.001287 和 0.000744 (m/s)²。原实测组的 Native 校正相对自己退化，组区间为 [−0.476%, −0.090%]。旧 Poitiers 同一方法相对自身改善，区间为 [0.383%, 1.709%]。等权场上的实际位移收益三个面板均不确定。旧 Poitiers 对空间错位也按同一测速掩码匹配能量后，方向间差值保持同一量级。 [原实测绝对值和配对](results/comparison/measured_original/paired.csv) · [扩展](results/comparison/measured_expanded/paired.csv) · [旧 Poitiers](results/comparison/poitiers/paired.csv)

## 基准场与方向分别替换

令 `U = 2<y−p,d>−||d||²`。两个预测场互换，同时分别固定前后两套方向。两种次序等权分解整窗效用的变化。表内各行均用该面板的等权场 MSE 归一化，0.67 表示 0.67 个百分点的效用。

| 从 Native 到等权场 | 原实测 | 扩展实测 | 旧 Poitiers |
| --- | ---: | ---: | ---: |
| 只改变基准场 | −0.375 | −0.538 | −2.605 |
| 只改变方向 | +1.051 | +0.789 | +1.670 |
| 总变化 | +0.676 | +0.251 | −0.935 |

等权场导出的新方向在三个面板正向抵消了一部分基准残差变化。旧 Poitiers 的中心项区间为 [−3.233, −1.643]，方向项为 [0.066, 2.458]，总变化仍偏负。扩展组整窗总变化区间为 [0.055, 0.407]，原组跨零。再将等权场换成其两段校准点，三个面板的方向项很小，原实测和旧 Poitiers 的下降主要来自基准残差变化。该分解只说明冻结发报场上的物理内积差异。 [原实测分解](results/comparison/measured_original/decomposition.csv) · [扩展分解](results/comparison/measured_expanded/decomposition.csv) · [旧 Poitiers 分解](results/comparison/poitiers/decomposition.csv) · [分解图](results/figures/native_to_blend_decomposition.png)

把有符号方向投影到 Native 到等权以及等权到两段校准两项已发修正的正交补空间，然后恢复相同作用能量。三个面板相对已校准等权点的整窗变化为 +0.132%、−0.160%、+0.459%，组区间均跨零。校准点上的单方向真值有符号最优幅值上限约为 0.92%、0.86%、1.97%。这些数据支持进一步用真实监督检查各预测场方向的联合表达能力，同时保留原有的提前量相位参照。 [方向与能量原始表](results/comparison/poitiers/alignment.csv) · [旧设施逐帧](results/figures/full_leads_poitiers.png)

六个预测场、四组 Reynolds 留出和三个种子共享既有 Native 轨迹，评分覆盖每种子 96 个同设施和 35 个旧设施窗口。旧设施点和动作锁定后读取原测速掩码。Native、SimpleRes 与两个组合点的旧评分通过之前结果的逐原件逐帧数值核验。新增 Native 去噪和新确认开封均为零。 [验证](verification.json)

    source ../../mixed_piv_state/measured_archive_env.sh
    source env.sh
    python ladder.py held
    python ladder.py old_issue
    python ladder.py old_score
    python score_ladder.py
    python verify_ladder.py
