# 神经读出能否利用主干传播的观测运动

三个 Reynolds 原件外折、480 步时，传播运动头的整窗物理 MSE **比冻结强混合 p 高 0.150% [−0.460%, +0.131%]**，括号按 MSE 降幅报告原件组区间。相对未传播运动头、空间错位头和自由增量头分别低 **0.099%、0.111%、0.027%**，区间均跨零。真实留出首帧误差比 p 高 **5.397%**，去窗均高 **0.241%**，lag1 高 **0.819%**，lag4 高 **0.383%**。前后五帧的区间均跨零。 [整窗与分段配对](scores_42/paired.csv) · [逐原件绝对 MSE](scores_42/file_scores.csv)

单次条件传播用原生四步的前向自动微分计算。所有神经卷积头都读取同样的冻结 p、合法观测、同次 Native 和过去回测特征，以同一个源抽样训练。每个受约束头通过同一可训练速度头产生两个局部有符号作用，第一维取相同冻结探针，第二维在三组之间匹配地替换。自由对照仍在原强预测分歧之外输出速度增量。传播头相对 Native、重新拟合 SimpleRes 及强直接神经点低 56.06%、55.92%、7.70%，冻结 p 已达到其中大部分。 [绝对 MSE](scores_42/physical_mse.csv)

## 源拟合与留出之间的差距

逐原件等权时，传播头在已用于拟合的源数据相对 p 改善 **0.267%**（240 步）和 **0.640%**（480 步）。相应合法外折在 240 步的整窗降幅只有 **0.031%**，到 480 步转为 **−0.150%**。源训练窗从 176、168、152 窗中抽取，全部组外留出。训练源的预测增量与剩余误差的余弦为 **0.080**，实测留出为 **0.026**，后者修正能量超过两倍对齐。留出整窗相对值的一处微小差别来自主配对两种时距分别取比例，能量汇总先在文件内平均绝对误差。当前失败具体表现为局部读出留出方向对齐不足、首帧和短步误差增加。 [训练与留出分解](fit_gap/split_summary.csv) · [首末帧方向量](scores_42/direction_summary.csv)

## 发报、成本与决策

每臂 21,154 个参数、480 步和 3,840 次窗呈现，共 5,760 次正式更新。真实数据预检核实从零增量开始及状态接收梯度。三折为单种子开发筛选。训练前新增 1,984 次离线源去噪用于取得冻结运动条件，学习复用缓存。独立入口的两个实测发报窗口保持 99、66、33、0 四步，合计 8 次原生去噪，即时结果与已发缓存的 RMS 差约 3×10⁻⁶ m/s。初次线上核验遇到上游 inference mode 屏蔽前向导数，调整到仅在原 rollout 内读取同轨迹导数，保留失败日志并重新核验。独立确认仍封存。 [源回执](source/receipt.json) · [真实发报](online/measured_42_propagated_480/receipt.json) · [核验](verified/receipt.json)

归档本轮的固定运动切向和局部读出。局部真值辅助空间仍然存在。继续研究需要找到可从合法历史跨原件估计的状态，不能单凭加大这一方向的训练预算解释组外失效。

```bash
source env.sh
python motion_response_readout/issue_motion_source.py
python motion_response_readout/fit_motion_readout.py --smoke
python motion_response_readout/fit_motion_readout.py
python motion_response_readout/score_motion_readout.py
python motion_response_readout/audit_training_gap.py
python motion_response_readout/issue_motion_readout.py --audit
python motion_response_readout/verify_motion_readout.py
```

[原实测 20 帧 MSE](scores_42/measured_original_1_mse.png) · [相对 Native 的修正率](scores_42/measured_original_1_correction.png)
