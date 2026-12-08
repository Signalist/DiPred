# 固定混合监督与梯度范数的方向干预

沿用完全相同的混合样本、风险分母、单状态模型和 AdamW 更新。把每步四分之三数值与四分之一实测的加权监督梯度拆开，内积为负时做双向投影，合并后恢复本步普通梯度的总范数。部署仍为同一个神经头，只接收过去 20 帧和同次冻结预报。投影属于训练期干预。原论文方法见 [Yu 等，NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)。

| 留出队列 | 相对同样本、同损失分母的普通 AdamW |
| --- | ---: |
| 普通数值圆柱 | −4.05% |
| 数值受控圆柱 | −0.29% |
| 数值翼型 | −0.66% |
| 数值流固耦合 | −0.91% |
| 旧实测原面板 | +1.64% |
| 旧实测扩展面板 | +0.36% |

正数表示全 20 帧物理 MSE 降低。数值按原件等权。原实测面板按 Reynolds 组配对区间为 [0.22%, 3.59%]，扩展面板为 [−4.41%, 4.79%]。普通数值圆柱的原件区间为 [−5.34%, −2.86%]。此前统一损失分母会改善该数值工况，当前方向干预使它进一步退化。局部冲突约出现在 46.3%–50.0% 的优化步，消除这部分反向分量仍未同时改善两类工况。

四折共 5,760 次更新，仅种子 42。三个检查点均保留实际物理分数与原始记录。投影和原始总梯度范数的最大偏差低于 6×10⁻⁸。两次反传增加了训练时间，同设备本次投影单折约 37–49 秒，既有单反传约 24 秒。两次运行有不同并发负载，时间只作实际耗时记录。推理仍使用原模型，阶段无新增 DiPred 调用或独立确认。评分阶段修正了上游风险实验目录和哈希类型两个错误，原训练检查点均保留。

[匹配协议](PROTOCOL.md) · [数值原件对照](scores/source_released/paired.csv) · [实测原面板](scores/measured_original/paired.csv) · [实测扩展面板](scores/measured_expanded/paired.csv) · [训练冲突比例和耗时](optimizer_comparison.csv) · [核验](verification.json)

    source ../mixed_piv_state/env.sh
    python fit_projected_gradient.py
    python score_projected_gradient.py
    python verify_projected_gradient.py
