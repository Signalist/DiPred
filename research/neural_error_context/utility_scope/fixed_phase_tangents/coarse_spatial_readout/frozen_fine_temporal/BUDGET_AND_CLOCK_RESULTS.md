# 物理时点配对与训练预算

## 匹配快慢档的相同未来物理帧

按原件、外层折及最后观测边界配对。逐张量核验相同最后观测场，以及每对窗口中快档的偶数提前量与慢档前十帧速度真值完全相同。已核验 **194 对**窗口和每对 10 个共同目标。未来真值仅用于验证共同目标身份，对照仍采用三个种子已经发报的原预测。两档覆盖的过去物理时长各不同，需要分别解释。 [原件和共同目标](common_clock/verified_windows.csv) · [协议](COMMON_CLOCK_PROTOCOL.md)

在首个共同物理目标上，数值四面板的正确路径卷积相对错位对照在快档低 **1.15%–1.25%**，慢档低 **0.40%–0.57%**。原实测快档低 **1.55% [1.09%, 2.06%]**，慢档反而高 **0.45% [0.29%, 0.64%]**。同一个未来物理场已对齐，收益分层仍与观测/发报步幅有关。完整任务的主指标仍按各档真实 20 帧计算。 [共同十时点区间](common_clock/paired.csv) · [逐共同目标](common_clock/physical_leads.csv.gz)

```bash
source env.sh
python common_clock.py
```

## 将直接卷积和四状态同时训练到 768 步

种子 42 的两个模型从原初值重跑，前 384 次混合四窗抽样逐项一致。采用相同优化器继续到 768 步。核对原档案的第 384 步逐帧物理 MSE 后，分别评分同一个冻结强点与互相对照。重跑第一次在速度值上触及过严的舍入容差。按记录到的亚微米每秒误差修正回放容差并完整重跑，原始失败日志保留。 [延长预算协议](BUDGET_PROTOCOL.md) · [舍入日志](invalid_initial/extended_replay_precision.log) · [复放差和训练身份](extended_budget/receipt.json)

延长后，原实测卷积、四状态相对冻结强点的整窗 MSE 分别下降 **0.77%**、**0.57%**，两者的原件区间均跨零。四状态相对同预算卷积多错 **0.21% [0.001%, 0.39%]**。四个数值面板的同预算整窗比较均无明确递推优势。该追加预算仍保留递推与同容量直接组的整窗排序限制。 [同预算与跨检查点配对](extended_budget/paired.csv) · [真实逐帧](extended_budget/physical_leads.csv.gz) · [第 768 步独立发报](extended_budget/audit/receipt.json)

```bash
python extend_temporal_budget.py
python audit_budget.py
```
