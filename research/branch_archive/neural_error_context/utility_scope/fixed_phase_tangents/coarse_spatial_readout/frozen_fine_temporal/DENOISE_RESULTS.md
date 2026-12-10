# 单轨迹去噪关系用于跨帧修正

在同一冻结强细尺度预测上训练 6,645 参数的局部注意力读出。它从已发行的其它物理帧读取特征，再学习加回一个有符号细尺度速度场。四组共享合法历史、最终原生预测、辅助回测、预测路径和三个阶段的逐帧变化能量，仅替换跨物理帧的关系矩阵。比较有符号变化、只含阶段幅值、逐帧循环错位和物理预测场关系。种子 42 的 12 个等容量模型各训练 384 步。 [预登记](DENOISE_RELATION_PROTOCOL.md)

有符号关系相对冻结点使原实测整窗 MSE 降低 **0.211% [0.101%, 0.287%]**，相对先前时序卷积多错 **0.150%**，区间跨零。四个数值面板相对于冻结点的整窗变化约为 **−0.140% 至 +0.001%**。五个面板上，相对同时保留阶段幅值和全部合法物理输入的控制，以及相对置换或物理场关系控制，整窗变化绝对值均小于 **0.01 个百分点**。没有观察到有符号单轨迹阶段关系的独立改善。 [文件级配对及动态指标](relation_runs/42/paired.csv) · [逐项 MSE](relation_runs/42/physical_leads.csv.gz) · [真实 20 帧图](relation_runs/42/figures/)

保持已训练权重不变，仅置换有符号关系时，产生的速度场差平方能量是原校正能量的 **0.18%–0.39%**。更换为同源幅值关系时的该比例为 **0.12%–0.27%**。读出对输入关系有响应，这些响应未在匹配重训中对应稳定预测收益。模型读取的是一次已发报轨迹中有顺序的内部量，没有独立概率成员。 [实测和数值逐窗替换效应](relation_audit_42/held_same_weight_dependence.csv)

样本按完整观测哈希取用此前登记的阶段缓存，外层训练与留组的哈希集合无交集。全部末阶段与正式 Native 职责场的最大池化速度 RMS 差 **4.93×10⁻⁵ m/s**，包含归档半精度误差。独立入口复放 **31,040** 条模型逐帧输出，最大场差为零，并拒绝真值字段。此次重训和复放执行零次原生去噪。 [折 0 输入与原权重](relation_runs/42/0/receipt.json) · [折 1](relation_runs/42/1/receipt.json) · [折 2](relation_runs/42/2/receipt.json) · [独立复放](relation_audit_42/receipt.json)

```bash
source env.sh
python run_denoise_relation.py --seed 42
python audit_denoise_relation.py 42
```

发报命令为 `python issue_denoise_relation.py ARM AUXILIARY FINE_WEIGHT RELATION_WEIGHT LEGAL_PACKET OUTPUT`。同时提供该次已发行轨迹的四个 `clean_stages` 张量。
