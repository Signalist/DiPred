# 固定纯历史预测后，Native 提供多少独立信息

同一严格 X-only 预测集成作两组冻结锚点，且两组均使用相同 5,740 参数的细尺度头。Native 查询组额外读取当前单轨迹的 Native 与历史预测之差。两组均移除辅助预测及其回测特征，保留完全相同的源窗口、物理尺度与抽样表。原始纯历史锚点沿已发行的 `strict_full_ensemble` 追溯，独立入口按模式分别接受 `observed, history, rate` 或加上 `native`。所有预测以真实源速度直接监督。 [协议](HISTORY_QUERY_PROTOCOL.md) · [实际发报谱系与观察入口回放](history_query/audit/receipt.json)

三种子汇总，相对同容量纯历史组的完整 20 帧物理 MSE 降幅。

| 面板 | Native 查询的整窗增益 | 原件配对区间 |
| --- | ---: | ---: |
| 原实测 | +1.036% | [0.787%, 1.357%] |
| 原数值端点 | +0.003% | [−0.292%, 0.270%] |
| 原数值中段 | +0.073% | [−0.158%, 0.281%] |
| 扩展数值端点 | +0.166% | [−0.183%, 0.401%] |
| 扩展数值中段 | +0.119% | [−0.086%, 0.228%] |

实测首帧、前五帧、末五帧分别少错 **5.64%、2.99%、0.56%**，去窗均动态误差少 **0.88%**，lag1/lag4 分别低 **0.39%/0.67%**。三个种子在 128 与 384 步均保留实测整窗正向结果。四个数值面板的整窗区间均跨零，其中三个面板的 lag1 改善区间高于零，前五帧点估计均变差。纯历史锚点加 Native 查询的系统仍落后于原发布强锚点加细尺度头。这个对照识别出 Native 对实测速度修正的独立作用，跨介质整窗改善和可迁移的残差递推机制仍缺证据。 [逐种子、逐窗、逐帧](history_repeat/replication/physical_leads.csv.gz) · [区间和各帧段](history_repeat/replication/paired.csv) · [完整 20 帧曲线](history_repeat/replication/figures/)

三种子共 18 个拟合、6,912 次正确器更新。初始输出等于锚点。三次独立入口复放各核验 15,520 条逐帧模型输出，最大场差为零，并拒绝将未来真值作为部署输入。没有新增主干去噪或打开独立确认。 [种子 42](history_query/audit/receipt.json) · [种子 7](history_repeat/7/audit/receipt.json) · [种子 109](history_repeat/109/audit/receipt.json)

```bash
source env.sh
python fit_history_query.py fit --seed 42
python fit_history_query.py fit --seed 7
python fit_history_query.py fit --seed 109
python combine_history_query.py
python audit_history_query.py --seed 42
python audit_history_query.py --seed 7
python audit_history_query.py --seed 109
```

独立发报使用 `python fit_history_query.py issue WEIGHT LEGAL_PACKET OUTPUT`，Native 查询版本增加 `--native`。
