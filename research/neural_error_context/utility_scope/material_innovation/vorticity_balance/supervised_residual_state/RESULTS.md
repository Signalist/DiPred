# 强已发点后的误差状态监督与单轨迹内部信号

冻结 DiPred 20→20 单轨迹和原双专家输出，明确监督上一轮的真实前一帧剩余误差所对应的二维切向状态。原实测整窗物理 MSE 比强已发点低 **0.042%**，读取当前帧状态的同容量对照同样改善 **0.041%**。加入同一次发报的末次激活后，可以恢复数值源的一小部分方向，直接使用自由速度增量可再降低数值整窗 MSE **0.79%–0.98%**。原实测和旧普瓦捷均退化约 **0.14%**。证据范围仍为单种子开发数据。 [状态监督配对](score_42/paired.csv) · [自由增量配对](free_increments/paired.csv) · [旧设施复查](old_facility/paired.csv)

## 显式状态监督

冻结已发点为 p=V+d。状态监督为真实未来速度减 p 后，在原预测分歧与 d 的局部正交方向上剩余的二维速度。四个新增头均为 15,798 个可训练参数，三折含 416、392、376 个真实训练窗，合计 5,760 次优化更新。所有分支首步逐值等于强已发点，第二步查询与状态分支均有梯度，初始状态只读真实过去。末层按完整 20 帧物理 MSE 训练。 [协议](PROTOCOL.md) · [数据与权重](fits/42/receipt.json) · [训练梯度记录](fits/42/0/lag_supervised/gradient_alignment.csv)

| 原实测比较参照 | 前一帧监督模型的整窗 MSE 降幅 | 第 2–20 帧降幅 |
| --- | ---: | ---: |
| Native | +56.147% | +56.025% |
| SimpleRes | +56.014% | +55.893% |
| 强直接神经预测 | +7.876% | +7.962% |
| 冻结逆 MSE V | +1.727% | +1.751% |
| 原有强已发点 p | +0.042% | +0.042% |
| 同容量、读取当前帧状态 | +0.00024% | +0.00024% |
| 同容量、仅速度点误差训练 | +0.023% | +0.023% |

原实测前一帧模型相对当前帧模型的整窗组区间为 [−0.00001%, +0.00036%]。在 240 和 480 步，前一帧模型相对 p 的整窗降幅分别为 0.021% 和 0.042%。480 步去窗均误差仅低 0.009%。四个数值面板的显式监督后整窗降幅为 0.22%–0.42%，同容量只训点 MSE 的分支为 0.26%–0.50%。原实测上，显式估计的状态相对零状态 MSE 高 0.19%，组区间跨零，四个数值面板低 1.26%–2.22%。用该状态代入此前真实前一帧所用的固定角度，原实测只改善 0.005%，此前直接给真实前一帧的离线效用为 8.54%。 [完整分段与等强对照](score_42/paired.csv) · [状态误差与原件](score_42/state_paired.csv) · [真实前一帧诊断](../observed_direction_dictionary/temporal_diagnostics/paired.csv)

在三个来源折的 48、240、480 个登记步，状态梯度与物理梯度的范数比中位数为 1.82、余弦中位数为 0.80。错位标签对照的中位数分别为 2.95、0.02。显式状态监督确实进入查询及共享编解码。当前问题集中在原件留出上的状态恢复和后续效用。 [各折梯度原始数据](fits/42/) · [逐帧状态能量和有符号对齐](score_42/state_by_lead.csv)

## 末次内部激活与自由增量

同容量 17,566 参数的三种探针共享全部既有查询。额外输入为合法末次激活、同原件同时距错窗的等局地能量激活或同等能量最终速度。所有 1,184 个来源窗及 388 个面板内评估条目的错窗供体均来自同原件，其输入内容和观测终点均不同。重复同一批实际八个训练窗 160 步，三组状态 MSE 相对零状态分别降 **44.38%、45.05%、41.99%**。改用原件留出后，真实末次激活在数值面板取得 **3.87%–4.73%** 的状态误差降幅。在原实测上相对零状态高 **0.35%**，对错窗激活和等能量物理场的区间跨零。确认张量可以拟合实际训练批，并在数值留出中保留一部分状态信号。 [预登记](TERMINAL.md) · [供体身份](terminal/donors.csv.gz) · [同一真实批的拟合](terminal/same_real_batch.csv) · [留出状态对照](score_terminal/state_paired.csv)

把同一合法状态直接加回 p 后，数值当帧增量比 p 改善 **0.79%–0.98%**，比同容量等能量物理场改善 **0.15%–0.27%**，比同原件错窗改善 **0.14%–0.33%**。前一帧转移仅改善 **0.60%–0.75%**。自由当帧增量的数值窗均误差低 **1.79%–2.16%**，去窗均动态只低 **0.13%–0.39%**，首帧和 lag1 均升高。原实测与旧普瓦捷自由臂相对 p 分别高 **0.142%**、**0.142%**。普瓦捷原件已用过，当前真实终态臂比冻结 V 高 **0.842%**。首选保持原强已发点并继续探索新的合法状态组织。 [解除能量限制的定义](FREE_INCREMENTS.md) · [逐窗逐帧效用](free_increments/signed_leads.csv.gz) · [旧设施先发报后计分](old_facility/issue.json)

## 复现

共 10,080 次正式源训练更新，另有 480 次同一真实样本批的可训练性检查。两条独立发行入口分别在两个时距发报一次，总计 16 次原生去噪。每窗保留步骤 99、66、33、0，最大复现速度 RMS 差约 3.27×10⁻⁶ m/s。首次自由增量评分缺少检查点常量导入，修正后用相同训练产物完整复算。训练和设施重放没有额外的原生去噪。 [监督状态发报](online/measured_42_lag_supervised_480/receipt.json) · [末次激活发报](online/measured_42_free_terminal_aligned_480/receipt.json) · [首次评分日志](free_increments_failed_missing_steps.log)

```bash
source env.sh
python fit_supervised.py --smoke
python fit_supervised.py
python score_supervised.py
python fit_terminal.py smoke
python fit_terminal.py overfit
python fit_terminal.py fit
python score_terminal.py
python audit_free_increments.py
python replay_old_facility.py
python issue_supervised.py --audit
python issue_terminal_increment.py --audit
python verify_package.py
```

常规入口支持 `--input observed.npy --rate 1 --output predicted.npy`，物理速度形状为 `(2,20,32,64)`。完整曲线为 1500×600，共 20 个真实提前量。 [原实测完整 MSE](score_42/measured_original_1_mse.png) · [原实测修正率](score_42/measured_original_1_correction.png) · [数值自由增量](free_increments/original_endpoints_1_mse.png) · [邻近工作](SOURCES.lock.json)
