# 已配对的物理训练时钟与 Native 的独立贡献

在原生 DiPred 冻结、单轨迹四次去噪的 20→20 协议下，把数值圆柱的 236 个左右训练槽换成同原件、同末次观测的粗采样窗，使已用圆柱开发集的物理 MSE 从强 Native 首帧加标量的 0.001119 降到 0.001081，三种子平均降低 **3.39%**。这一模型在两个采样档平均后仍未超过强纯历史标量预测。两者的固定等权实发组合更强。在圆柱上，它比强纯历史标量低 **16.79%**，也比相同等权的两个冻结标量端点低 **3.71%**。后一差值隔离了继续修正的增益。实测流固耦合和热对流仍有各自更好的单一端点。 [完整物理风险](training_clock/absolute.csv) · [组合原件配对](fixed_blend/paired.csv)

## 真实物理时钟对照

四条数值圆柱训练原件的 16 对窗口具有逐像素相同的末次观测。细档第 2、4、…、20 帧与粗档第 1、2、…、10 帧共享真值。两个档的记录间隔为 0.02 和 0.04。重复使用 16 个哈希匹配的粗档已发窗口，为其余 16 个已登记训练历史各做一次冻结 Native，合计 64 次去噪。每个种子只替换宽源日程中原有的圆柱槽，数量为 236、235 和 237。初始场、冻结权重、学习容量、损失尺度、流固耦合槽和其他训练案例一致。预测与评分保留完整 20 帧。共同时间评价另外在 10 个已用圆柱原件的 30 对发报位置上逐像素核实。 [源身份](source_clock/receipt.json) · [实际逐窗](source_clock/inventory.csv) · [共同十时刻原始评分](training_clock/42/common_physical_leads.csv.gz)

| 三种子数值圆柱 | 整窗 MSE，相对固定 Native 首帧和标量 | 相对旧扩源直接后续场 | 共同十个物理时刻 MSE，相对固定首帧和标量 |
|---|---:|---:|---:|
| 细档评价 | +1.17% | +0.80% | +1.03% |
| 粗档评价 | +5.31% | +3.65% | +4.99% |
| 原件内等权双档 | +3.39% | +2.33% | 另列两档 |

相对固定首帧和标量，双档整窗 95% 原件配对区间为 **[1.99%, 4.91%]**，lag1 和 lag4 分别下降 **9.16%** 和 **3.74%**。480 步三个种子的整窗收益为 3.18%、4.63%、2.37%，240 步汇总为 2.96%。粗档共同物理时间的 MSE 降低 4.99% [4.37%, 5.50%]，共同时间间隔的增量误差降低 10.88%。该训练干预同时改变被观测的物理时长、采样间隔和完整监督预测跨度。共同未来时刻和相同末观测固定了评分位置，分离训练窗口时长与观测间隔仍需进一步干预。 [双档和预算配对](training_clock/paired.csv) · [同物理时点比较](training_clock/common_paired.csv)

## 区分后续查询和完整 Native 路径

- 在原宽源日程、同一强点和模型容量上，将显式 Native 查询的均值、包络、时序方向都改成合法的纯历史查询。实际 Native 的圆柱点优势只有 **0.18% [−0.19%, 0.51%]**，lag1 也没有形成优势。保留 Native 幅值而改为历史方向时，实际 Native 的整窗优势为 **0.06% [−0.08%, 0.19%]**。完整纯观测查询相对冻结标量的圆柱 MSE 和 lag1 分别下降 0.91% 和 4.35%。这里冻结起点和端点分歧都仍有 Native。粗训练档的正确顺序相对等能量反射，整窗效应缩为 **0.28% [−0.05%, 0.55%]**。 [同容量查询](observed_query/paired.csv) · [粗训练档反射](training_clock/paired.csv)
- 用相同训练窗和权重重训完全没有 Native 的历史头后，粗档训练在粗档评分上的 MSE 降幅为 **7.74%**，对应 Native 全路径为 **3.86%**。双档的差中差显示，粗档对 Native 的额外点收益比对历史路径少 2.68 个百分点（按 Native 细训练误差计）。粗档训练暴露的收益可经纯历史路径获得。两档平均后，Native 粗训练头相对保持冻结的纯历史首帧与标量多错 **0.85% [−12.89%, 16.27%]**，lag1 多错 12.44%。按评价档细分，第 1 档多错 15.70%，第 2 档少错 9.58%，后者区间跨零。共同物理时刻也保留这个平均方向。 [零 Native 钟对照](history_clock/full_paired.csv) · [差中差](history_clock/full_interaction.csv) · [共同物理时刻](history_clock/common_paired.csv)
- 原扩源的 Native 路径相对匹配宽源纯历史路径，在热对流常规、热对流活动和实测流固耦合上仍有点优势。Native 冻结首帧和标量相对纯历史冻结点已分别低 **5.99%、4.08%、14.38%**，说明这些优势大部来自冻结点。实测翼型由纯历史冻结点领先 7.37%，粗档 Native 后续场相对自身强标量也多错 1.03%。数值流固耦合仍缺单一 Native 后续修正增益。 [实际完整参照](wide_history/paired.csv) · [保留反例](training_clock/paired.csv)

## 新的固定强组合

固定取纯历史首帧和标量预测与粗训练 Native 后续预测的算术等权平均。圆柱双档物理 MSE 为 **0.000892**，相对纯历史冻结点降低 **16.79% [10.07%, 22.25%]**，相对实际 Native 粗训练头降低 **17.49% [10.25%, 23.42%]**。和同一纯历史端点、相同等权的冻结 Native 标量组合相比，整窗进一步降低 **3.71% [2.39%, 4.96%]**，去窗均动态降低 **4.50%**，lag1/lag4 分别降低 **3.67% / 5.18%**。圆柱细、粗两档相对相同冻结组合各下降 1.31%、5.68%。这建立了一个更难的实际对照，并把圆柱部分收益归到真实 Native 后续场。 [实发结果及全部固定组合](fixed_blend/absolute.csv) · [原件配对](fixed_blend/paired.csv)

相同组合在实测流固耦合上比单独 Native 粗训练头多错 4.15%，热对流常规多错 1.85%。圆柱粗档的共同物理时刻中，半权实际组合的 MSE 为约 0.000813，两个端点为约 0.001054 和 0.000985。事后逐窗选择最佳标量仅作为离线余量，双钟共享的事后权重也从未进入部署。本轮没有稳定跨域适用机制，也没有足够证据将主要效应归为有符号回测或新时序结构。 [实际与离线余量](clock_complementarity/common_absolute.csv) · [跨域反例](fixed_blend/absolute.csv)

连续时间的 PDE 外推已有 DINo 等通用方法。本研究这一阶段检验冻结采样器后，匹配的真实物理时钟如何改变训练暴露和两点的互补。下一轮应固定真实等权强点，检验剩余误差状态能否超过它及强单端点。已将 130 条合规训练原件的 1,040 个窗口按原件分到四折，排除八件本阶段扩源原件。独立确认仍封存。 [DINo 原始工作](https://arxiv.org/abs/2209.14855) · [下一轮协议](NEXT_STATE.md) · [四折源登记](state_source_registration/receipt.json)

## 复现和调用预算

共归档 **12,960** 次更新，覆盖 27 个 480 步后续头。64 次去噪仅用于补注册源缓存。一次独立推理烟测消耗四次去噪，纯历史同窗实测零次。两个后续头均为 19,976 个参数。冻结模型、归一化、训练日程和发布权重的哈希见回执。源张量只保留在工作环境，新确认文件打开数为零。源缓存首次已发张量在写回执时遇到旧 SimpleRes 路径拼接错误，修正后对已发张量核验恢复，未重复去噪。其余设置检查在训练之前退出。纯历史钟的汇总异常只重跑评分，已有训练原始结果和权重保留。 [原生回执](source_clock/receipt.json) · [入口烟测](live_smoke.json)

```bash
source env.sh
export OPENBLAS_NUM_THREADS=1
python issue_clock.py
python fit_observed_query.py
python fit_training_clock.py --seeds 42 7 109
python fit_wide_history.py
python fit_history_clock.py
python audit_clock_complementarity.py
python score_fixed_blend.py
python plot_clock.py
python register_state_source.py
```

一次 20→20 发报使用 `python infer_clock.py observed.pt issued.pt --rate 2 --seed 42 --arm clock2_ordered`。纯历史参照可用 `--arm history_clock2`。所有主图使用真实的 20 帧评分，与相对 Native 修正率图均为 1500×600。共同时刻另有真实十时点图。 [圆柱整窗 MSE](curves/numerical_cylinder_numerical_cylinder_pooled_mse.png) · [相对 Native 修正率](curves/numerical_cylinder_numerical_cylinder_pooled_correction.png) · [圆柱粗档共同时间](curves/numerical_cylinder_common_rate2_mse.png)
