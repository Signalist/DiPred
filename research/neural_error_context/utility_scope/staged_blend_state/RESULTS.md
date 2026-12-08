# 在实发强组合之后学习观测残差状态

固定纯历史标量点 (H) 和粗档训练的 Native 后续点 (N)，以真实等权发报 (V=(H+N)/2) 为起点。学习空间残差后，已用圆柱开发集的完整 20 帧物理 MSE 相对 (V) 降低 **16.08%**。完全不调用 DiPred、同容量重训的历史场头也获得相近风险。已用受控圆柱的结果不同，带 Native 的空间修正相对该历史场头降低 **3.04%**，并同时改善去窗均动态和 lag1。实测翼型和流固耦合仍有回撤。 [逐原件开发结果](score_development/paired.csv) · [旧受控圆柱复放](score_signs/simulation/paired.csv)

## 数据、预算和对照

- 新头训练使用 130 条合法数值训练原件的 1,040 个已缓存窗口。前一阶段用于训练冻结后续点的八条原件已经排除。同一原件两个采样档归入同一折。所有字段、速度归一化和发布权重都有已核验的哈希。每个优化步在每个数值工况抽两个原件，各取一窗。以源训练折内固定的尺度训练，主体得分仍使用原件等权物理 MSE。 [真实源登记](issued/source/roster.csv.gz) · [发报证据](issued/source/receipt.json)
- 把同一原件四步原生发报产生的 (N) 与只读 20 帧观测的 (H) 作为真实端点。5 个同容量对照共享 20,400 个参数和完整 20 帧监督。标量头只允许逐提前量沿 (D=N-H) 调权。空间头同时预测该方向和逐帧整场与 (D) 正交的动作。还有真正零调用的同架构纯历史重训，以及只替代显式查询、保留带 Native 起点的观测输入重训。两种对照各自回答不同的信息归因。 [训练协议](PROTOCOL.md) · [完全零 Native 的重训](HISTORY_CONTROL.md)
- 观测回测是用前 16 帧额外历史模型预测已观测的末 4 帧。不同读出共享同一回测窗。目标是原始真实未来速度，从未用已训练预测作为监督。部署路径保留原采样器、一次 20 帧 Native 预测及四次去噪。一次真实窗口的运行检查中，Native 场头与存证回放的 RMS 差为 2.66×10⁻⁵，分别记录四次和零次两条路径。 [运行入口和身份](live_smoke.json)
- 用三个预先固定种子完成四折和全源重训，保留 240 和 480 步记录。额外完成两个符号控制、嵌套可靠性对照和两组排除折的权重。共记录 66,960 次更新，其中 132 个场头各 480 步，15 个可靠性读出各 240 步。训练与已开数据复放使用冻结缓存，新增去噪仅为运行验证的四次。独立确认开放数为零。 [字段和权重回执](score_source/receipt.json) · [可靠性回执](reliability/receipt.json) · [嵌套折权重登记](nested_pair_bank/receipt.json)

## 空间动作的独立效用和真实强基线

百分比为物理 20 帧 MSE 降幅，负值表示误差上升。先在原件内对两个档等权，再对原件配对。三种子指标平均风险，并保留逐种子结果。

| 评价数据 | 有符号空间头相对固定等权点 | 相对完全零 Native 的学习历史点 |
|---|---:|---:|
| 源折外数值圆柱 | +15.84% | +0.56%，区间跨零 |
| 源折外受控圆柱 | +3.15% | +3.71% |
| 已用开发数值圆柱 | +16.08% | −0.48%，区间跨零 |
| 旧数值复放圆柱 | +17.76% | +0.01%，区间跨零 |
| 旧受控圆柱复放 | +3.18% | **+3.04% [2.35%, 4.12%]** |
| 已用开发数值流固耦合 | +0.78%，区间跨零 | +4.47% |
| 已用开发实测翼型 | −5.18% | +1.75% |
| 已用开发实测流固耦合 | −1.10% | +10.38%，单独 Native 端点更强 |

在旧的 10 原件数值圆柱开发集上，固定组合、有符号空间头和严格历史场头的绝对 MSE 分别为约 0.000893、0.000749 和 0.000746。空间头相对同信息标量头降低 **14.30%**。相对固定组合的 16.08% 降幅中，物理效用沿两点差为 −3.79×10⁻⁷，逐帧正交动作的效用为 +1.44×10⁻⁴。去窗均动态降低 **12.56%**，lag1/lag4 降低 **6.72% / 13.12%**。与真正纯历史场头相比，空间头首帧较好，去窗均动态和 lag4 更差。该圆柱不能用来证明完整主干路径的稳定独立点优势。 [绝对物理风险](score_development/absolute.csv) · [动作的沿向和正交效用](score_development/actions.csv)

旧数值复放的 30 个原件、240 个早已使用的窗口经过原件身份和实际非均匀速度指纹再次核对。受控圆柱空间头相对纯历史场头的 MSE、去窗均动态、lag1、lag4 分别降低 **3.04%、2.20%、2.75%、1.72%**，相对粗档 Native 单点降低 **4.40%**。这是目前较强的条件性 Native 证据。它使用先前已用的六条受控圆柱，数据保持开发轮次身份。 [实际原件与召回](simulation_replay/issue/receipt.json) · [复放原始得分](simulation_replay/results/physical_leads.csv.gz) · [配对区间](score_signs/simulation/paired.csv)

## 回测符号和时序

圆柱源折外、旧开发、旧数值复放中，有符号回测对逐分量无符号幅值的整窗收益分别为 **1.53%、1.95%、2.53%**，对同能量观测运动为 **1.37%、1.70%、1.84%**。在保留每帧局部矢量范数和整个回测段有符号均值的成对反射重训中，旧开发的完整符号头差异仅 −0.005%，旧数值复放差异 −0.029%。反射真实改变了局部时间方向，旧开发圆柱两档的扰动能量分别为原回测能量的 12.94% 和 28.92%。原回测段有符号均值约占其能量的 74%–77%。证据支持相当一部分用处来自可保持的有符号空间结构，现阶段缺少对正确四步时间顺序的支持。在实测翼型，符号头比无符号幅值头多错 1.08%。 [幅值和反射的全部匹配重训](score_signs/receipt.json) · [实际扰动幅度](context_audit/file_equal.csv)

## 保留两点互补，转向更强的起点

对已学纯历史场和已学 Native-aware 场再做一次固定等权组合，圆柱开发集相对已学纯历史场再降 **2.34% [1.83%, 2.84%]**。同一纯历史场直接与未加新残差的冻结 Native 点等权结合，会多错 **5.72%**。真实 Native 依赖经过学习的场仍提供可用互补。受控圆柱与实测流固耦合遵循不同机制，单独强 Native 点在实测流固耦合仍优于这些组合。 [实际两点和训练源常数](diversity/development/paired.csv)

嵌套源双重留出允许用两个互不重叠的原件折分别拟合权重和检验回撤。条件可靠性在源圆柱相对已经训练的三点常数组合再降 0.85%，但与同能量运动可靠性差异跨零。已用圆柱上，它相对常数组合降 0.71%，比运动可靠性多错 0.15%。已用实测流固耦合比最好的单独 Native 点多错 5.49%。可靠性分支保留为对照。 [严格嵌套源对照](reliability/source_score/paired.csv) · [实发可靠性和失败面板](reliability/development_score/paired.csv)

下一步把已学纯历史场作为新的加回点，测量超出强真实混合的 Native 依赖。六组两折排除模型已补齐，使每个外层折的训练特征也能剔除该外层折的真实标签影响。当前正向结论限定在已用工况和经过匹配的参照。确认数据维持封存。 [下轮判别](NEXT_HISTORY_ANCHOR.md) · [六组排除训练回执](nested_pair_bank/index.json)

## 复现与图

```bash
source env.sh
export OPENBLAS_NUM_THREADS=1
python blend_data.py
python source_references.py
python fit_blend.py --seeds 42 7 109
python blend_data.py --kind development
python fit_blend.py --seeds 42 7 109 --deployment
python fit_history_action.py
python fit_history_action.py --deployment
python fit_sign_controls.py
python fit_sign_controls.py --deployment
python score_blend.py --seeds 42 7 109 --include-history
python score_blend.py --kind development --seeds 42 7 109 --include-history
python replay_sim.py
python score_signs.py
python audit_context.py
python audit_after_history.py
python learned_reliability.py
python complete_nested_pairs.py
python plot_state.py
```

单次发报命令为 `python infer_blend.py observed.pt issued.pt --rate 2 --seed 42 --arm signed`。用 `history_signed` 发出完全观测的同架构控制。模型和指标已登记，真实速度缓存保留在工作环境。全部曲线使用真实 20 帧值，图幅为 1500×600。 [开发圆柱 20 帧 MSE](curves/development_numerical_cylinder_numerical_cylinder_pooled_mse.png) · [相对 Native 修正率](curves/development_numerical_cylinder_numerical_cylinder_pooled_correction.png) · [逐帧数据](curves/all_leads.csv)
