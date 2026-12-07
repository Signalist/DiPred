# 20→20 Native 时序贡献与真实原件覆盖

冻结真实发布预测 V 和原生 DiPred，首轮对照支持明确但有范围的结论。只重训显式查询后，两个训练条件留出中段仍受益于正确的物理顺序，并且效果不能只由窗均或查询能量解释。三条新误差状态机制和分组梯度未建立独立优势。按相同物理早晚端点增加已有拟合原件，显著减小了新神经头相对 V 的退化。独立确认仍封存。

## 固定 V 后的 Native 时序对照

在相同原始文件、更新量、初始权重、合法输入及训练目标下，只替换新增头的两个 Native−H 查询通道。保留冻结原始正序权重。下表是三种子第 480 步，逐原件配对、0.02 和 0.04 秒等权的完整 20 帧物理 MSE 降幅。方括号是原件区间，原表另有 Reynolds 组区间。

| 正序相对匹配替代查询 | 较宽激励端点 | 较宽激励中段 | 原激励中段 | 原激励端点 |
|---|---:|---:|---:|---:|
| 倒序 | +1.15% [0.52%, 1.76%] | **+2.52% [2.00%, 3.32%]** | **+1.55% [0.71%, 2.32%]** | +0.69% [−1.35%, 2.42%] |
| 逐块反射 | +0.41% [−0.95%, 2.08%] | **+1.76% [1.21%, 2.74%]** | **+1.09% [0.34%, 1.77%]** | +0.78% [−0.58%, 2.14%] |
| 仅保留窗均 | +0.04% [−0.29%, 0.54%] | **+1.41% [0.56%, 2.24%]** | **+0.95% [0.20%, 1.72%]** | +1.13% [0.12%, 1.98%] |

反射保持相当于原网格 8×8 区块内各提前量 Gram，最大数值差为 6.93×10⁻⁸ (m/s)²，窗均最大差 2.98×10⁻⁸ m/s。它检验保幅后空间方向的条件对应。倒序保持整体一帧和四帧增量能量，打破帧索引对应。其判断来自匹配训练的预测 MSE。

把快窗偶数帧和慢窗前十帧逐元素配到同一实际目标，重新计算共同 0.04 秒网格的去均及增量误差。较宽激励中段的正序相对倒序整窗共同目标 MSE 低 **2.23%**，去均低 **3.07%**，相同物理 lag1 和 lag4 低 **2.17%** 和 **3.09%**，均有两类区间支持。原激励中段共同 MSE 低 **1.83%**。同一直接头在原激励端点仍比 V 高 **11.42%**，保留该反例。 [完整帧物理比较](score/42_7_109/paired.csv) · [相同物理时刻](common_time/42_7_109/paired.csv) · [窗口共同内容核验](common_time/42_7_109/physical_pairs.csv) · [查询数值不变量](fit/42/query_invariants.csv)

## 三种误差状态和训练方向

- **相邻帧转换。** 使增量由相邻预测边差生成，和同容量直接去均有完全相同的可达空间。种子 42 的较宽中段比 V 低 0.72%，原件区间跨零，比同容量直接去均高 0.60%，比源拟合历史第二方向高 4.20%。原端点比 V 高 5.36%，有符号回测比仅幅值高 0.11%。 [逐帧结果](transition_score/42/paired.csv)
- **相同物理延迟。** 在配对的十个已观测帧上做三个不重叠短回测，再按相同物理间隔检索已发场或合规过去。较宽中段比按帧计时低 0.24%，原件区间跨零，共同十目标差为 +0.004%。比已知时距调换组低 0.63%，但比仅幅值版本高 0.16%，比源历史第二方向高 2.84%。原端点比 V 高 4.79%。 [延迟与共同时间对照](delay_score/42/paired.csv)
- **实测效用门控。** 三个自由速度分支同时处理短观测任务和完整目标窗。用同窗中真实可观测后缀上的实际改进作适应，未来只用于完整 MSE 训练。较宽中段适应组比 V 低 3.39%，与源门控的差约为零，仍落后源历史第二方向。原端点比 V 高 6.69%，与只用源门控的差小。 [匹配门控](routing_score/42/paired.csv) · [实测有效度和各臂权重](support_routing/42/gates.csv)
- **Reynolds 分组梯度。** 在后 320 步，平均模型约 47.5% 的实际分组批次梯度内积为负，混组投影模型约 36.3%。范数匹配后，分组投影相对同批平均梯度四面板改善不足 0.22%，原端点约 0.02%。MSE 仍比 V 高 3.80%。训练中有冲突，当前两组对称投影没有改变留出结论。 [梯度核算](group_gradient/42/grad_summary.csv) · [真实预测对照](gradient_score/42/paired.csv)

相邻预测查询保留了不同于静态场的可用信息。当前三种误差状态均需同时通过真实 V、强经验/源拟合比较和自己的匹配消融，按目前结果不能进入独立确认。实例适应用同一批学习到的自由速度分支在当前观测内测效用，FFORMA 则以源训练的时间序列特征映射到候选权重，ICON 使用已有示例提示算子。本项目只记录这些相邻设定，以当前实际物理预测比较为结论来源。 [FFORMA](https://robjhyndman.com/publications/fforma/) · [ICON](https://arxiv.org/abs/2304.07993) · [PCGrad](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)

## 同一端点增加合法训练原件

从早已用作训练的同几何归档重放 28 条原始原件、224 个既发窗口。名单与现有开发原件及封存清单互斥。按已保存观察、Native 和空间中点重放真实 V 与 H，正式重放 0 次 Native 调用。只有两倍率各一次在线核验共用 8 原生步，重放最大 RMS **3.44×10⁻⁵ m/s**。签发后核对原真值逐窗哈希，6,720 个新增登记物理帧和旧四面板、其他旧边界均无精确交集。它们都属于已有训练数据。两批共同的结束索引 38、956 被用于匹配训练。跨原件宽覆盖在三个外折由 9、10、13 条增至 37、34、33 条。每臂同样 480 更新，每步取四文件及各两个时距。 [档案登记](older_sources/registration.json) · [签发](older_sources/issue.json) · [原始真值内容核验](older_sources/target.json) · [训练名单与时钟](larger/42/source_counts.csv)

三种子 480 步完整 20 帧结果如下。配对按照原始文件重采样，各模型使用一致的预测网格、源拟合预算和评估窗。

| 比较 | 较宽激励端点 | 较宽激励中段 | 原激励中段 | 原激励端点 |
|---|---:|---:|---:|---:|
| 扩大覆盖空回测相对当前覆盖空回测 | +7.21% | +4.55% | +9.95% | **+10.18% [4.32%, 16.64%]** |
| 扩大覆盖有符号相对同覆盖空回测 | +0.27% [0.01%, 0.57%] | +0.21% [0.02%, 0.39%] | −0.17% [−0.38%, 0.04%] | +0.01% [−0.33%, 0.33%] |
| 扩大覆盖有符号相对 V | +2.70% [0.78%, 5.00%] | +2.56% [1.50%, 3.54%] | +0.42% [−1.38%, 1.73%] | −1.10% [−3.30%, 0.43%] |
| 扩大覆盖有符号相对源拟合历史第二方向 | −1.53% [−3.92%, 0.42%] | −2.15% [−3.04%, −1.27%] | −1.25% [−2.41%, −0.31%] | −1.18% [−2.03%, −0.35%] |

种子 42 的等原件数多组对照比当前覆盖在原端点、中段分别低 6.70% 和 6.11%，而较宽激励端点、中段的原件区间跨零。等量组在较宽激励两面板均落后于扩大全量约 5%。这只能分出本次分层抽样下的不同效果，不能估计任意原件子集的样本量曲线。当前有符号状态在较宽工况只产生小幅增量，整体优势仍无法超过强竞争控制。 [三种子配对](larger_score/42_7_109/paired.csv) · [扩大覆盖完整 MSE 曲线](larger_score/42_7_109/broader_middle_1_mse.png) · [等量多组配对](equal_count/paired.csv)

## 复现与合法入口

```bash
source env.sh
for seed in 42 7 109; do python fit_native_order.py --seed "$seed"; done
python score_native_order.py --seeds 42 7 109
python compare_common_time.py --seeds 42 7 109
python fit_transition_correction.py --seed 42
python score_transition_correction.py --seeds 42
python fit_group_gradients.py --seed 42
python score_mechanism_refits.py gradient
python physical_delay_correction.py --seed 42
python score_mechanism_refits.py delay
python fit_support_routing.py --seed 42
python score_mechanism_refits.py routing
python archive_older_sources.py issue
python archive_older_sources.py target
for seed in 42 7 109; do python fit_larger_sources.py --seed "$seed"; done
python score_mechanism_refits.py larger --seeds 42 7 109
python fit_equal_source_count.py
python issue_order_corrector.py observed.npy forecast.npy --mode expanded_support --seed 42 --rate 2
python issue_order_corrector.py --audit transition physical_delay support_routing expanded_support
```

输入为 `[2,20,32,64]` 的物理速度，预测返回相同布局的未来 20 帧。两个真实时距的四个候选在在线审计中各共享一个冻结主干预测，每窗四次原生去噪，共 8 步，最大 RMS **7.09×10⁻⁶ m/s**。本次读出计时约 39–108 ms，含同窗另一方法并发与冷启动影响的端到端基础时延约 1.98–2.63 秒。所有正式拟合和评分共用缓存，共记录 56,160 次训练更新。完整逐帧 MSE 和相对 Native 修正率曲线均用 20 个实际值，图幅 1500×600。 [独立入口核验](online.json) · [真实单样本计时](online.csv) · [原端点全帧曲线](score/42_7_109/original_endpoints_1_mse.png)
