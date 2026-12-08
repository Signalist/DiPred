# 观测上下文条件化空间状态写入

在冻结 DiPred 与强组合点上，将已有合法观测上下文加到每步状态写入的因果前缀摘要。三种子加法头相对同样本、同容量和同预算的混合共享状态头，在普通数值圆柱留出和既有实测原面板的整窗物理 MSE 分别降低 **5.05%** 和 **2.57%**。相对各自最强的纯数值和实测专用预测尚无一致优势。方向匹配重训进一步显示，数值工况确实从额外的 Native 查询方向获益，实测两面板暂缺同方向的收益。

## 相同训练条件下改变状态写入

锁定同一次冻结主干四步发报、同一强组合点、全 20 帧监督和 1440 次 AdamW 更新。三种试验各用 19,616 个可训练参数，输入的已观测过去和预测均一致。局部加法把现有观察编码加到状态转移的前缀摘要。局部乘法使用该编码缩放摘要，空间反射乘法在同一图内反射两轴，保留上下文的全部值和真实初态。解码器始终获得原始前缀摘要与当前帧。训练样本、原件分组、风险分母、优化器和初始权重逐项匹配既有混合监督。没有额外的观测、规则门控、部署模态标签或新增主干调用。特征级调制已有 FiLM 等先例，这里的实证主张限于特定状态写入条件与配对结果。 [协议](PROTOCOL.md) · [工作近邻](SOURCES.md) · [核验](verification.json)

种子 42 的乘法头在原实测面板上较混合共享状态头低 2.47%，扩展面板低 1.43%。反射乘法的对应降幅为 0.32% 和 1.41%。扩展面板在这个对照中几乎无法区分空间匹配与错配。加法头在种子 42 的原实测和数值普通圆柱显示了更明确的实用收益，因此复核种子 7 和 109，同时重复原位乘法。反射乘法保留为单种子机制筛选。 [首轮实测原面板](scores/pilot/measured_original/paired.csv) · [首轮扩展面板](scores/pilot/measured_expanded/paired.csv)

## 三种子整窗风险与动态

正数表示相对列中参照的物理 MSE 降低。主指标为每条原件等权的完整 1–20 帧。

| 队列 | 相对强混合共享状态 | 相对同容量混合并行 | 相对纯数值单状态 | 相对已发行实测 motion 头 |
| --- | ---: | ---: | ---: | ---: |
| 普通数值圆柱，留出 | **+5.05%** | +6.64% | −0.30% | |
| 数值受控圆柱，留出 | −0.20% | −0.73% | −7.80% | |
| 数值翼型，留出 | +0.03% | −0.40% | +0.38% | |
| 数值流固耦合，留出 | −0.55% | −1.10% | −2.07% | |
| 既有实测原面板 | **+2.57%** | +5.25% | +13.39% | −16.45% |
| 既有实测扩展面板 | +0.52% | +7.06% | +11.97% | −3.49% |

相对混合共享状态，普通数值圆柱原件配对 95% 区间为 [4.32%, 5.99%]，原与扩展实测面板的 Reynolds 组配对区间分别为 [1.98%, 3.15%] 和 [−2.98%, 4.84%]。原实测三种子降幅分别为 3.86%、1.01%、2.81%。两个实测面板的加法绝对风险为 0.001418 和 0.001570 m²/s²，相对 SimpleRes 重训低 33.27% 和 30.37%，相对原生低 33.63% 和 31.48%。原实测头仍明显落后于在同设施实测训练的专用模型。

普通数值圆柱在留出中相对共享状态的前五、末五、去窗均动态和 lag4 分别改善 1.87%、6.26%、4.99% 和 4.79%，首帧退化 2.84%。旧数值复放普通圆柱较混合共享状态低 4.08%，与纯数值头接近，后者差值为 +0.07%。原实测面板的去窗均动态误差下降 1.74%，窗均误差下降 4.11%，首帧退化 1.17%。扩展面板的 1 帧与 4 帧增量误差略升。加法主要改善部分后程，尚未缓解首帧。动态和幅值原始表保留每条轨迹、随机种子及全部指标。 [数值组外](scores/repeat/source_released/paired.csv) · [实测原面板](scores/repeat/measured_original/paired.csv) · [扩展实测](scores/repeat/measured_expanded/paired.csv) · [原件物理量](scores/repeat/measured_original/files.csv.gz) · [旧数值复放](scores/repeat/simulation/paired.csv)

## 隔离已观测回测与 Native 查询

种子 42 保留原真实初态和同一已训练权重，分别干预每步额外的加法输入。在两个旧实测面板中，反射空间位置使对齐头分别低 13.38% 和 15.24%。只在该通路取绝对值，对齐低 4.83% 和 5.75%。倒序四个支持片段，幅度只有 0.08% 和 0.28%。这说明模型依赖已有上下文，并给初步影响位置。允许从头用无符号场重训后，有符号头在原实测面板反而多错 1.43%，扩展面板低 0.73%，后者区间跨零。与等范数普通观测运动相比，有符号头多错 1.16% 和 0.41%。两者配对区间均跨零。现有证据缺少回测符号和时间次序的独立预测增益。 [同权重干预](write_dependency/measured_original/paired.csv) · [同预算签名输入重训](support_scores/measured_original/paired.csv) · [扩展面板重训](support_scores/measured_expanded/paired.csv)

固定原组合点、近等范数输入、全部训练尺度及状态写入，另训一个采用两个真实纯历史预测之间方向的加法头。逐提前量保留 Native 查询原来的空间二分量位移范数，实测新历史点仅应用到缓存的已观测输入。Native 方向相对此对照在普通数值圆柱低 **8.30%** [6.87%, 10.08%]，数值受控圆柱低 1.31%，数值翼型低 6.11%，数值流固耦合低 17.62% 且配对区间较宽。两组旧实测面板反而分别多错 1.88% 和 2.59%，区间包含零。此单种子实验分离的是追加修正的显式 Native 方向作用，锚点和方向范数仍使用原主干。 [方向匹配协议](NATIVE_QUERY_PROTOCOL.md) · [数值方向对照](history_query_scores/source_released/paired.csv) · [实测方向对照](history_query_scores/measured_original/paired.csv)

## 外部压力、成本与复现

旧实测翼型相对混合共享状态改善 5.74%，仍比冻结强组合多错 13.11%。旧实测流固耦合相对冻结强组合多错 9.60%。同一个固定候选在旧 Poitiers 的 35 个实测、掩码窗口中比纯数值头低 0.37%，五原件区间跨零，相对岭回归仍多错 **11.26%**。本轮只使用有使用史的源与旧留出，独立确认保持封存。 [旧开发压力](scores/repeat/development/paired.csv) · [Poitiers 边界](poitiers/paired.csv)

三种子主实验共 35 个头、50,400 次参数更新。符号与观测运动对照 11,520 次，历史方向匹配对照 5,760 次。全部使用真实缓存。原零增量起点和第二步时的梯度均核验。重排缓存批次后同一窗口仍给出同一结果。保持固定组合与初态下，反转后十帧的追加查询不会改变前十帧。单独缓存推理入口核对全部 20 帧。在线入口沿用此前已核验的一次四步调用，未在本轮重发原生轨迹。所有图均为真实 20 点、1500×600。 [缓存推理核验](inference_cache.json) · [普通数值圆柱 MSE](figures/numerical_cylinder_rate1_mse.png) · [原实测 MSE](figures/measured_original_rate1_mse.png) · [原实测相对 Native](figures/measured_original_rate1_correction.png)

    source ../mixed_piv_state/env.sh
    python fit_conditional_writes.py
    python fit_conditional_writes.py --deploy
    for seed in 7 109; do
      python fit_conditional_writes.py --seed "$seed" --arms local_additive local_product
      python fit_conditional_writes.py --seed "$seed" --deploy --arms local_additive local_product
    done
    python fit_additive_support.py
    python fit_additive_history_query.py
    python inspect_additive_write.py
    python score_additive_support.py
    python score_additive_support.py --history
    for scope in source_released measured_original measured_expanded development simulation; do
      python score_conditional_writes.py --scope "$scope"
      python score_conditional_writes.py --scope "$scope" --seeds 42 7 109
    done
    python plot_conditional_writes.py
    python infer_conditional_write.py --cache-smoke inference_cache.json
    python stress_conditional_poitiers.py issue
    ( source ../mixed_piv_state/measured_archive_env.sh && python stress_conditional_poitiers.py score )
    python verify_conditional_writes.py

## 同一受控圆柱几何内的观察条件

用合法过去先在各媒介、面板和采样档内按相对运动或相对已观察回测误差的中位数分层，再按原件计算 Native 方向与纯历史匹配方向的配对效应。0.02 秒原实测面板在相对回测误差低的一半中，Native 方向点估计改善 1.49%，高的一半多错 5.81%。0.04 秒对应 +3.37% 和 −0.71%。较低误差层的区间包含零，两个档的低高层也存在原件重叠。数值受控圆柱在同样按回测分层的四个比较中方向均为正。扩展实测面板缺少可重复的同模式正收益。这个探索性分层为查询可信度提供可直接检验的候选量，尚不足以据此用于分流。

[合法观察量、原件与分层明细](query_conditions/receipt.json) · [原件配对](query_conditions/stratum_paired.csv)

    python audit_native_query_conditions.py
    python verify_conditional_writes.py
