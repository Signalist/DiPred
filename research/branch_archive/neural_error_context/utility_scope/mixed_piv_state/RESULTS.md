# 实测监督覆盖与空间状态的等预算对照

固定一次原生 DiPred 20→20 发报、四次去噪及现有强组合，用同采样间隔的实测受控圆柱替换四分之一的源训练抽样。三个种子的单状态头在两个既有实测组外面板中分别比同预算纯数值单状态低 **11.11%** 和 **11.51%**。单种子纯数值重采样对照未复现此收益。两个面板的最强已发布实测专用头仍领先。混合训练同时损害了多类旧工况，扩展面板的重置重训又消除了自由递推的整窗优势。目前证据支持实测监督覆盖对同设施转移的价值。

## 数据与等预算改变

- 实测训练池是已发行的 120 个窗口、30 条原件、10 个 Reynolds 组。原面板 64 个窗口、16 条原件、6 组，扩展面板 32 个窗口、8 条原件、4 组。沿用四个组外折，每折两组或四组完整排除。实测分母先在原件内平均，再对原件等权。实测区间以整组重采样。数据有使用史，仍属开发证据。
- 数值受控圆柱与实测的两个物理采样间隔均为 0.02 和 0.04 秒。相邻抽帧档的历史端点及重叠目标帧在实测张量上完全一致。批准的本地速度档案经核验无精确投影帧重合，8×8、步长 4 的去均归一局部块也未出现满足阈值的重复轨迹。该局部核验覆盖当前投影与对齐方案，未知预训练来源及任意重新投影仍缺证据。
- 每次更新有八个槽位。半剂量替换一个受控数值槽，全剂量替换两个，保留原有采样档位、其余六个槽、随机初始化、优化器和完整 1440 步。监督取实际未来速度，风险尺度由各自合格训练原件的固定参考误差确定。纯数值重采样同样替换两个槽，先选组再选原件和窗口。若上一槽已使用该组唯一合格原件，只从仍有可选原件的组重抽。两槽不得来自同一原件。
- 两种头各有 19,616 个可训练参数，共用过去 20 帧和冻结预测。旧原面板及扩展面板用于种子 42 的剂量选择，随后种子 7 和 109 同时复核两种头。旧开发和复放用于压力测试。本轮训练和评价均复用已有原生缓存，新增去噪为零。

[协议](PROTOCOL.md) · [剂量选择与重采样](RESAMPLE.md) · [物理时钟](data_audit/clock_by_medium.csv) · [分组](data_audit/groups.json) · [内容排重](data_audit/receipt.json) · [冻结特征重建](bridge/receipt.json)

## 三种子完整 20 帧物理 MSE

降幅为相对表中参考的配对物理 MSE 变化，负值表示多错。单状态的绝对 MSE 为原面板 0.001456、扩展面板 0.001578 m²/s²。

| 参考 | 原面板 | 扩展面板 |
| --- | ---: | ---: |
| Native DiPred | +31.88% | +31.12% |
| SimpleRes 重训 | +31.51% | +30.01% |
| 已发行强直接读出 | +32.16% | +30.27% |
| 固定强组合 | +8.87% | +10.66% |
| 纯数值单状态，同预算 | **+11.11%** | **+11.51%** |
| 混合同容量并行，同预算 | +2.75% | +6.57% |
| 已发行实测固定强点 | −13.09% | +1.30% |
| 已发行实测训练 motion 头 | −19.52% | −4.04% |

混合单状态相对纯数值单状态的 Reynolds 组配对 95% 区间分别为 [9.18%, 13.87%] 和 [9.34%, 16.11%]。相对混合并行头为 [1.68%, 3.97%] 和 [5.13%, 8.57%]，区间分别涵盖 6 组和 4 组。与实测 motion 头的扩展面板配对区间为 [−8.44%, 2.11%]。最强实测专用头的锚点和训练来源与本轮头不同，因此该比较是完整预测方法的比较。种子 42 的混合单状态相对纯数值重采样低 **12.34%** 和 **10.73%**，而纯数值重采样相对原纯数值单状态多错 0.83% 和 0.33%。

[逐原件、种子和提前量评分](scores/repeat/measured_original/paired.csv) · [扩展面板](scores/repeat/measured_expanded/paired.csv) · [数值重采样](scores/resample/measured_expanded/paired.csv) · [绝对量纲](scores/repeat/measured_original/absolute.csv)

## 动态、状态依赖与失效

相对纯数值单状态，混合单状态的首帧降幅为 −0.19% 和 +0.20%，前五帧为 +5.31% 和 +4.42%，末五帧为 +11.60% 和 +12.05%。去窗均动态误差降低 7.45% 和 6.55%，lag1 降低 1.54% 和 1.29%，lag4 降低 3.89% 和 3.61%。把整窗 MSE 降幅拆分成共同分母下的贡献，窗均误差改善贡献 6.45 和 7.98 个百分点，去窗均动态贡献 4.66 和 3.53 个百分点。预测波动能量从 0.000500 增至 0.000619、从 0.000437 增至 0.000529，实测对应 0.001575 和 0.001389。波动相关由 0.566 升至 0.596、由 0.537 升至 0.576。动态改善与更接近真实的波动幅度同时出现。

在首种子表现较强的扩展面板上追加匹配机制对照。同权重逐帧重置使误差增加，自由递推相对此重置低 9.16%。切断跨步梯度重训后，自由递推仍低 6.25%。允许每步重置后按原预算重训，重置头的整窗 MSE 则比自由递推低 **0.28%**。真实状态可影响已学模型，重训对照显示持久状态对该组的整窗预测收益可被替代。这里仅完成一折一组优化种子的探索性机制检查。

混合头相对同一纯数值单状态，在四折留出的数值受控圆柱多错 7.58%，普通数值圆柱多错 5.63%，数值流固耦合多错 1.51%。旧实测翼型和实测流固耦合分别多错 12.99% 和 6.65%。旧实测翼型相对冻结强组合多错 20.00%，也比经验组合多错 5.55%。源中的数值翼型只有约 0.36% 收益，旧数值复放中为 1.10%。固定混合头的收益取决于工况。

[窗均与动态分解](summary/window_and_dynamic_contribution.csv) · [状态重训及原始评分](state_mechanism/receipt.json) · [四折数值留出](scores/repeat/source_released/paired.csv) · [旧开发压力](scores/repeat/development/paired.csv) · [旧数值复放](scores/repeat/simulation/paired.csv)

## 复现与实施

每个拟合运行 1440 更新，各保留 480、960 和 1440 检查点，状态干预只保留 1440。全阶段 50 次拟合、72,000 次更新。第一步零增量，下一步实测到编码、初态、状态转移的有效梯度。逐步记录物理 MSE、分帧段损失、修正能量、状态方差、梯度和秒数。发布入口输入有限的 [N,2,20,32,64] 已观测物理速度，在线沿用已有四步发报，输出冻结强点、修正与最终预报。两个混合头的独立读出在同一旧实测缓存的逐帧物理 MSE 与训练评分之差小于 1.2×10⁻¹¹ m²/s²。本次复放没有重新发行在线 DiPred，在线原生路径由上一轮真实发报验证。首轮预检中，本地缓存的受信时间戳元数据触发 PyTorch 严格加载失败。改为校验 SHA 后加载该已知缓存。纯数值重抽在编号为 2 的折遇到单原件组的空集合，补齐该分支后从尚未拟合的折继续。

[完整核验](verification.json) · [独立入口](infer_mixed_piv.py) · [缓存一致性](inference_cache.json) · [训练耗时](training_seconds.csv) · [逐帧物理图，原面板快档 MSE](figures/measured_original_rate1_mse.png) · [相对 Native 修正率](figures/measured_original_rate1_correction.png) · [单原件组失败日志](resample_initial_fold2.log)

    (source measured_archive_env.sh && python export_mixed_piv.py)
    source env.sh
    python piv_bridge.py
    python audit_mixed_piv_data.py
    python fit_mixed_piv.py --seed 42
    python fit_mixed_piv.py --seed 42 --deploy
    for seed in 7 109; do
      python fit_mixed_piv.py --seed "$seed" --dose full
      python fit_mixed_piv.py --seed "$seed" --dose full --deploy
    done
    python numeric_resample.py
    python diagnose_mixed_state.py
    for scope in source_released measured_original measured_expanded development simulation; do
      python score_mixed_piv.py --scope "$scope"
      python score_mixed_piv.py --scope "$scope" --seeds 42 7 109 --doses full --label repeat
    done
    for scope in source_released measured_original measured_expanded; do
      python score_mixed_piv.py --scope "$scope" --label resample
    done
    python plot_mixed_piv.py
    python summarize_mixed_piv.py
    python infer_mixed_piv.py --cache-smoke inference_cache.json
    python verify_mixed_piv.py

真实在线入口为 `python infer_mixed_piv.py observed.pt prediction.pt --architecture one_native --dose full --rate 2`，仍只产生一条四步 DiPred 轨迹。新增头的推理计算结构与上一轮相同。上一轮相同设备的缓存单样本预热延迟为并行 0.76 ms、单状态 2.09 ms。本阶段只重新核查新权重读出一致性。

## 已开封跨设施回放

固定第 3 折三种子，把同一个混合头回放到 5 条旧 Poitiers 原件的 35 个单窗。实际帧间隔约 0.1 秒，沿用旧档案的 0.036 秒源等效时钟与较慢的模型采样档位。逐帧按档案的有效测速掩码评估，700 条 Native 逐帧 MSE 和有效面积与旧结果完全一致。回放只复用过去观测及已发预报，真实测量另行评分。

混合单状态为 0.000835 m²/s²，相对纯数值单状态低 1.70%，五原件配对区间为 [−0.85%, 5.21%]。相对固定强组合多错 0.49%，相对既有岭回归多错 9.77%。相对 SimpleRes 重训低 35.97%，但同设施实测监督的两位数收益在这里明显减弱。这个场地已被开发使用。

[跨设施配对](poitiers/paired.csv) · [掩码逐帧 MSE](poitiers/poitiers_mse.png) · [相对 Native 修正率](poitiers/poitiers_correction.png) · [原预测与掩码核验](poitiers/receipt.json)

    (source measured_archive_env.sh && python stress_poitiers.py export)
    (source env.sh && python stress_poitiers.py predict)
    (source measured_archive_env.sh && python stress_poitiers.py score)

## 定位混合训练代价的梯度预检

在四折合格训练原件上，按相同物理采样间隔和共同 Reynolds 组计算数值与实测原件等权梯度。纯数值检查点的八个分折采样格中七个整体梯度夹角为钝角，中位余弦 −0.387。混合检查点有五个，中位余弦 −0.233。混合检查点的两个域在等混合方向上仍有正的一阶下降量。局部目标有相抵，但这次离线预检未建立它对完整训练退化的因果解释。下一项保留每个样本槽和权重，固定预算对比普通共享更新、风险尺度调整与匹配容量的可观察条件特化。

[原件和分层梯度](supervision_gradients/receipt.json) · [分折及层级统计](supervision_gradients/mean_gradient.csv)

    python audit_supervision_gradients.py
    python verify_mixed_piv.py
