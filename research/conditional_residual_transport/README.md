# 从固定协方差到神经残差传输

[结果与真实案例](RESULTS.md) · [实验日志](EXPERIMENTS.jsonl) · [来源与许可证](SOURCES.md) · [研究决策](DECISIONS.md) · [下一步](NEXT.md)

以 residual-joint-law@3a26fa7 为父版本。在独立工作树中分别复核方法来源、训练条件流、训练有符号表示，主工作树负责二阶矩审计、冻结后的共同评分、独立推理和对照。各实现复用同一环境，本轮未运行外部科研平台或调用付费模型。四个科研流程来源、所选论文和代码的实际提交、路径、许可证和采用范围见 [SOURCES.lock.json](SOURCES.lock.json)。

## 信息流与评分

每个样本为一个两分量、20 帧、32×64 网格的实测历史。冻结 DiPred 权重、通道归一化、单轨迹 sign=0 的四次去噪，以及强直接头。b 由 X 生成，v 由同次特征和 b 生成，e=y−v。两条新路线对同一 e 学习：P 发出 v+d；D 从可分离或独立高斯采 e0，经四个生成时间步的速度场产生 ê，发出 v+ê。条件流的时间与物理提前量相互独立。D 的确定性接口采用固定种子的 32 成员平均，概率评价中按预登记种子另记有限集合均值、成员 MSE、前后段和去窗均误差。原始误差 y−b 的预测修正相应为 (v−b)+ê。

所有学习用 31 个文件 899 窗，源验证 15 文件 60 窗，旧开发和历史各 12 文件 48 窗。模型选择只使用拟合与源验证。无未来真值回填或蒸馏。未引入新数据源和新盲轨迹。旧起点的使用史、原生输入与上游归一化散列见 [父数据清单](../reference_error_states/inputs.json)、[原始字段与分割](../residual_state_20x20/results/cache.json) 和 [实际权重验证](verification.json)。统计先在原始文件内平均起点、查询或抽样重复，再给各文件等权。配对区间取 5000 次文件重采样，条件在固定模型和已有队列上；15/12/12 是文件数。

主任务 D 的评价在训练前固定了六种查询及聚合方式。初筛不查看留出查询作选择。流检查点最终按源验证的固定路径速度 MSE 选步，点预测按源验证的整窗物理 MSE 选步。在旧开发和历史评估前写入了模型、指标代码和配置散列。追加的无学习条件重训只用于反驳条件归因。[假设树](HYPOTHESES.md) · [协议](PROTOCOL.yaml) · [冻结散列](freeze.json)

每查询直接控制先从条件尺度场构造该区域的 RMS；差查询用两块 RMS 平方和开根。训练标签除以该量得到标量训练分布，每个文件总权重相同，每查询各自估计其一维 CDF 和分位。另有线性查询的零均值尺度高斯。它们旨在回答指定统计量；与一个共享场一次回答六个问题的部署能力有区别。各高斯的线性查询通过 wᵀΣw 得到精确方差。共同均值场仅用于中心化审计。新模型、排序控制的主表使用经验集合 CRPS，解析结果和加权直接 CDF 单列。对独立成员的有限集合复核额外给出去掉自配对项的 fair CRPS，未将其用于人为重排的依赖控制。[解析分数](analytic_queries.csv) · [经验分数](ensemble_queries.csv) · [三组噪声与等成员控制](member_repeats.csv.gz)

全场 ES 使用物理场向量的 RMS 距离。八类一阶 variogram score 包含时间、空间、跨分量和倾斜时空间隔；类内取平均，八类等权。各指标只识别相应预测性质。pin95 为 0.95 上分位的 pinball，另存原物理单位查询、物理单位边际，以及通道标准化并按 Re×通道等权的表。5% 和 95% 构成中央 90% 区间。实测覆盖只描述这些文件；旧 XPF 的延迟标签适应未用于本协议。

## 复现与独立发布

在完整工程和父版本真实缓存可用的环境中运行。已发布权重可以直接跳过训练。工作树稀疏时，请令 env.sh 与 error_transfer 路径指向本机既有完整工程的同版本代码。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
cd "$repo_root/research/conditional_residual_transport"
export PYTHONPATH="$PWD/../residual_joint_law:$PWD/../full_field_context:$PWD/../reference_error_states:$PWD/../local_wave_crossings:$PWD/../signed_error_dynamics:$PWD/../local_error_source:$PWD/../observed_wake_modes:$PWD/../residual_state_20x20:$repo_root/Corrector-no-gt:$PYTHONPATH"
python fit_audit.py
python fit_transport.py
python flow_budget.py
python flow_sensitivity.py
python signed_train.py
python signed_eval.py
python signed_alignment.py
for group in base native flow; do
    python evaluate_v2.py "$group" source_selection development historical
done
python flow_null.py
python score_null.py
python score_robustness.py
python runtime_check.py
python native_latency_control.py
python report_tables.py
python verify_release.py
```

verify_release.py 针对分支发布的原始权重散列核验。独立重训的权重序列化字节或硬件浮点差异可能导致散列不同，建议在独立目录重训，保留原始结果与冻结核验。网络的超参、学习率、真实小样本和梯度检查、原始 loss 见 [生成设计](FM_DESIGN.md) 和 [对比设计](SIGNED_DESIGN.md)。评分文件名为方法组、队列、queries 或 fields，各行保留原文件名、工况、起点、成员数。对比读出的逐帧逐带数据另存。运行费用为本机 GPU 实际预算；两臂主流训练均为 2400×8 个窗抽样，约 9–12 秒（缓存载入之后）；对比两臂均为 2400×8，约 7–11 秒。短训练与速度评估不是独立收敛证明。

```bash
python issue.py predict contrast observed.npy point.npy
python issue.py sample correlated observed.npy members.npy --members 32 --seed 42
```

输入只含过去 20 帧的物理速度，接受 [2,20,32,64] 或 [N,2,20,32,64]。点输出保留批维，样本输出为 [K,N,2,20,32,64] 的未来物理速度。未以测试真值选择成员。运行回执包括两个训练缓存路径均指向不存在目录时的 CLI 往返，另按三队列从真实 X 重跑并与缓存上独立计算的查询评分对齐。因 GPU 批量形状及核函数差异，重放速度的最大绝对差约 1.6×10⁻⁵。[推理代码](issue.py) · [核验回执](verification.json) · [交错计时](timing_raw.csv)
