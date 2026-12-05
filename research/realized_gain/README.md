# 从成熟收益选择 DiPred 在线修正

[实验结果](REPORT.md) · [源内选择配置](config.json) · [锁定系数](results/lock.json) · [数据与权重来源](results/provenance.json)

## 两个预测任务

主实验每次用最新真实 20 帧发布未来 20 帧。所有方法共享一次冻结 DiPred 的原始发布。P0 是冻结完整 3×3 岭，P1 是此前锁定的同足迹在线岭，P2 是已有自由直接在线修正。P1、P2 都沿用源验证选定的 0.1 步长。各策略独立维护状态，每次完整真值揭示后全部更新，下一窗重新使用真实历史。权重横跨两个通道、20 个提前量和全场网格。独立的 20→200 实验从 20 个观测帧出发，途中只使用模型自己的预测。完整块回灌每次保留全部 20 帧，逐帧回灌每次只发第一帧并滑动历史一格。两项任务分别记录和评分。

[源角色与轨迹](results/data.csv) 覆盖 81 条去重后的历史轨迹。源训练 47 条、10 个 Re，源验证 10 条、2 个 Re，开发和原测试各 12 条、3 个 Re。四组 Re 互斥。原始 u/v 的 64×128 网格按步长二下采样到 32×64，时间间隔 0.02；误差以原文件速度单位的平方计，未假定 SI 标定。DiPred 主干训练仅用源训练文件前 200 帧，本轮从这些文件的第 200 帧索引开始，其他队列从索引 40 开始。同一源训练文件曾用于冻结候选拟合，故源训练内的模型拟合损失可能乐观；源验证和外层整工况留出。沿用原检查过的重复样本排除。两个外层均已在历史开发中使用。

## 发布与揭示

每个源窗先缓存 P0、P1、P2 的 float32 场并计算 SHA-256，随后读取下一窗 HDF5 真值。外层重用已锁定的独立候选原始发布，重新验证真实历史、主干和两个来源发布带的哈希。权重由 `Control.issue(flow,q)` 给出，此接口无当窗目标；写盘并哈希所有候选和混合场后才读取真值、按存档内容评分，调用 `reveal(a)` 完成反馈。下个窗复用刚揭示的真值。跨文件创建全新控制器。用于独立审计的回读不会调用预测器。

以 P0 为原点，D 的两行是 P1−P0、P2−P0。发布前求 Q = DDᵀ/N，揭示后计算 a = 2D(y−P0)/N。给两个修正分配权重 w，剩余权重给 P0，净收益为 aᵀw−wᵀQw。单专家净收益为 aₖ−Qₖₖ。全局、每轨迹和每窗的目标可见诊断只使用源文件，枚举三条边及可行内部驻点。固定缩放只在 P0–P1 线段选择，固定凸组合在整个三角形选择。部署权重统一锁在源验证。接近奇异或候选相同的冷窗也适用。

## 控制器及对照

- 经典 Bernstein Online Aggregation (BOA) 从均匀分布开始。每窗用三个已发布候选的损失减去其权重平均，以源训练的平均候选更新能量 U 归一。令 z 等于归一超额损失乘学习率，下一次未归一对数权重为 γ log w − z − z²。源验证单独在 γ=1 中选学习率得到经典臂，也从预设 η、γ 网格中选择允许折扣的臂。均匀权重为关闭更新对照。
- 前缀凸组合（stack）只用已揭示窗的累计 a 和 Q，精确最小化历史组合误差。二次正则将两个修正权重拉向各 1/3，强度从 0.1、1、10 乘 U 中源选。初值权重均匀。所有候选同时反馈，成熟后的 Q 交叉项可以区分同向和互补修正。
- 学习式权重由两个线性 logit 加固定零基准 logit 作 softmax，直接最小化上述实际物理组合风险，训练时文件等权，用确定性 L-BFGS。输入按源训练统计标准化后逐项 tanh 限幅；同一表示另拟合一个岭读出预测两个单专家净收益，单独评价其符号和量级。项目配置最初描述为先预测对齐再求最优组合，实现使用任务允许的直接风险目标，岭回归保留作诊断。正则候选和数据划分沿用原配置。
- 当前条件包括两通道的均值、标准差、末帧均值、时间及两个空间方向增量的 RMS。成熟历史包括年龄、最后一次和累计平均的两个净收益、两个 a、三个 Q 元素（经 asinh 缩放），以及正收益历史比例。当前分歧使用两个 Q 对角元素和归一交叉项。分别跑 flow、history、两者各加 Q，以及两者加 Q 的 both。both_no_feedback 使用相同权重、当前描述、Q 和年龄，将成熟历史特征保持在冷启动值。根据真实时间顺序回放训练和评价，控制器系数一经源验证锁定就固定。没有 Re 输入。
- 表示延长采用原 B/C 训练和选点代码，种子 42，配对从同一初始化重放至 1600 步，保留每 100 步源验证选择。在原 800 步没有 Adam 状态存档，故同时核验原预算内的评分。记录每个源验证文件的完整 Gram 特征值、有效自由度、特征范数、更新 A/Q 和暖窗物理 MSE。

## 复现及数据落点

在仓库根目录、具有 CUDA 及原始 HDF5 挂载的环境执行。使用已发布的源主干带、源岭系数和外层候选场；重建方法见 [reset_innovation](../reset_innovation/README.md)、[causal_amplitude](../causal_amplitude/README.md)、[solver_features](../solver_features/README.md)。自主滚动另需 [cross_backbone_residual](../cross_backbone_residual/README.md) 的锁定读出及先前归档。Python 依赖还包括 SciPy、pandas、h5py 和 matplotlib。

```bash
source env.sh
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
p=research.realized_gain
python -m "$p.data_audit"
python -m "$p.extension"
python -m "$p.extension" --verify
python -m "$p.source"
python -m "$p.oracle"
python -m "$p.train"
for role in dev test; do
    python -m "$p.evaluate" "$role"
    python -m "$p.evaluate" "$role" --classic
done
python -m "$p.summarize"
python -m "$p.diagnostics"
python -m "$p.rollout_replay"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q research/realized_gain/test_protocol.py
```

源、外层的逐窗损失、权重、a/Q、已揭示目标哈希和逐通道逐帧物理评分在 results；外层逐文件明细位于 [raw](results/raw)。组件 total、mean、dynamic 分别为总误差、窗均值误差、去窗均值动态误差，increment 沿用原评价方式，首帧相对零误差求差。前缀累计伤害以每条轨迹各窗 MSE 为单位求和。轨迹配对区间用 5000 次文件重抽样，未把帧、格点或同 Re 下的轨迹当作独立新工况。源与外层 float32 发布场在本机仓库的 `.cache/realized-gain/{source,issued}`，大型像素场保留在共享存储；Git 提供回执、原始评分、控制器和重建代码。独立重发的自主轨迹与 `.cache/cross-backbone-residual/{rollout,rollout-trained}` 的原发布逐值核对。

[源候选诊断](results/source-oracle.csv) · [选择路径](results/selection.csv) · [整轨迹比较](results/paired.csv.gz) · [成本](results/costs.json) · [回读审计](results/audit.json) · [自主滚动回执](results/rollout-receipts.csv)
