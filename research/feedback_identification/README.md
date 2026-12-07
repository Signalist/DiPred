# 整窗反馈下的观测条件化修正

[研究结论](REPORT.md) · [固定协议](eval_protocol/protocol.md) · [文件角色与上游哈希](eval_protocol/manifest.json) · [控制器测量记录](experiments/ledger.json) · [模型冻结单](experiments/frozen.json)

## 部署

从 DiPred 根目录导入。每条轨迹新建实例，种子与提供 Fprior 的上游一致。H 和 Fprior 是原部署链在物理尺度的 NumPy 数组，形状分别为 [1,2,20,32,64] 与 [1,10,2,20,32,64]。上游先由冻结 P20 自主生成 B200，再顺次应用强 SimpleRes、冻结 map 和 output_calibration 的 prior。全部输出在窗口内开环，下一窗重新读真实 H20。上游也必须在完整揭示后更新。

```python
from research.feedback_identification.predict import FeedbackCorrector

corrector = FeedbackCorrector(seed=42)
issued = corrector.issue(H, Fprior, issue_time)
# Archive the whole issue, then wait for all 200 observed frames.
corrector.reveal(Y200, observed_through=issue_time + 4.0)
```

冷窗逐位返回 prior。以后用刚成熟 200 帧前半学习六维线性推进，对后半的真实波动计算每通道解释比例，截到 [0,1]。全窗再辨识一次推进算子，乘以冻结的训练组合权重与上述比例，与当前 Fprior 混合。支持集预测与下一窗预测以各自末帧的坐标初始化。方法只读取一个成熟窗口，无需工况名或上网训练。无 B 对照直接发出六维模型自身的速度场。

## 重放

- 工具检出、环境和 Git 版本见 [tooling.md](experiments/tooling.md)。相同 DY 父缓存位置可用 `DIPRED_SOURCE_CACHE` 指定。所有程序从仓库根目录运行，设置 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`。
- 复算某一探索候选时，用该次控制器事件的 trial commit 建立干净工作树，运行 `python -B research/feedback_identification/eval_protocol/evaluate.py explore`。其最后一行是实测 JSON。对候选执行同入口的 `guard`，可检查轨迹角色、首帧、总体和评分恒等式。基线使用首次 run 的起点。控制器的完整 init 参数由各 run.json 保存。
- 留出重放入口是 `experiments/outer.py confirm` 或 `final`，使用封存的四份实现，读取冻结 checkpoint。一个模型参加选择，另三个为均值、无门和无 B 对照。原始实发数组按 float32 [issue,time,channel,2048] 追加；回执带 offset 和 SHA-256。训练及验证方法可从候选提交复建。
- [探索接入](experiments/integration/history.tsv)、[无门试验](experiments/ungated/history.tsv)、[可靠性试验](experiments/reliability/history.tsv) 均附原控制器的 TSV、HTML 和事件、逐次命令日志。封存副本从上游导出，活动运行目录由上游 archive 归档。
- [逐轨迹及逐帧结果](experiments/outer) 同时提供每个种子和通道。measurements/ 中的 lead.npz 对应 receipts.csv.gz 顺序，轴为 [发出记录,2,200]，保存候选与主参照两列。outer/frame-channel.csv.gz 保留外层每种方法逐窗、逐通道、逐帧的物理误差。
- `experiments/postprocess.py <sources.json>` 汇总存档和父基线及绘图；`experiments/project.py <sources.json>` 统计均值、缩放及正交动态贡献；`experiments/confidence.py` 与 `experiments/summary.py` 生成可靠性、配对区间与种子表。sources.json 的 confirm、final 值是方法到本机实际结果目录的映射。发布时的路径见 [outer-sources.json](experiments/outer-sources.json)。
- `experiments/release_check.py` 重新读取每份留出实发场并对标签重算。`experiments/deploy_check.py` 比对正式 API 的跨窗输出和错误时钟处理。`experiments/bench.py` 单列 CPU 发出耗时。
