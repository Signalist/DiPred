# 历史一步运动与冻结主干的局部缺陷

[研究报告](REPORT.md) · [训练前假设](protocol.json) · [20 帧物理误差](results/figures/cross-assessment-mse.png) · [20 帧修正率](results/figures/cross-assessment-rate.png) · [真实速度场](results/figures/field.png) · [200 帧回写](results/long/paired.csv)

输入为物理速度张量 `[N, 2, 20, 32, 64]`，通道顺序 u、v。模型输出物理场。训练与推理使用仓库中的冻结 DiPred 权重。下面的命令从仓库根目录执行，本次实测环境使用 A100 80GB、PyTorch、NumPy、pandas、h5py、PyArrow、Matplotlib 和 Pillow。

## 使用发布的修正器

```bash
export PYTHONPATH="$PWD/../Forecast/Runtime/.deps:$PYTHONPATH"
tar -xzf research/history_defect/results/models.tar.gz -C research/history_defect/results
python -m research.history_defect.predict history.pt issued.pt --horizon 20
python -m research.history_defect.predict history.pt issued-closed.pt --horizon 200
python -m research.history_defect.predict history.pt issued-open.pt --horizon 200 --open
```

默认使用跨 Re 训练的种子 42，可用 `--protocol same` 或 `--seed 7` 等参数切换。闭环把整个修正后的 20 帧作为下一次输入；开环保持原生预测路径，对每个发出的块实施修正。预测函数只接收起点 H，每次调用原生冻结主干重新生成 B。训练和离线评估共享已登记的 B。[部署入口](predict.py) · [实测推理回放](results/inference-replay.json)

## 复核发布结果

先按照上一轮说明准备原始 DY 缓存、cross22、foil 和长程缓存。与上一轮共用的原始文件、冻结主干、时间步长 0.02 的物理重采样及环境变量见其 README。基线权重由旧发布包恢复。上述解包指令和下列命令均在仓库根目录运行。[共享缓存来源与重建命令](../residual_mechanism/README.md) · [每条新翼型轨迹和窗口哈希](results/fresh-cache.json)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
tar -xzf research/residual_mechanism/results/models.tar.gz -C research/residual_mechanism/results
python -m research.history_defect.verify
python -m research.history_defect.replay
```

重跑数值实验可在独立检出中执行，以保留发布时的权重和墙钟回执。在该检出中将下列模块的输出目录 `research/history_defect/results` 置为空目录（先保留原目录），新建空目录后运行。保留旧研究的 results 与实际缓存。独立重训后的训练时长和序列化文件哈希可能变化。要复验**已发布**权重则使用上面的复核命令。

```bash
python -um research.history_defect.screen
python -um research.history_defect.panels register
python -um research.history_defect.train cross 42
for pair in 'cross 7' 'cross 109' 'same 42' 'same 7' 'same 109'; do
  read -r protocol seed <<< "$pair"
  python -um research.history_defect.train "$protocol" "$seed"
done
python -um research.history_defect.score freeze
python -um research.history_defect.panels acquire
python -um research.history_defect.score score
python -um research.history_defect.analyze short
python -um research.history_defect.rollout
python -um research.history_defect.analyze long
python -um research.history_defect.persistence
python -um research.history_defect.frame_recheck
python -um research.history_defect.cost
python -um research.history_defect.replay
```

源数据路径可通过 `DY_CACHE`、`MECHANISM_CACHE`、`FOIL_ROOT` 配置；新采集的两条物理轨迹对应的四个窗口合存于 `.cache/history-defect/fresh.pt`。登记需要本地可读 corr 提交 `28a7423e`。旧基线的完整训练与选点曲线随 git 保存，48 份新权重（24 份选中、24 份末步）均打包在新归档。原始各表分别保留训练种子、文件、起点、通道、时刻、修正前后 MSE、方向项和更新能量。带 `increment-from` 的记录按其指定直接头定义更新前的误差，长程的 `immediate` 按该次已受反馈影响的主干定义。

- [跨 Re 原始开发记录](results/cross/assessment-raw.csv.gz)、[逐种子](results/cross/seeds.csv)、[每帧每通道](results/cross/lead.csv.gz)、[逐轨迹](results/cross/trajectory.csv.gz)、[所有配对](results/cross/paired.csv)。
- [同 Re 原始记录](results/same/assessment-raw.csv.gz)、[逐通道汇总](results/same/summary.csv)、[逐轨迹](results/same/trajectory.csv.gz)、[所有配对](results/same/paired.csv)。
- [新翼型逐窗逐帧](results/cross/fresh-raw.csv.gz)、[20→200 原始记录](results/long/assessment-raw.csv.gz)、[逐帧头原数据复核](results/prior-single-frame-recheck.csv)。
- [训练成本](results/training-cost.csv)、[选点与每通道轨迹示例](results/cross/42/training.json)、[推理成本](results/latency.csv)、[模型归档](results/models.tar.gz)、[结果核验](results/verification.json)。

发布保留了首次冻结清单。首次评分在选点组输出示例场时，NumPy 的参数 `file` 与归档字段名冲突。将示例场字段改名为 `trajectory` 后重新运行评分。两份冻结清单中仅评分脚本哈希有变化，所有权重、选择规则与面板登记完全相同。翼型的持续性投影对照是在固定主结果后追加的归因分析。[首次冻结](results/freeze-before-export-fix.json) · [修正导出后的清单](results/freeze.json) · [归因代码](persistence.py)
