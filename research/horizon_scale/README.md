# 预测尺度、强直接残差头与整窗揭示

[研究报告](REPORT.md) · [配置](protocol.json) · [容量及尺度选择](results/selection.json) · [在线验证选参](results/C-lock.json)

冻结 DiPred 每次读入 20 帧物理速度，网格为 32×64。Open 在同一次起报内自主走完整段，强直接头修正输出。Closed 将每个修正块作为下一次主干输入。在线实验在发出并评分整段后才揭示标签、适应 corrector 并用实测的最后 20 帧重新起报。输入输出使用物理单位。打包权重可按下面命令恢复。

```bash
python -m research.horizon_scale.package restore
export PYTHONPATH="$PWD/../Forecast/Runtime/.deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python -m research.horizon_scale.predict history.pt issued.pt --length 600 --route open
python -m research.horizon_scale.predict history.pt issued-closed.pt --length 600 --route closed
python -m research.horizon_scale.predict history.pt frame-200.pt --length 200 --head frame
```

输入 history.pt 的形状为 [N,2,20,32,64]，输出为 [N,2,L,32,64]。在线接口 Session.reset(history)、Session.predict()、Session.reveal(truth) 可从同一模块导入。每条轨迹独立创建或重置会话。已揭示评估标签只允许影响下一起报。

## 复现

从仓库根目录在新检出中运行。依赖项目 PyTorch、CUDA、pandas、NumPy、h5py、PyArrow、Matplotlib、Pillow。固定主干权重在 reliability/checkpoints/current.pt。先按上一轮说明恢复三个物理连续缓存（本机 .cache/revealed-residual），或用旧 data 模块按真实 HDF5 重建。本轮读取时对照发布 SHA-256。外部数据登记需要旧 corr 的五份排除清单及实际 foil Arrow 分片。C 的选参及权重冻结后才读取新登记外部记录的速度。[共享数据来源](../revealed_residual/README.md) · [翼型数据与输入位置](../residual_mechanism/README.md)

```bash
python -um research.horizon_scale.data fit selection
python -um research.horizon_scale.external register
python -um research.horizon_scale.history_audit
python -um research.horizon_scale.train screen
python -um research.horizon_scale.train formal
python -um research.horizon_scale.select
python -um research.horizon_scale.data assessment
for role in selection assessment; do
  python -um research.horizon_scale.evaluate open "$role"
  python -um research.horizon_scale.analyze open "$role"
  python -um research.horizon_scale.verify open "$role"
done
python -um research.horizon_scale.analyze shared
python -um research.horizon_scale.evaluate closed assessment
python -um research.horizon_scale.evaluate historical
python -um research.horizon_scale.analyze closed assessment
python -um research.horizon_scale.verify closed assessment
python -um research.horizon_scale.direction assessment
python -um research.horizon_scale.online train
python -um research.horizon_scale.online tune
python -um research.horizon_scale.external acquire
python -um research.horizon_scale.evaluate open external
python -um research.horizon_scale.analyze open external
python -um research.horizon_scale.verify open external
python -um research.horizon_scale.direction external
python -um research.horizon_scale.online assess
python -um research.horizon_scale.analyze online assessment
python -um research.horizon_scale.verify online assessment
python -um research.horizon_scale.verify receipts
python -um research.horizon_scale.verify causal
python -um research.horizon_scale.frame
python -um research.horizon_scale.verify frame assessment
python -um research.horizon_scale.example
python -um research.horizon_scale.external streams
python -um research.horizon_scale.online assess external
python -um research.horizon_scale.analyze online external
python -um research.horizon_scale.verify online external
python -um research.horizon_scale.mask
python -um research.horizon_scale.verify online masked
python -um research.horizon_scale.mask residual
python -um research.horizon_scale.verify online zero-residual
python -um research.horizon_scale.deploy_check
python -um research.horizon_scale.synthesis
python -um research.horizon_scale.stream_persistence
python -um research.horizon_scale.cost
python -um research.horizon_scale.verify receipts
python -um research.horizon_scale.package
python -um research.horizon_scale.release
```

## 读取结果

- results 下 fit/selection/assessment/external-cache.json 逐轨迹登记起报时刻、实测 dt、H、最长原生预测和缓存哈希，以及冻结采样配置。生成的完整场保存在 .cache/horizon-scale。短尺度只取同一缓存前缀。
- 在 results/{open,closed,online,frame}/角色/长度/方法/ 中，每个种子的 .npz 含 v 数组，轴依次为起报窗口、u/v、全局提前量、四个指标。指标依次为修正前物理 MSE、修正后物理 MSE、方向项、修正能量。配套的 csv.gz 记录文件、起点、是否共同面板、B 与实际发出场 SHA-256。在线记录还包括原始记忆来源与哈希、揭示时间对应的帧数和实际更新次数。
- 同目录树向上到角色目录可取 summary、paired、trajectory、channel、lead 表。在线另有 round 和 cost。分段使用不重叠区间，all 为累计 1:L。closed 下 issued、inherited、instant 分别衡量最终、主干继承和即时修正。每个种子逐窗发出的原始 float32 场在本地 .cache/horizon-scale/issued，以 [窗口,L/20,2,20,32,64] 顺序存储。instant 与 issued 共用同一个最终场。
- [各模型训练成本及实际覆盖](results/training.csv)、[逐 epoch 学习曲线](results/curves.csv.gz)、[独立推理成本](results/cost.csv)、[方向诊断](results/direction-assessment.csv.gz)、[示例物理场](results/field.png)、[旧 C0 逐轨迹重放核验](results/historical-match.csv)。

发布文件的大小与 SHA-256 逐项登记。[校验清单](results/release-sha256.csv) · [模型权重分卷索引](results/weights/index.json)
