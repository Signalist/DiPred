# DiPred SimpleRes 回归研究

[历史差异表](DIFFERENCES.md) · [研究报告](REPORT.md) · [协议](protocol.json) · [确认结果](results/scores.csv) · [完整 20 帧曲线](results/confirmation-20-frames.png)

从仓库根目录运行 `bash research/simpleres_regression/replay.sh`。使用原项目的 CUDA PyTorch、NumPy、pandas、matplotlib 和 h5py；实测环境与主干摘要在 [audit.json](results/audit.json)。可用 `DIPRED_DATA_ROOT` 指定包含原始实测 HDF5 文件的目录。所有预测用同一冻结权重。原有 TS 缓存若缺失会由原始测量重建并对照已发布切片身份。新增缓存放在 `.cache/simpleres-regression/`，不写入历史结果目录。应在独立 checkout 重放，避免替换本次版本化的实验表。

- [study.py](study.py) 固定初值、优化器、预算与 batch 序列做归一化、窗口数、独立文件数和表示对照。检查点均按 5 条源选模轨迹的物理 MSE 选取，全 41 轨迹的候选进入 [主冻结记录](results/lock.json)。所有起点与追加窗口均有 HDF5 摘要；原始 123 窗见 [发布来源](../residual_20to20/results/provenance.json)。
- [history.py](history.py) 从发布包恢复长时 C0，记录同一目标的自由滚动、Native 历史、替换锚点和重新观测对照。[corr.py](corr.py) 和 [state_replay.py](state_replay.py) 复核旧直接模型与自主 CNN。Runtime 旧校准研究若可用，以原归一化缓存和已发出预测重算；独立 checkout 可用原始物理窗和附带权重重发。原 batch-one 逐位重放还可调用 `research.corrector_baseline_recovery.legacy.replay`，将输出指向临时目录；其回执及原始逐窗记录已发布。
- [stages.py](stages.py) 比较同容量的重复 B 与最后去噪层半通道贡献差。仅为获得内部信号重做四步前向，同时核对同一 B；部署可在原来的主干调用上安装 hook。[extended.py](extended.py) 在 41 条拟合轨迹上重复原小型 3D CNN 的长预算对照。两种实验均在源验证选模，有各自冻结记录。
- [evaluate.py](evaluate.py) 只在权重和协议哈希通过后打开确认集。[coverage.py](coverage.py) 按每条完整轨迹从零开始切互不重叠的 40 帧，保留每窗全部 20 个目标。[diagnose.py](diagnose.py) 对冻结头的 H 做配对替换，并分解块均值与波动。[matched.py](matched.py) 保存同名义 Re 下完整留出文件的诊断。
- [direct-windows.csv.gz](results/direct-windows.csv.gz)、[full-track.csv.gz](results/full-track.csv.gz)、[history-windows.csv.gz](results/history-windows.csv.gz) 和 [same-group.csv.gz](results/same-group.csv.gz) 每行含方法、源轨迹、起点、lead、通道、主干 MSE、Q、A、修正后 MSE。ΔMSE=Q−A，正修正率取 100×(1−MSE/Native)。相同轨迹内先平均窗口、通道和种子，再等权平均轨迹，避免长文件权重过大。95% 区间配对重抽样原轨迹 5,000 次，种子不当作新增测量。
- 受控训练检查点与每步验证表存于 [results](results)。新数据缓存无需入库；复核原始切片、预测缓存与权重的 SHA-256 见各 sources.json、发布清单和 audit.json。[references](references) 中的历史头均为旧发布权重，文件身份与出处见报告和审计。

推理可单独运行 `python -m research.simpleres_regression.predict observed.pt prediction.pt --family primary --seed 42`。输入是物理速度张量 [N,2,20,32,64]。返回 base、correction、forecast；三者均覆盖整段未来 20 帧。`--family extended` 使用长预算的源验证选择权重。部署结论以研究报告中的冻结确认结果为准。
