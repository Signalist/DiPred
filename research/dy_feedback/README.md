# DiPred 自滚动状态上的残差修正

给定两个物理速度通道的过去 20 帧 H，冻结 DiPred 用四次去噪产生未来 20 帧 B。终点网络 F 输出第 20 帧的预测残差 e，插值网络 I 由同一 e 解码所有 20 帧。部署预测为 B 加上这条残差轨迹。网络、归一化、边界锚定和 cold 更新复用 DY 提交 `6f8993f`。[原部署实现](../dy_residual/model.py) · [本轮实验协议](protocol.json)

## 机制对照

| 方法 | F 输入状态 | 优化目标 | 更新的网络 |
|---|---|---|---|
| A-teacher | I 用离线真实终点产生的各时刻状态 | 四次终点误差平均 | F |
| A-self | 当前 I/F 从零实际滚动的各时刻状态 | 四次终点误差平均 | F |
| B-final | 从零实际滚动 | 最后一次终点解码的 20 帧误差 | F |
| B-each | 从零实际滚动 | 分别解码四个终点，四个 20 帧误差取平均 | F |
| B-single | 从零调用一次 F | 单次终点解码的 20 帧误差 | F |

A 两臂的状态均停止梯度，删除原阶段 B 的 lookahead 项，固定物理时刻 0、5、10、15。A-self 对当前权重执行一次无梯度部署滚动，再在收集的四个状态上重新求解 F 并回传。B 两臂保留 cold 更新及固定 I 对输入的导数。旧 DY 的冻结 I 路径训练已经实现 B-final，直接重用固定第 600 步权重。B-single 独立训练。原 IF-single 和 DY-path-joint 则允许联合更新 I/F，沿用其原验证选择。与这两者的比较同时列出，与冻结 I 的一／四轮比较配合解读。

所有新增臂从同种子的已发布阶段 B 检查点起步，重置 AdamW。归一化采用该权重的训练通道统计。物理残差除以速度通道标准差后在 u、v 上等权训练，相当于物理误差按标准差平方的倒数加权。正式训练使用相同的 600 次继续更新及批次顺序；在初筛使用先前目标的 80 步小样本协议。SimpleRes 使用原发布 C0 和同预算 1,200 步权重。训练回执记录批次索引哈希、端点梯度、样本曝光和时间。部署时刻随训练臂固定，逐轮解码是诊断；不根据单个样本的真值选择终止时刻。 [训练](train.py) · [逐轮诊断](rounds.py)

## 轨迹与指标

拟合 41 条、选择 5 条轨迹，与原 DY 完全相同。旧 12 条评估轨迹只作为历史开发数据。本轮补充的跨 Re 确认集合取项目原 calibration 和 test 划分中所有合格轨迹，共 22 条、5 个未参与修正器拟合或选择的 Re 档。同 Re 探针取既有训练名单中因长度未参与修正器拟合的 1 条短轨迹，原冻结主干的训练可能见过该轨迹。两个集合都用起点 40、220，每个起点取完整 40 帧。按轨迹内容指纹排除交叉，跳过原始文件的已知重复项。所有这些数据都有项目研究历史。 [轨迹登记](../../metadata/manifest.json)

正式评分逐窗口、物理帧记录物理 MSE、修正能量、两倍真实残差内积、真实残差能量、与上一轮的输出变化、频谱及时间增量误差。对 I/F 每个终点均用相同 I 解码。第 20 帧的内插边界等于终点，故逐轮末帧 MSE 即 En。逐轮 20 帧平均为 Pn。dn 为当前滚动状态与用本轮终点在当前物理时刻回插所得状态之差的物理 RMS。能量减两倍内积严格对应相对 backbone 的 MSE 变化。余弦由总体内积及两场能量计算。高频误差是二维双边正交 FFT 中径向频率至少 0.25 周期／网格单元的复误差能量除以全部网格点数。20 个时间差分从 H 的最后一帧开始。每条轨迹先平均两个起点，统计区间重采样轨迹并保留其全部种子与窗口。单轨迹不估计轨迹区间。

## 运行

在本提交的仓库根目录运行。依赖与 DY 相同，另使用 pandas 汇总。实测 PyTorch 1.14.0a0、CUDA 12.0、A100 80GB。研究缓存由同一冻结主干实际前向生成，代码校验切片和主干来源。已有原 DY 运行目录可直接传入 `DY_PRIOR`，否则重建缓存并从发布包恢复权重。附带的小样本阶段 B 权重按原训练回执核验。

```bash
export DIPRED_DATA_ROOT=/path/to/realpdebench-competition/data/train_real
export DY_FEEDBACK_OUT=.cache/dy-feedback-replay
bash research/dy_feedback/replay.sh
```

仅汇总发布数据或重画图时使用以下命令。输出写入所选目录。

```bash
export DY_FEEDBACK_OUT=.cache/dy-feedback-figures
mkdir -p "$DY_FEEDBACK_OUT"
cp research/dy_feedback/results/*.csv.gz "$DY_FEEDBACK_OUT"/
python -m research.dy_feedback.analyze
```

原模型的真实／零／预测终点与状态交换保留在 DY 发布目录。额外的状态干预入口只读验证集。发布的逐轮状态与终点场为物理残差量纲，NPZ 布局为窗口、通道、轮、y、x，窗口顺序见验证缓存回执。正式预测沿用原 `ResidualIF.forward(H_norm,B_norm,schedule)`，其接口只接收部署时可用量。 [原 oracle 诊断](../dy_residual/results/oracle.csv) · [原状态干预](../dy_residual/results/validation_rounds.csv) · [本轮验证诊断入口](state_diagnostic.py)

从物理观测直接运行已冻结的部署选择时使用 `python -m research.dy_feedback.predict history.pt forecast.pt --seed 42`。运行目录取 `DY_FEEDBACK_OUT`，缺省为发布的 results。输入和输出均为物理速度张量 `[batch,2,20,32,64]`。
