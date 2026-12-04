# 完整空间岭剩余误差的因果幅度校准

[研究结果](REPORT.md) · [源协议](protocol.json) · [数据使用清单](results/data.csv) · [完整轨迹配对表](results/paired.csv)

来源为 `TS d9d48ad51ce52a1cc6546c292ebacec94e71f299`。每次输入最新真实 20 帧，在发布全部 20 个提前量后才揭示该窗。各方法共用冻结主干实际发布的原始预测和原版完整 3×3 岭发布值；跨文件重新建立状态。在同一窗口逐帧计分，各帧均来自同一次发布。

## 数据与来源

沿用 RealPDE 的原生 u、v 速度数值，不推定 HDF5 未标注的 SI 单位。三个冻结主干的训练史、规范化和权重指纹在[上轮来源记录](../cross_backbone_residual/results/sources.json)。主干使用 47 条训练轨迹前 200 帧，幅度训练从其第 200 帧起报。47 条训练、10 条源验证、12 条开发外层、12 条原测试外层按完整轨迹和完整 Re 分离。全部方向、输入映射和更新步长在前两组确定；过去的研究已看过两个外层队列。训练轨迹交叉拟合用于产生幅度标签，外层六个 Re 检验工况迁移。全场原生网格 64×128，隔点取至 32×64，实际时间间隔 0.02。每文件首次观测、窗数、完整 HDF5 校验和、主干的训练片段摘要均列于清单。

另查工作区 OLD、NHP-PDE、DPOT+VAE+Di、TransPDE 和 DiPred+ResCrct 可读 HDF5。train_real 的第 82 份文件 7575_0 与 6300_0 的前 200 帧相同；train_sim 为模拟数据。起始工具包 test_real 的两份 60 帧文件由 make_example.py 生成平流正弦；structural0910/cache 的 12 份同名文件为 Torch ZIP 缓存。其余命中包括 h5py 测试样本；部分无关项目目录无读取权限。本次没有核实到可独立确认的新增实测轨迹。[来源指纹](results/provenance.json)

## 读出与前向流

1. 复用完整岭的逐折矩，按整条训练轨迹分五折。每个折外标签来自其余四折所拟合的完整岭。用折内目标 RMS 转换岭惩罚单位，截距吸收重新中心化；冷启动等于原始主干。幅度监督量始终是该次完整岭的物理剩余误差。源验证使用原锁定完整岭。全训练拟合可部署的源读出后才运行外层。
2. 每像素 84 个输入包括截距、折外平均误差场的第一空间奇异向量坐标、末观测 u/v、40 维当期完整岭修正、40 维上一窗**完整岭**剩余误差。按训练输入 RMS 缩放，源岭惩罚 0.01，截距无惩罚。无额外记忆的幅度映射使用前 44 项；它仍共享有历史的强基线。本次未搜索时间长度。输出单位向量统一为 u 的 20 个提前量后接 v 的 20 个提前量，最大绝对分量取正。
3. 训练候选有旧创新方向、剩余误差中心协方差的第一方向、正则化回归可预测交叉矩的第一方向。后者按居中的斜率矩取特征向量。前两个可预测方向联合另作秩二诊断。在源验证按物理 MSE 选一个秩一方向。目标可见的投影仅记录于 fit/val 描述表。原推进条件在 DiPred 固定历史映射上失败；为完成第二阶段问题，仍在打开外层前运行预设的在线对照，并记录这项执行偏离。
4. 冷窗全部增量精确为零。第二窗开始应用源读出。第一个揭示误差进入历史，参数更新从首次暖窗揭示开始，各模型每暖窗一次。对第 n 次缓存的设计 F，更新方向为当窗正规矩阵加单位岭后对剩余误差交叉矩的解；矩和交叉矩均先除以像素数。更新步长候选为 0、0.1、0.5、1，仅用完整源验证流选择。没有回滚、回放或测试工况标签。每个轨迹末丢弃全部权重偏移。窗口上的全像素最小二乘估计共享参数，因此参数可以携带以前空间位置的信息。
5. `amp` 的 84 个可调系数共享输出方向。`direct_equal` 从相同的源预测和完全相同的输入起步，每一行沿源直接读出学到的单位方向调一个系数，也是 84 个。`direct_free` 使用相同输入和自己的固定直接读出，自由更新 84×40 个系数；其固定版为 `direct_fixed`。`full3` 在原 1081×40 个系数上在线更新，按训练 RMS 预处理其原始 patch 输入。`site` 是独立诊断，每个像素在固定方向上累计估计时间不变的振幅偏置，零先验加伪计数 1/步长。`freeze4` 在第 2–5 窗累计四次更新，此后冻结参数，并继续读取同一合法历史。
6. 新点读出没有增加当前输入的 patch；其完整岭输入本身看当期 3×3，历史误差带有前次岭的足迹。固定的空间坐标引入了训练场的位置信息，`amp/direct_equal/direct_free` 完全匹配这些信息。原 `full3` 保留自己的条件信息。跨主干只以 DiPred 为供体；比较换方向并对齐符号、换整个物理输入变换与映射、保留受体幅度并用新方向逐窗适应。均使用受体冻结主干的原始预报及完整岭。

## 复现与原始数据

在仓库根运行，使用 PyTorch CUDA、NumPy、pandas、h5py、matplotlib、pytest。若没有前轮缓存，先按 [cross_backbone_residual](../cross_backbone_residual/README.md) 和 [reset_innovation](../reset_innovation/README.md) 恢复实际发布的主干带、五折矩和外层完整发布场。恢复必须使用对应源文件与历史权重，并通过其发布指纹核验。

```bash
source env.sh
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
p=research.causal_amplitude
python -m "$p.audit" manifest
for b in dipred delta_fourstep delta_cnn; do
  python -m "$p.source" "$b"
  python -m "$p.validation" "$b"
  python -m "$p.select" "$b"
  python -m "$p.evaluate" "$b"
  python -m "$p.diagnostics" "$b"
done
python -m "$p.audit" summaries
python -m "$p.plot"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q research/causal_amplitude/test_stream.py
```

每条外层轨迹各有一份 `results/frames/<主干>/<队列>/<源文件>.npz`，数组顺序为 *窗口、方法、u/v、提前量、指标*；元数据 `arms`、`metrics`、`re`、`start` 随文件提供。`mse, mean, dynamic, increment, A, Q` 均以物理量平方计，A、Q 相对同窗原始完整岭。mean 是该窗 20 帧均值误差的平方，dynamic 是去时均后逐提前量平方误差，首提前量增量相对最后已观测帧。old_joint 报三次独立训练各自的损失平均；源评估文件保留三列。逐窗哈希在 issues 表，实际新增预测场保存在本机 `.cache/causal-amplitude/issued`。Git 中提交了完整逐窗逐帧评分、源模型和发布回执；空间预测场可由相同输入重放。原始审计重新打开全场并校验逐窗字节哈希。矩阵按整文件等权；两个外层均每文件 30 窗，暖窗 2–30，早期 2–5，中期 6–15，后期 16–30。置信区间对完整轨迹配对重抽 5000 次；同一 Re 内小样本不作外部总体推断。

`results/updates-*.csv.gz` 的 fit_gain 是更新对刚揭示样本的 MSE 改善；last_update_gain 用同一新窗的特征和目标，比较带与不带上一次参数改动的损失。完整基线与其他原模型的历史预测均按字节绑定源回执。各臂同时求值的耗时在 cost 表；single-policy-cost 单独测量每个读出，排除主干、HDF5 和归档耗时。源、源验证、正式发布、核查的 stdout 日志和权重均在 results 下。

单轨迹接入时，从接收方的固定 3×3 岭取得同期发布值 `p`。每条新轨迹创建一次 Stream，已经发布的张量可直接存档。

```python
import json
from research.causal_amplitude.adapt import Stream, setup
from research.causal_amplitude.source import OUT

weights = setup("dipred")
step = json.loads((OUT / "steps-dipred.json").read_text())["amp"]
stream = Stream(weights, {"calibrated": ("amp", step)})
for h, raw, p in issued_baseline_windows:
    calibrated = stream.issue(h, raw, p)["calibrated"]
    publish(calibrated)
    stream.reveal(receive_true_block())
```
