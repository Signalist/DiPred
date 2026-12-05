# 学习面向在线岭求解的局部时空表示

[完整结果](REPORT.md) · [论文与适配](PAPERS.md) · [预设协议](config.json) · [模型权重与运行日志](results/) · [逐窗逐帧 CSV](results/raw/dipred/)

## 来源与时间边界

以 TS `f8845daff670eb30c740e9e758d267fff9b813d6` 为起点，核对远端及前轮发布审计。冻结主体和完整岭预测均来自历史实际发布带。来自 [causal_amplitude](../causal_amplitude/README.md) 的 47 条 fit 轨迹采用五折整轨迹交叉拟合完整岭，在第 200 帧以后构造 E0=Y−P0。三个冻结主干曾以这 47 条轨迹前 200 帧训练。内层源验证为 10 条整轨迹、两个单独 Re，外层为两组各 12 条轨迹，共六个与内层不交叠的完整 Re。每种子仅按内层验证选检查点，两组外层统一使用。两组均有历史开发使用史。再核验全部 81 份实测文件的完整 SHA、网格、Re、采样间隔及来源；可读项目的 HDF5/NetCDF 清单中没有新核实的独立实测队列。重复片段、生成的正弦例子和模拟目录排除。原生 64×128，隔点取至 32×64，时间间隔 0.02，沿用文件中 u/v 的速度单位。[清单](results/data.csv) · [源权重与数据指纹](results/provenance.json) · [搜索范围](results/inventory.csv)

从最新真实 20 帧发布下一整窗 20 帧，写盘刷新后才能打开该窗 HDF5 真值。每文件 30 次发布。新方法均以冻结完整岭 P0 为底。第 1 窗输出精确相等，第 2 窗可用第 1 窗的真实剩余误差作输入，第 2 窗发布前已缓存的首个暖窗训练对在第 2 窗揭示后成熟。冷窗不拟合在线头；每条文件重置全部记忆。全程零新增主干调用。原始预测、普通完整岭在线、普通直接在线、逐像素偏置与八尺度参照通过三代历史归档的字节回执定位。完整岭在线的原步长 0.1 及选择记录见[前轮锁](../update_mechanism/results/lock-dipred.json)。

## 编码器、训练和归因

逐像素使用原来的 84 个合法输入。包括截距、源训练得到的空间偏置坐标、最后观测的两个速度、40 维本窗完整岭修正、40 维上一窗完整岭剩余误差。原训练 RMS 缩放。1×1 卷积混合通道和全部提前量，接 16 通道 tanh、复制边界的 3×3 卷积、跳接与 tanh。保留每个网格位置，最后的 16×40 可调线性头覆盖 u/v 的全部 20 个提前量。B、C、E 的当前空间足迹完全相同；相对于固定逐点读出，新增卷积引入邻点信息，完整岭输入本身也有空间足迹。

支持集合取最近至多四个已揭示暖窗。每窗每像素权重为 1/(|S|×2048)，两个通道及 20 个提前量均权。G、H 为 ΦᵀΦ、ΦᵀE0 的上述平均，头为 W0+(G+0.1I)⁻¹(H−GW0)。代码调用线性方程求解；0.1I 固定正定。采用平均而非累计损失，像素数和窗数不会改变相对先验强度。训练标签除以一个仅由 fit 决定的全通道共同 RMS，发布换回物理单位；这只把整个平方损失乘同一个常数。

每步均匀抽四条 fit 轨迹，再从各轨迹暖窗均匀抽查询。紧接查询前的至多四窗作支持，短前缀用掩码、空支持回到 W0。B 监督预测查询本身，C 用查询物理损失通过同一批支持输入和 solve 反传至特征与先验中心。两者都加权 0.25 的支持集源头直接预测损失；所有训练标签都来自真实折外误差。三个配对种子、初始化、episode 顺序、Adam 步数 800、学习率 0.002、每步像素数与评估频率相同。每 100 步及第 1 步评估，保留每种子在线岭在源验证 MSE 最低的检查点。训练使用 float32 解，正式流中的矩和方程解使用 float64；编码器为 float32。测试时 φ、W0 及 λ 冻结。

| 标识 | 发布规则 |
|---|---|
| A / A_locked | 原 84 维特征和原源头，同四个支持样本；A 用与新方法相同的 λ=0.1，A_locked 复用上轮源验证确定的 λ=10 与正式评分。 |
| B | 普通直接监督训练编码器，冻结后在线源岭求解。 |
| C / C_fixed | 穿过求解器训练；两臂共用同一检查点，后者始终发布源头即 D。 |
| E | 与 B 完全相同的直接网络和源头；在相同支持集合上作一次普通梯度更新，步长 1/(‖G‖F+0.1)，直接发布未来完整场的修正。旧逐窗累积自由在线参照 direct_free 另列。 |
| B_zero / C_zero | 部署只替换为公共零头先验，两种表征各自保留；四窗反馈求解照常。 |
| B_scaled / C_scaled | 用各自的源验证流拟合一个标量乘在线增量；正式流冻结这一个标量。它是区分幅度与方向的控制。 |

固定特征检索读取每窗 84 个合法通道的空间均值和 RMS（168 维），用 fit 中的描述量标准差缩放后计算平方欧氏距离。候选为从第 2 窗起至上次揭示的全前缀；自第 14 窗起统一比较 recent、spread、similar（最近邻）。stratified 将同一候选前缀依时间切成四段，每段挑一个最近邻，middle 在相同四段各取中央位置。均沿用相同 λ=10 和源头，窗口不足时发布源头。数据未提供本研究所需的周期证据，未加周期过滤。

## 复现

需要 CUDA PyTorch、NumPy、pandas、h5py、matplotlib 及 pytest。先按 [reset_innovation](../reset_innovation/README.md)、[causal_amplitude](../causal_amplitude/README.md)、[update_mechanism](../update_mechanism/README.md) 恢复相应冻结主干发布、完整岭矩和以前的外层发布带。脚本只写本轮目录与 `.cache/solver-features`。在仓库根目录执行：

```bash
source env.sh
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
p=research.solver_features
python -m "$p.audit_data"
python -m "$p.train" dipred
python -m "$p.validation" dipred
python -m "$p.evaluate" dipred dev
python -m "$p.evaluate" dipred test
python -m "$p.summarize"
python -m "$p.diagnostics"
python -m "$p.plots"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q research/solver_features/test_protocol.py
```

训练曲线 train-*.csv 含每个更新的物理查询/辅助损失，验证时点、墙钟和 GPU 峰值。raw 下每条轨迹各有逐窗逐通道提前量表和组件表；原逐像素预测位于本机 `.cache/solver-features/issued/dipred/{dev,test}`。receipts 绑定输入、主干及新场；评分汇总先平均各种子损失，再以整轨迹做 5000 次配对重抽，并非将种子预测集成。effects 给出紧接的新窗真实收益、更新功率以及支持拟合收益；subset_variance 使用最近八个成熟窗内六种四窗均龄子集，在相同查询位置计算各子集预测的方差，仅用于诊断。ages 记录支持年龄，cost 记录整个诊断执行的开销，benchmark 独立测量单臂求解、编码、预测及揭示更新；posthoc-powers 只用于回顾性检查平滑。配置、先验、权重和所有运行记录均在本目录。
