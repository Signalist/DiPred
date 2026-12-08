# 历史残差能否约束下一窗

[研究结果](REPORT.md) · [预设协议](protocol.json) · [相位与时序对照](spectrum-protocol.json) · [已揭晓状态转移实验](transition-protocol.json)

在仓库根目录使用既有冻结 DiPred、TS 权重和原始流场。下列命令复现拟合、独立验证和发布顺序。历史梯度与未来梯度的比较只在离线诊断中运行。部署使用的模型文件均位于本目录的 `results/`。

```bash
source research/ordered_feedback/env.sh
python -m research.predictive_coupling.diagnose
python -m research.predictive_coupling.fit
python -m research.predictive_coupling.spectrum
python -m research.predictive_coupling.transition fit
python -m research.predictive_coupling.audit
python -m research.predictive_coupling.evaluate verify
python -m research.predictive_coupling.evaluate short
python -m research.predictive_coupling.rollout
python -m research.predictive_coupling.evaluate long --protocol B
python -m research.predictive_coupling.transition score
python -m research.predictive_coupling.observability
python -m research.predictive_coupling.sensitivity
python -m research.predictive_coupling.audit scores
python -m research.predictive_coupling.summarize
python -m research.predictive_coupling.tables
python -m research.predictive_coupling.figures
```

已提交的权重可以直接用于验证至绘图的各步骤。文件哈希锁定交付的确切序列化版本。不同 CUDA/PyTorch 版本或重训生成的序列化文件可能有不同哈希。上游环境、缓存和来源见[冻结 TS 实验](../ts_residual_threshold/README.md)、[轨迹和协议锁](../ordered_feedback/source-lock.json)及[参照预测器的来源](../physical_state/README.md)。

`evaluate.Stream` 的 `issue()` 发布完整 20 帧，协议 B 用 `reveal(y)` 接收已发布窗的观测。协议 A 的评测入口 `rollout` 将各方法的独立轨迹回填同一冻结参照，隔离每条轨迹的数值失败并保存全部分母。结果中每个 origin 有 9 个窗口、2 个分量和 180 个提前量。协议 B 的缓存含在已揭晓历史上发布的原生和 stack 预测。单轨迹在线重放和扰动第八次揭晓的审计见[因果检查](results/causality.json)。

逐窗 `mean` 是逐像素时间平均误差的平方，`dynamic` 是扣除此均值后的 MSE。二者相加还原完整 MSE。`high_k` 为二维正交 FFT 半径至少 0.25 周期/格点的误差能量，`high_t` 为每窗第 4 个及更高时间谐波的误差能量。`phase_dynamic` 取去均物理速度场复谱的相位失配能量，按 $2(|P||Y|-\mathrm{Re}(P^*Y))$ 对全部格点、时间取平均。`increment` 为窗内相邻帧速度增量的 MSE，`boundary` 为跨发布边界的相邻帧增量 MSE。`tail` 是最后 60 帧的完整 MSE。[指标实现](evaluate.py)

`results/short-*` 按同一输入状态比较单次 20→20 发布。`long-*-blocks`、`long-*-frames` 和 `transition-*` 为实际部署协议的逐分量数据。A 的 `failures` 指出首个无法发布的窗口。所有无法发布的分量和提前量按无限损失计，已发布的有限极端误差保留数值。另有幅度超过本轨迹初始场峰值 100 倍的标志，用于区分极端值与缺失发布。置信区间先在文件内平均起点及训练种子，再用 5,000 次整文件配对自助采样估计。
