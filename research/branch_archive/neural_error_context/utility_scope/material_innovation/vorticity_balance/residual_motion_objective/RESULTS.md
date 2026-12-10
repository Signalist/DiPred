# 强修正后的帧间剩余量与空间频带

## 可以从合法已发轨迹恢复多少残差变化

冻结上一轮首帧训练神经读出。只用源拟合文件训练小岭回归读出，评价在原始轨迹分开的源留出和登记回放。目标为强读出之后的真实速度剩余量的 lag1 或 lag4 增量。同步的 Native、历史与冻结预测差分在两处使 lag1 残差增量 MSE 相对零读出低 1.75% 和 1.88%。只用当前帧、移动时间或错移空间的读出接近零增益。lag4 的同步组在两处均无改善。离线诊断额外看到较早的真实未来残差后，lag1 预测误差低 7.98%–8.66%，lag4 低 35.64%–36.23%。此结果量化当前合法输入与较早真实残差的差距。 [逐帧探针与诊断](probe/conditional_leads.csv.gz) · [按原文件汇总](probe/summary.csv)

在相同首帧读出的模型、参数和抽样下加入真实 lag1/lag4 剩余量的向量监督，源留出、登记回放、同设施追加激励的整窗 MSE 相对原首帧头分别低 0.21%、0.25%、0.09%。lag1 分别低 0.35%、0.44%、0.20%，幅值监督在这三处增加误差。向量辅助头的完整 20 帧仍未低过先前源拟合预测混合。保持第一帧原监督，首帧变化均不到半个百分点。 [lag 配对对照](lag_results/paired.csv) · [同一追加激励回放](forcing_extension/paired.csv)

## 输出频带限制与完整频带修正

冻结首帧训练读出的剩余误差有约 12.8%–13.3% 的 lag1 和 9.7%–10.0% 的 lag4 能量在三个 Haar 细节带。此前读出只输出 Haar 低带。本轮四个新读出参数完全相同，输入均包含相同的格内细节槽位。它们分别只解码低带、解码全部频带、用历史替换显式 Native 细节、以及将显式 Native 细节空间错移。低带组的所有四路输出都参与低带重建。全频模型保持低带的合成方式，再解码三个正交细节带。所有预测沿用同一冻结宽点和同一次已发 Native 数据。训练仅用完整 20 帧物理 MSE 及上一轮的首帧项，未加 lag 损失。

| 完整频带组 | 源留出 | 登记回放 | 同设施追加激励 |
|---|---:|---:|---:|
| 整窗物理 MSE | 0.001945 | 0.001708 | 0.002179 |
| 相对原首帧训练神经头整窗降幅 | 3.87% | 4.15% | 2.94% |
| 相对源拟合两头混合整窗降幅 | 3.36% | 3.81% | 2.68% |
| 相对匹配低带的整窗降幅 | 1.31% | 1.30% | 0.91% |
| 相对匹配低带的 lag4 降幅 | 1.14% | 1.30% | 0.81% |

以上按原始文件等权，三个固定种子误差先合计。完整频带相对低带的文件区间分别为 [0.97%, 1.69%]、[0.39%, 2.37%]、[0.55%, 1.36%]。相对匹配低带，lag1 在三个面板的变化都较小，区间跨零。改善主要来自三个正交空间细节带。首帧相对上轮首帧训练头大致维持，相对匹配低带略退化。新增 Native 细节错移后的整窗变化不足 0.3%，完整输入相对历史替代略有改善。新增显式细节对齐的独立贡献缺少一致证据。

同设施追加回放中，用源拟合的逐时距、高频带、提前量系数缩放固定高频，或者从两个固定高频方向线性组合，同时保留低带组的解码，完整频带相对它们整窗只低 0.28%、0.26%，区间跨零。可归因的细节能力相对匹配低带有重复收益；相对简单频带经验方法的额外贡献仍小。 [已用面板全对照](band_results/paired.csv) · [原文件频带误差](band_results/band_summary.csv) · [固定回放与经验控制](forcing_extension/paired.csv)

## 从 X 单独运行的同容量主干对照

另用完全独立的历史宽点、当前 X 的候选及短回测，重训同一个 16,937 参数完整频带读出。优化预算、缩放、首帧损失和批次完全一致。源留出、登记回放、追加激励中，带主干的完整频带 MSE 分别比严格历史低 9.56%、6.70%、2.27%。对应文件配对区间为 [8.78%, 10.78%]、[1.60%, 11.99%]、[0.24%, 5.11%]。严格历史在线四个窗口全部为零次主干调用。该差值定位整个主干底座及输入路径，不能拆成显式 Native 细节本身的增益。 [完全独立历史的原始配对](strict_results/paired.csv) · [零去噪在线回执](online_strict_full_receipt.json)

## 同协议、在线核查与外部时钟

两项实验均使用 28 条源拟合轨迹 224 窗、6 条源留出 48 窗、9 条已登记回放 36 窗。旧追加激励 13 文件 52 窗，另列为此前已经用过的文件。两时距为 0.02、0.04 秒。各模型的共同物理时间和完整帧评价同时保留。所有图用 20 个实际提前量，长宽比为 5:2。12 条独立轨迹仍封存。公开静止圆柱的相应外部时钟约 0.062 秒，当前只能作为物理时距压力测试候选。已核对出版数据身份，观察范围因 TLS 代理超时未获得速度值。[实测物理时钟收据](EXTERNAL_CLOCK.md)

```bash
source ./env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for seed in 42 7 109; do
  python -u train_residual_motion.py --seed "$seed"
  python -u train_spatial_band_motion.py --seed "$seed"
done
python -u probe_residual_motion.py --seeds 42 7 109
python -u score_motion_study.py --study lag --seeds 42 7 109 --replay
python -u score_motion_study.py --study band --seeds 42 7 109 --replay
python -u issue_residual_motion.py --seed 42 --method full
python -u issue_residual_motion.py --seed 42 --method vector
python -u transfer_band_motion.py
python -u strict_motion_band.py --seeds 42 7 109
python -u strict_motion_band.py --seeds 42 --audit
python -u strict_motion_band.py --seeds 42 7 109 --score --extension
PYTHONPATH="$(cd ../external_cylinder && pwd):$PYTHONPATH" python -u external_clock_probe.py
```

独立在线入口接受 [B,2,20,32,64] 的 CUDA 物理速度张量和原采样代码，在真实旧登记窗口核对每窗一次原生轨迹的四个去噪标签 99、66、33、0。与归档对比的最大 RMS 差低于 0.00005。各模型的零增量初始化、早期梯度、权重和训练索引可复核。[完整频带在线核验](online_full_receipt.json) · [物理 MSE 曲线](forcing_extension/rate1_mse.png) · [相对 Native 修正率](forcing_extension/rate1_correction.png)

已绑定完整频带主方法、严格历史、低带及仅源拟合的经验控制权重。新工况仍需核查采集和输入身份。当前提交不含任何新确认集分数。 [前瞻试验的算法冻结清单](prospective_candidate.json)
