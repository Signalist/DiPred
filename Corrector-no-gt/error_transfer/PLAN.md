# 当前研究目标与运行顺序

以原 DiPred 的一次 20 帧预测为输入，从实测未来速度直接学习完整的两分量残差。最初有 20 帧实测速度，此后每一窗只接收自己的发布。主指标为开发集第 21–200 帧 MSE，另报 1–20、161–200、201–400 帧及每个 Re。默认零起始噪声，32×64 网格，每帧 0.02 秒，每窗四次原生去噪。禁止蒸馏。

1. 先用完整加法网络比较 32 和 64 通道。时间独立版本逐帧读取当窗主干输出，共享初始与上一窗的空间编码。保持完整的速度残差读出。强 Corrector、带背景参考的 flat 和裸 DiPred 分别按各自历史发布。
2. 在相同数据、参数预算及优化日程下，比较物理帧独立与相邻帧交互。训练前段拟合当前窗，逐步引入自主历史，最后跨两到三窗保留对输入的梯度。记录同一套源文件和开发曲线。
3. 用匹配的双读出比较总残差监督与源实测历史分解辅助监督。只有辅助监督训练读取已缓存的真历史主干结果，部署端只调用一次主干。
4. 若完整加法网络仍落后，先在已用源/开发文件检验受限位移能解释的同历史误差，分离插值平滑与可识别位移。依据开发主指标决定是否投入长时域、记忆和隔离验证。开发增益持续低于 1% 时，完成容量与有限重复后结束该分支；1%–5% 只做关键判别，约 5% 或以上再扩大验证。

32 与 64 通道首轮训练均已完成。帧间交互效果未在两个容量档一致出现，同容量的辅助分解没有提升。受限位移在强参照的开发留点上可解释 36.97% 的误差；合法网络只预测到约 0.06 个格点。已开展先学位移再开放数值分支、独立种子与短／长展开对照。两个源片段的同起点拟合可改善 31.83%，换到同文件另一起点却恶化 12.63%。加入全域空间块交互后仍比强参照高 6.48%。从初始 20 帧估计局部时间关系后，主指标比强参照高 6.68%。在物理损失下，同次解码特征相对同容量速度图只改善 0.123%。源内新增的单格位移方向选择在两个种子下都增加误差。按初始波动幅度归一化训练后，当前最佳完整残差网络 MSE 为 0.00030535，强 Corrector 为 0.00029023。相对同结构的 0.354% 改善来自窗均值，窗内波动误差略有上升。

暂停这些位移读出、损失权重和弱增益消融，保留部署强参照及尚未使用的独立工况。184 个同目标配对显示，源强参照对第二窗波动的 MSE 比零波动低 9.83%，第三窗高 1.08%。相同容量的帧内递推比逐帧独立版高 2.42%，已结束这一分支。相隔五帧的配对监督已完成。增加真实速度变化的权重使主指标相对同数据对照降低 0.482%，其中窗内波动贡献 0.007 个百分点；第二窗的起点变化预测反而变差。停止这两项分支。第二窗有序速度增量已在全部十个源 Re 上交叉拟合，两个起点种子的直接 MSE 改善为 −0.046%、+0.399%，结束该局部读出。跨源 Re 的实测时间换算则提高了有符号波动预测的相关。由此检验测量序列的时间速率与速度幅值共同变化能否改善完整 Corrector 的自主滚动，同时核对该波动相对强参照的独立贡献。

旧的受限增量试验已封存。已开过的确认工况继续保留原使用史。[阶段记录](LOG.md) · [旧分支可恢复检查点](results/increment_transition_checkpoint.json)

## 早期方案记录

### Signed error propagation from overlapping forecast origins

Base commit 9ed7d5b. Only source training and development files may be opened for this screen. Keep the previous NACA, controlled-wake and VIV assessment histories. A method can be tested on those as previously studied, training-disjoint records after freezing. A new start on one file is not a new condition.

At release obtain a second trajectory from the same frozen backbone ending five frames earlier. The first auxiliary history pads its missing five earlier frames by repeating the first observed field. Subtract the five overlapping auxiliary forecasts from the five actually available fields. After release, these fields are the corrector's own publications. Also compare the two issued model trajectories over their fifteen shared future times. Neither the later consistency discrepancy nor the forecast revision is a true residual. The hypothesis is that signed temporal variation of these quantities predicts a new component of future residual relative to the current backbone. Compare a separately fitted order-invariant readout, a readout making only the primary call, and the existing strong correction. No learned confidence or stop policy. All paths roll themselves forward. Training labels use exactly the history of the current policy. Preserve failed mechanisms; inspect component ablations on development before choosing a confirmation model.
