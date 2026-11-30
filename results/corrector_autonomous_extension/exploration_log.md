# 追加探索日志

从前轮已签署结果开始；新筛选未读取历史测试数据。

## H1　Motion

Fθ(Z,H,transport(W;v)−P)。局部 CNN 看不到随时间移动的上游扰动。 同一步局部头、正/反/零位移、合法错配。 真实位移特征及历史通道值得保留；未达到历史门槛。 新增更新 2000。

## H2　Phase, MotionPhase

Fθ(Z,H,J_current·b_previous)。历史空间偏位可能跨发布持续。 独立 Phase、与 Motion 合并、标签辅助偏位诊断。 独立训练与联合均无大提升。 新增更新 2000。

## H3　TimeChannels1, TimeChannels2

pixel_shuffle(Fθ(pixel_unshuffle([H,W−W20,P−W20,W20])))。全历史和当前全 Native 可直接交互。 一倍与两倍分块、相同步数局部 MSE。 保留早期结果，不提升为正式候选。 新增更新 3000。

## H4　TileReduced, TileCenter, TileNoHistory

R̂_tile=Z L Vᵀ，rank=12。单纯同位置混合可能错过远邻与跨通道预测。 同一首折训练补集，去邻块与去历史重拟合。 保留历史依赖，跨空间收益不确定。 新增更新 0。

## H5　WaveFrame, WaveEuler, WaveNoHistory

R̂_l=IFFT(q^l B_band [q^(−t) Z_t])。波相位因窗而异，共享时间坐标可能损失相干。 固定坐标及去历史版本，用相同训练折。 支持有历史版本相对无历史，未支持引入波相位。 新增更新 0。

## H6　TimeChannelsWide

Fθ with dilations {1,2,4,8}。普通全时间头在早期显示信号，扩大空间范围。 同权重形状不同 dilation 与全 492 窗复核。 早期较好，误差在完整开发回升，保留作限制证据。 新增更新 2000。

## 定稿

6 个短训练配置、6 个训练首折补集闭式诊断，合计 9000 次新增优化器更新。未触发历史门槛。后续独立 CPU 与向量化数值验证只读权重。历史队列、上一轮冻结候选和已有模型均保留。
