# 冻结强校准运动后的有符号残差读出

## 冻结外推结果

把训练时的冻结底座换成实际部署使用的全拟合版本后，新的残差头取得可复核的整窗增益。按原文件等权，在 13 条同设施追加激励轨迹、52 个真实 20→20 窗口上，预选的历史消息头整窗物理 MSE 为 **0.00261810**，较冻结校准运动 **0.00278879** 低 **6.12%**，改善 12/13 个文件。七个雷诺数组配对重采样的 95% 区间为 **4.52%–8.80%**。相对 SimpleRes 重拟合、原 Native、旧强神经点分别低 63.61%、63.25%、31.03%。这些文件有旧方法的使用史，按新头的同设施迁移记录。 [冻结提交](transfer/freeze.json) · [原文件配对](transfer/historical_message_pairs.csv) · [逐帧逐种子数据](transfer/physical_leads.csv.gz)

| 指标 | 两倍率 | 0.02 | 0.04 |
| --- | ---: | ---: | ---: |
| 整窗物理 MSE 下降 | 6.12% | 9.02% | 4.29% |
| 首帧 MSE 下降 | 4.47% | 2.80% | 4.93% |
| 前五帧 MSE 下降 | 9.08% | 10.21% | 8.73% |
| 末五帧 MSE 下降 | 4.05% | 7.38% | 1.50% |
| 去窗均动态 MSE 下降 | 5.74% | 8.34% | 4.41% |
| lag1 误差下降 | 2.49% | 3.75% | 2.20% |
| lag4 误差下降 | 6.26% | 7.66% | 5.73% |

在逐元素核验一致的十个共同目标时点，历史消息头保持 8.90%（0.02）和 7.83%（0.04）的改善。倍率各自使用一次已经发出的原生 20 帧轨迹。已有冻结空间预测、完全纯历史空间预测、经验组合以及强直接基线同窗计分。 [共同目标时点](transfer/results/common_clock.csv.gz) · [0.02 MSE](transfer/results/new_settings_rate1_mse.png) · [0.02 修正率](transfer/results/new_settings_rate1_correction.png) · [0.04 MSE](transfer/results/new_settings_rate2_mse.png) · [0.04 修正率](transfer/results/new_settings_rate2_correction.png)

## 两个匹配反证

1. **训练底座的身份影响实际留出误差。** 在相同的 224 拟合窗、同一更新顺序、同一物理损失分母和同一冻结留出底座下，三种子全拟合底座的训练比组外底座训练在四类头、两类时距和两个已用面板上降低 **3.38%–8.73%** 的整窗误差。只改变训练头所见的底座时，剩余误差标签和诸如 (b-v) 的条件量都会变化。后续用交叉训练拆开这两者。源留出与旧回放的冻结底座逐窗 MSE 对已存指标的最大偏差低于 (5	imes10^{-8})。全拟合训练仍直接使用真实速度监督，新头的外部文件始终由部署权重产生原冻结预测。 [训练底座配对](exposure/paired.csv) · [组外结果](results/paired.csv) · [全拟合结果](full_fit_results/paired.csv)
2. **独立时序归因未通过。** 追加轨迹上，历史消息头相对同容量当前帧头整窗 MSE 高 **0.04%**，相对 Native 对齐头高 **0.10%**；两个雷诺数组区间均跨零。Native 对齐与当前帧头也只差约 0.07%。保幅错时头相对冻结强点仍有明显收益，历史消息头相对它低 0.86%。历史消息头在 0.04 首帧更稳，当前帧头和 Native 对齐头分别较旧强点高 2.64% 和 2.13%。历史消息头额外的方向来自纯历史端点与纯历史空间场的差，但它继续使用含 Native 的共同冻结底座和当前帧路径。由此得到的新证据针对残差训练匹配与首帧表现。两种正序信息源在整窗上的独立优势仍待证明。 [匹配模型定义](innovation_fields.py) · [冻结迁移配对](transfer/historical_message_pairs.csv)

按每帧的冻结运动增量  `q = v − v_spatial`  分解新修正方向，历史消息头在 0.02 的净 MSE 改善约 **97.08%** 来自正交分量。在 0.04，平行分量使 MSE 增加 (3.86\times10^{-6})，正交分量使 MSE 降低 (1.51\times10^{-4})。当前帧头有相似的方向分解。这个实测分解可以区分新残差场与只调幅的改动，其本身不能判定跨帧消息的因果作用。 [有符号能量和净增益](transfer/direction_leads.csv.gz)

离线诊断使用真值为每帧 16 个块拟合有符号基方向，且把已出场的底座动态和历史方向也放进共同基。仅取当前方向的投影上限约 38%–40%，Native 对齐约 53%–57%，保幅错时约 54%–60%。同秩错时基上限更高。这说明较大的拟合空间自身就能产生大的离线下降。诊断从预测路径隔离。 [真值投影上限原始数据](results/target_informed_span.csv)

## 运行与复核

每个匹配头 14,307 参数，运行 600 更新，记录 240、480、600 的轨迹。六个组外或全拟合种子套件共 14,400 次更新。第一个优化步的输出逐元素等于冻结底座，第四步的当前、消息和注意力评分梯度均大于零。真值投影在训练完成后单列。同设施追加设置的三个种子全集在读目标前冻结并写入新缓存。迁移没有新增主干采样。首次冻结后的部署启动遇到缺失导入，修复后复用同一权重、冻结规则和已发原生档案，重新写收据后才开始本轮迁移发行和评分。 [原启动记录](transfer_missing_import_rejected.log) · [迁移发行收据](transfer/issued.json)

独立单窗入口以四个已使用回放窗核验了 24 个输出，每个窗只产生一次四步 Native，标签为 99、66、33、0。最大逐点漂移约 0.000541。A100 上共享发行的中位耗时约 484 毫秒，新增读出约 2.1 毫秒。12 条独立确认保持封存。 [独立推理](issue_innovations.py) · [实际时序与耗时](online.csv)

```bash
source ./env.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for seed in 42 7 109; do python run_innovations.py --seed "$seed"; done
python score_innovations.py results 42 7 109
python fit_exposure.py
for seed in 7 109; do python replicate_exposure.py "$seed"; done
python score_innovations.py full_fit_results in_fit_42 in_fit_7 in_fit_109
python score_exposure.py
python transfer_innovations.py --freeze-only
python transfer_innovations.py
python transfer_effects.py
python transfer_direction.py
python issue_innovations.py --audit
python issue_innovations.py --full-fit-exposure --arm history --seed 42 --rate 1 observed.npy prediction.npy
```

追加迁移与反例都表明，下一轮应优先确定训练底座改变的是监督剩余误差的分布、合法 Native 条件量的分布，还是两者的匹配。在该因果拆分后，再对历史消息头做只替换新增 Native 输入的等参重训。外部静止圆柱的公开几何数据已完成文件头验证，可用作驱动力与时距变化的单独压力测试。 [匹配训练协议](EXPOSURE_PROTOCOL.md) · [外部数据资格](../external_cylinder/RESULTS.md)
