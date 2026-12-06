# 由观测内短误差学习新的局部速度修正

## 数据与实现

本轮固定现有七候选普通岭预测，端到端学习附加速度场。模型接受当前实测20帧、同次 DiPred 轨迹和合法候选。在真实观测内的 8、12、16 帧前缀分别发出两个辅助四帧预测，后四帧实际观测只标记相应短误差。共享局部网络按截点顺序汇总。逐预测帧解码由学习得到的两个标量场构造局部旋转与梯度分量，再加共同粗尺度向量分量。有限差分使用网格索引和非周期边界，没有使用压力、固体边界、额外去噪或未知真实物理坐标。卷积分量是学习坐标，速度场整体可兼有旋转和散度。场的唯一分解仍取决于边界条件。[实验登记](PROTOCOL.md) · [有界及开放边界的分解](https://bhatiaharsh.github.io/docs/pubs/2014_TVCG_nHHD.pdf)

所有主对照 37,796 个可训练参数，固定同一完整20帧物理 MSE、训练数据、优化器和同样窗口顺序。直接向量头与差分头共享一切输入和粗分量；无符号与空间错位只改变误差通道；严格纯历史模型使用 X-only 候选和同结构历史参考。拟合 2,199 个已登记窗口，源验证 372 个窗口、63 个原始文件、11 个域–时距单元。官方分割均按文件独立，上一轮额外排除同参数组的 196 个窗口本轮恢复为原官方拟合成员。因此本轮与上一轮的百分比不能按训练集完全相同来解读。原源验证文件只用于筛选、复核和误差诊断。缓存登记、真实窗口与训练曲线均随版本发布。[源身份](source_selection_identity.json) · [权重、步数和梯度](potential_42_900_identity.json) · [原始训练曲线](potential_42_900_train.csv)

## 900 步，三个种子

下表按每个原始文件等权，先求各域–时距的物理风险，再取风险比的几何平均。百分比以**同次核对的冻结岭**为分母。

| 处理 | 完整20帧 | 去窗均动态 | lag1 | lag4 |
|---|---:|---:|---:|---:|
| 有符号差分速度头 | +4.28% | +3.53% | +2.28% | +2.83% |
| 同容量直接向量头 | +3.46% | +2.59% | +1.04% | +1.85% |
| 无符号误差差分头 | +4.18% | +3.64% | +2.28% | +2.92% |
| 错位误差差分头 | +3.67% | +3.22% | +2.04% | +2.51% |
| 独立纯历史重训 | +0.08% | 约 0.00% | +2.14% | +1.00% |

普通数值圆柱的两个采样间隔，有符号差分相对岭改善 **11.58% / 14.19%**，相对同容量直接向量头改善 **2.85% / 5.13%**。三种子各自相对直接头均为正。相对独立纯历史重训仅为 **1.87% / 0.91%**，按原始轨迹配对区间为 −2.46% 至 +7.01%、−0.78% 至 +2.33%。在受控圆柱，相对纯历史重训为 **7.68% / 2.89%**，区间分别为 +5.12% 至 +10.77% 和 −0.08% 至 +5.27%。原实测有符号差分相对岭恶化 **0.80%**，三个种子均恶化。各权重独立训练，区间把同一文件所有种子视作同一原始观测单位。差分头对局部增量的优势依赖工况，普通数值圆柱较清楚，原实测缺少同类收益。[三种子逐文件配对](repeated/paired_seeds.csv) · [全部绝对值和动态量](repeated/domains.csv)

残差方向投影进一步区分了换权和新场。种子42普通数值圆柱两个采样间隔，沿已有七候选方向的部分只贡献相对岭的 **1.86 / 1.03 个百分点**，其正交部分贡献 **10.05 / 12.42 个百分点**。这次增加的确实是库外的空间方向。原实测源中，正交部分反而使误差增加约 **1.30 个百分点**。这一投影按整窗只扣候选的线性张成，未排除更宽任意局部非线性组合的解释。[输出分解](action_domains.csv) · [原始对齐和能量](action_windows.csv.gz)

## 追加对照

双倍预算后，相对同容量直接头的综合领先缩至0.35%。独立删去回测误差的三种子对照与完整版本几乎持平。改以纯历史预测为同一中心也没有消除旧设施中的主干输入伤害。这三组对照及原始分数见[预算、去误差、共同历史中心](FOLLOWUP_RESULTS.md)。

## 已开封设施的反例

使用之前固定缓存的八条 MeshGraphNets 数值圆柱和八条 NTNU 实测水槽，每条两个窗口，共32个。按三种子平均，有符号差分相对旧岭分别改善 **7.26% / 7.55%**，但误差分别约为独立纯历史重训的 **3.24 倍 / 2.73 倍**。NTNU 上同窗 FFORMA6 与经验逆误差也更强，MeshGraphNets 上普通凸组合更强。这次复放读取已发布冻结缓存，零次重新调用主干。两处已开的数据保持开发角色。另按既有不可变索引规则，以网格元数据登记了12条未开封 MeshGraphNets 轨迹，同一旧 ROI 12 条都通过。该登记没有读取速度、压力或未来标签；模型比较仍需满足晋级条件才使用这12条。[设施逐文件回放](development/file_scores.csv) · [未来队列协议](MESH_EXTENSION_PROTOCOL.md) · [只含网格的登记](mesh_extension_reservation.json)

## 复现

```bash
source ../shadow_operator/env.sh
export PYTHONPATH="$PWD:$PWD/..:$PYTHONPATH" OPENBLAS_NUM_THREADS=1
python differential_data.py source_selection sim_validation valid fit sim_fit train
python train_differential.py
python train_differential.py --seed 7
python train_differential.py --seed 109
python train_differential.py --budget 1800
python train_differential.py --arms no_error history_anchor history_anchor_withdrawal
python train_differential.py --arms no_error --seed 7
python train_differential.py --arms no_error --seed 109
python train_differential.py --arms no_error --budget 1800
python score_differential.py --seed 42 7 109 --arms potential direct unsigned shifted history no_error --output repeated
python score_differential.py --budget 1800 --arms potential direct unsigned shifted history no_error --output budget1800
python score_differential.py --arms potential direct unsigned shifted history no_error history_anchor history_anchor_withdrawal --output anchor
python action_decomposition.py
python audit_differential.py --issue
python replay_development.py
python paired_ensemble.py --report repeated
python plot_differential.py --report repeated
python issue_differential.py observed_20.npy predicted_20.npy
```

入口接受 `[2,20,32,64]` 或批格式物理速度。最初 BF16 深度卷积在本机 PyTorch 无可用内核，未完成一次更新；后续统一改用 FP16 混合精度和梯度缩放，物理残差与损失保持 FP32，保留首轮错误回执。真实窗口的因果、空间边界和结构梯度通过核对。六条独立推理路径均在实测输入复跑。差分 Native 路径一次原生调用、四次去噪，A100 单窗中位数约166 ms；纯历史零次去噪、约123 ms。全路径复跑与冻结输入缓存的最大物理速度差小于1.56×10⁻⁵。[独立推理回执](issue_audit.csv) · [失败记录](train_bfloat16_rejected.log) · [输入核对](numerical_audit.json)

[源实测完整20帧物理 MSE](repeated/figures/source_selection_source_stride1_mse.png) · [数值圆柱相对 Native 的完整20帧修正率](repeated/figures/sim_validation_numerical_cylinder_stride1_correction.png) · [逐帧原始数据](repeated/physical_leads.csv.gz)
