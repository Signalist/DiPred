# 单次 DiPred 发报中的阶段方向与帧间残差

## 结果

冻结 DiPred 的权重、归一化及四次原生去噪。对每个样本输入 20 帧，输出一次 20 帧单轨迹预测。校正使用同次发报的终态和阶段、历史帧及历史内已观测后缀。未来真值仅用于离线投影、训练或评分。以下以原始轨迹等权的完整 20 帧物理 MSE 计，正值表示 MSE 降幅。实测与数值分开，两个时距的原始分数保留。

| 原实测留出，种子 42 | 比较参照 | 整窗 MSE 变化 |
| --- | --- | ---: |
| 阶段差离线真值投影 | 冻结强点 | +15.8362% |
| 阶段差合法有符号线性读出 | 同一冻结强点 | +0.0171% |
| 神经阶段差读出 | Native / SimpleRes | +51.0443% / +50.8872% |
| 神经阶段差读出 | 同一冻结强点 | +0.1105% |
| 神经阶段差读出 | 同容量自由场 / 同预算直接读出 | −0.3778% / −1.4200% |
| 神经阶段差读出 | 等秩历史方向 / 先前有符号匹配 | −1.2236% / −2.2083% |
| 阶段方向对齐历史 | 同一方向空间、原阶段坐标 | +0.8553% |
| 阶段方向对齐历史 | 事先错位历史对齐 | +0.4089% |
| 有符号观测支持投到阶段方向 | 绝对值 / 错位支持 | +0.0314% / +0.0133% |
| 跨四帧块传输预测动作 | 同容量非递推 / 同权重重置 | +0.0044% / −0.0790% |

神经阶段差相对冻结强点的按组区间为 [−0.9067%, +0.9777%]，相对同预算直接读出为 [−1.9838%, −0.7309%]。同一方向空间改坐标的两个区间都跨零。有符号支持的两项匹配对照也跨零。传输相对并行的区间为 [−0.0980%, +0.0642%]。固定权重重置后的改善作为机制诊断，结论依据同时包含匹配重训。阶段线性投影只向三个等秩局地方向选系数，15.84% 衡量该结构在给定范围内的可达余量。全部逐原件、逐提前量、动态和配对结果见下列记录。[线性诊断](score/probe_measured/paired.csv) · [神经读出](score/source_measured_42/paired.csv) · [坐标](score/coordinate_measured_42/paired.csv) · [支持投影](score/projected_measured_42/paired.csv) · [帧间传输](score/transport_measured_42/paired.csv)

### 原生网格与观测内细尺度支持

128 个已用留出窗在原生 32×64 网格复发。原实测冻结强点的高频余带占快、慢两档 MSE 的 42.39% 和 33.98%。离线高频阶段差投影的整窗 MSE 降幅为 4.20%、2.55%，同秩终态方向为 4.85%、3.30%。低频阶段投影为 15.65%、16.02%。已有粗网格诊断漏掉部分高频机会，全网格结果仍未显示阶段差相对终态的独立价值。原生张量由回执所列冻结版本及已用源数据复发，原始网格缓存体积较大，通过复现命令生成，仓库保存覆盖表、哈希及评估结果。[缓存回执](full_resolution/receipt.json) · [实测频带配对](bands/measured/paired.csv) · [混合训练频带配对](bands/mixed/paired.csv)

细尺度分支学习过去窗口内部的短预测，以已观测后缀构造误差，并只输出 4×4 单元均值为零的增量。原实测上，有符号分支相对混合冻结强点降低整窗 MSE 1.0625%，相对同预算混合直接读出降低 1.2699%，比最强同域时钟参照高 11.3037%。相对同容量绝对值、错位支持及历史查询的整窗 MSE 降幅分别为 −0.0597%、+0.0043%、+0.0052%，三个按组区间均跨零。按文件与时距等权的频带分解中，有符号和绝对值分支分别降低细尺度 MSE 2.898% 和 3.145%。细尺度增量可拟合一小部分误差，有符号支持的独立收益未建立。[配对评分](score/fine_mixed_42/paired.csv) · [按窗频带分解](fine/mixed_42/window_bands.csv) · [逐帧物理分数](fine/mixed_42/physical_leads.csv.gz)

### 旧设施与推理审计

Poitiers 的 5 个已用原件覆盖 35 个窗。固定混合训练阶段模型的整窗 MSE 比当地既有强学习组合高 4.70%，比 Native 低 37.71%。该结果是开发复放。两个时距、两种训练来源的在线入口均核对单窗四次原生去噪及零未来标签读取，在线和缓存最终输出最大 RMS 差为 1.28×10⁻⁵ m/s。全网格重发和在线审计合计 528 次原生去噪。训练回执合计 50,400 步正式优化更新，候选为单种子筛选，12 条独立确认仍封存。[旧设施配对](facility/paired.csv) · [实测在线审计](online/measured_stage_updates/windows.csv) · [混合训练在线审计](online/mixed_stage_updates/windows.csv)

阶段方向的主要缺口在从合法输入估计正确符号和幅度。当前结果同时限制了阶段坐标、已测试的预测动作传播和细尺度回测读出。当前候选仍落后于各自最强的同域参照；Native 和 SimpleRes 的大部分差距来自冻结底座。本轮不晋级。下一轮优先检验合法观测的局部可解析性是否能跨原件预判方向可靠性，并在固定强直接输出下设置纯历史和同容量非递推参照。独立确认待候选达到晋级条件后使用。

## 复现

在本目录运行。历史数据、权重、划分和代码 ID 位于各子目录的 `definition.json` 和 `receipt.json`。训练目录包含完整每步日志，配对评分保留首帧、前五帧、末五帧、窗均、去均动态及一帧和四帧增量。曲线来自完整 20 个真实逐帧汇总点，宽高比 5:2。

```bash
source env.sh
for role in measured mixed; do
  python probe_directions.py --role "$role"
  python fit_stage.py --role "$role" --seed 42
  python coordinate_stage.py --role "$role"
  python fit_projection.py --role "$role"
  python fit_transport.py --role "$role"
  for family in probe source coordinate projected transport; do
    python score_stage_directions.py "$family" "$role" --seeds 42
  done
  python issue_stage_directions.py --role "$role" --audit
done
python capture_stage_bands.py
python score_stage_bands.py --role measured
python score_stage_bands.py --role mixed
python fine_stage_readout.py
python score_fine_readout.py
python replay_stage_directions.py
```

独立推理入口接受观测速度 `float32` 数组，布局为 `(2, 20, 32, 64)`，速度单位 m/s。`--rate 1` 对应 0.02 秒，`--rate 2` 对应 0.04 秒。模型角色、训练折和候选需在调用前固定。

```bash
python issue_stage_directions.py --input observed.npy --output corrected.npy --rate 1 --role measured --fold 0
```
