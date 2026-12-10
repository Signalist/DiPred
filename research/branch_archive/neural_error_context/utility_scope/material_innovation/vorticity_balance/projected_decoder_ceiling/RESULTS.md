# 固定强融合后的细网格剩余误差

三种子、完整 20 帧实测。细网格神经修正相对冻结逆 MSE 融合降低 **1.26%** MSE，相对同参数的细网格粗特征对照降低 **0.48%**，相对仅遮蔽显式 Native 细节的重训降低 **0.15%**。整体改善集中于实测圆柱，四个数值开发面板仍有退化。 [三种子配对](score_repeat/paired.csv) · [逐文件、逐时段误差](score_repeat/file_scores.csv)

## 表达余量与实际可学收益

将未来真值仅用于最小二乘诊断。固定 V 与逐帧 4×4 块的两条预测分歧，实测开发面板完整 MSE 的可达降幅为 8×16 网格 **34.93%**、16×32 网格 **48.95%**、全网格 **53.01%**。源实测三个训练折的 8×16 上限为 33.03%–34.03%，16×32 为 47.34%–48.68%。实测去窗均动态误差的可达降幅为 31.50% 和 47.39%，一帧增量分别为 10.43% 和 37.29%。这些动态指标来自整窗 MSE 最优解。四个数值面板也有明显的 8×16 可达余量，虽然实际学习头在那里产生负收益。对线性空间解核对了插值伴随、两方向正交投影和法方程，完整审计的最大相对法方程残差为 1.98×10⁻⁶。 [诊断协议](PROTOCOL.md) · [原件级上限](score_ceiling/paired.csv) · [求解收敛](ceiling/convergence.csv.gz)

真实训练仅用过去、同次合法 Native 及其冻结专家预测，并以真实未来物理 MSE 监督。从细网格读取的当前速度、实际预测分歧和提前量，与粗格插值对照共享同一个 12,554 参数读出。过去误差支持统一保持粗格。增加空间采样令主要卷积理论乘加约从 31.5M 增至 125.9M，每窗仍调用一次原生 DiPred。下表为种子 42、7、109 的预登记 480 步结果。每档先按原件等权计分，再等权平均两档相对降幅。

| 原实测参照 | 细查询 MSE 改善 | 95% 组区间 |
| --- | ---: | ---: |
| Native | +55.939% | [+51.057%, +60.393%] |
| SimpleRes | +55.806% | [+50.703%, +59.968%] |
| 强 Native 神经专家 | +7.440% | [+4.843%, +8.107%] |
| 冻结逆 MSE 融合 | +1.262% | [+0.794%, +1.962%] |
| 已有组外标量校准 | +0.820% | [+0.120%, +1.341%] |
| 同种子 8×16 双方向读出 | +0.728% | [+0.577%, +1.514%] |
| 16×32 解码，粗输入插值 | +0.479% | [+0.354%, +0.715%] |
| 16×32 解码，显式 Native 细节替换 | +0.147% | [+0.125%, +0.282%] |

细查询的绝对实测 MSE 为 0.00094115 `(m/s)²`，冻结逆 MSE 融合为 0.00095199。三个种子的改善为 1.34%、1.25%、1.20%。首帧误差上升 5.96%，前五帧上升 0.15%，末五帧下降 1.38%。去窗均与窗均场分别降低 1.04% 和 1.66%。一帧增量误差上升 0.20%，四帧增量误差下降 0.48%，两项分组区间均跨零。数值面板整体误差增加 3.04%–3.36%。上述 Native 消融只衡量显式细节的条件增益，强加回点以及其他通道仍包含 Native 信息。 [每种子来源](score_repeat/) · [预登记输入匹配](FINE_QUERY.md)

## 训练预算与来源覆盖

种子 42 在一致初值、样本顺序和四个匹配结构下延长至 960 步。480 步对原结果的逐帧 MSE 最大复现差 1.43×10⁻⁷ `(m/s)²`。960 步实测相对 V 改善 1.57%，相对只给粗输入的 16×32 读出仍改善 0.37%，相对匹配 Native 细节重训改善 0.14%。四个数值面板的退化扩大到 4.73%–5.63%。延长纯实测训练保留小幅实测机制信号，跨源退化未获缓解。 [预算对照](score_budget/paired.csv) · [重跑数值一致性](score_budget/seed42_reproduction.csv)

同一结构与固定 V，在相同更新、匹配原件槽位、两档完整物理时距下替换源数据。种子 42 每折 480 步，三种来源共 4,320 次更新。正值表示相对冻结 V 改善。

| 拟合来源 | 实测整窗改善 | 四个数值面板整窗改善 |
| --- | ---: | ---: |
| 纯实测 | +1.65% | −2.96% 至 −2.49% |
| 实测与数值各半 | −1.57% | +8.57% 至 +8.91% |
| 纯数值 | −6.98% | +9.51% 至 +10.09% |

同样的细网格结构遇到数值监督后可以修正数值强点，纯实测训练的退化不能由输出分辨率解释。混合源保留数值收益的代价是实测退化，数值上的首帧与一帧增量也仍偏差。混合源涵盖两类可用原件，已匹配每步总槽位和更新量。下一步检验从当前合法观测估计的尺度与噪声特征能否调节共享状态，并用相同参数的无条件重训检验它能否同时保留两域收益。 [覆盖协议](COVERAGE.md) · [真实配对](score_coverage/paired.csv) · [源原件与批次](coverage/receipt.json)

## 外部回放与原生入口

旧 Poitiers 回放固定种子 42，实际观测间隔 0.10 秒，使用源等效 0.04 秒建模。细查询相对强逆 MSE 融合 MSE 高 0.62%，相对既有强学习融合高 3.51%，组文件区间均跨零。相对显式 Native 粗化的重训，MSE 降低 0.14% [0.01%, 0.19%]。主分数仍缺跨设施稳健性。回放在打开已用未来标签前写入预测缓存和发报回执。 [历史回放结果](facility/poitiers/paired.csv) · [先发报回执](facility/poitiers/issue.json)

两个真实时距各从一个合法观察窗运行原生四次去噪。缓存路径与现场路径的最大速度 RMS 差是 3.35×10⁻⁶ m/s，现场读取未来标签为零。两个实测冷启动样本来自共享计算环境，原始延迟保存为审核记录。首次回放因新增模型属性名与继承的冻结头冲突停在合法发报阶段，修正后重跑。源外原件从未作为本轮拟合样本，独立确认仍封存。 [现场回执](online/measured_42_fine_actual_480/receipt.json) · [首次失败日志](failures/replay_head_name_collision.log)

## 复现

```bash
source env.sh
python audit_decoder_ceiling.py --smoke
python audit_decoder_ceiling.py
python score_decoder.py ceiling
python fit_fine_query.py --smoke
python fit_fine_query.py
python score_decoder.py fine
python repeat_fine_query.py --seed 7
python repeat_fine_query.py --seed 109
python repeat_fine_query.py --seed 42 --steps 960
python score_fine_repeat.py repeat
python score_fine_repeat.py budget
python replay_fine_poitiers.py
python issue_fine_query.py --audit
python fit_fine_coverage.py
python score_fine_coverage.py
python verify_grid_experiments.py
```

实际预测入口为 `python issue_fine_query.py --input observed.npy --output predicted.npy --rate 1`，输入为物理速度 `(2,20,32,64)`，原生预测仍是 20 帧。 [实测完整 20 帧 MSE](score_repeat/measured_original_1_mse.png) · [相对 Native 修正率](score_repeat/measured_original_1_correction.png) · [完整逐帧数据](score_repeat/curves.csv)
