# 固定强神经点之后的首段检查

冻结 prior_final 作为同一个加回点。四组使用相同样本、种子 42、结构、域尺度和抽样顺序，固定第 360 和第 720 步评分。保持真实完整 20 帧损失。三个输入条件的物理观察和已有预测与原实验一致，纯历史增量组屏蔽 Native 特征。所有组仍使用同一个冻结强点，因此这个纯历史增量对照的完整输出也调用主干。没有把新九文件补测的真值或预测用于训练、定参或此处评分。 [锁定对照](PROTOCOL.md)、[真正匹配的训练身份](screen42/receipt.json)

在原开发集的六条受控圆柱轨迹上，720 步移动递推相对冻结强点的首帧 MSE 增幅由 **100.81%** 缩小至 **15.70%**。前五帧由高 **19.63%** 变为低 **2.12%**，末五帧降幅由 **4.04%** 缩至 **1.48%**。这几个数使用同一批原开发文件和同一个强点分母。新读出的整窗 MSE 比强点低 **1.79% [1.33%, 2.25%]**，比同容量并行低 **1.80%**，比固定网格低 **1.63%**，比只读历史的附加分支高 **0.20%**，该区间跨零。输入原生后的独立价值在强底座上没有得到确认。 [逐文件配对](screen42/paired.csv)、[绝对分数](screen42/absolute.csv)、[受控数值圆柱完整 20 帧](screen42/canonical_numerical_controlled_cylinder_canonical_mse.png) · [修正率](screen42/canonical_numerical_controlled_cylinder_canonical_correction.png)

实测转态比冻结的 prior_final 低 **2.89%**，比原来固定 SimpleRes 的强基线高 **15.05%**，比同容量并行低 **0.32%**。不晋级这一改锚版本。此前的 SimpleRes 底座和新九文件中的受控圆柱范围证据保留。 [实测完整 20 帧](screen42/activity_source_transition_mse.png) · [修正率](screen42/activity_source_transition_correction.png)

12 次原开发窗口在线复核都用了同一原生轨迹的四次去噪，物理 MSE 相对最大漂移低于 3.7×10⁻⁵。预检曾按改后的锚点重估域尺度；其汇总和原始回执单独保留。上表来自复跑使用原实验已锁域尺度的配对对照。 [实际入口记录](screen42/online.csv)、[首次尺度预检](scale_preflight/receipt.json)、[独立核验](verify.log)

```bash
source env.sh
python fit.py
python issue.py --audit
python verify.py
python issue.py native_material obs.npy forecast.npy
```
