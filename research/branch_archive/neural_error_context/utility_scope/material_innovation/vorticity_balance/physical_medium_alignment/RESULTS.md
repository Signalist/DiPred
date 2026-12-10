# 同工况实测与数值圆柱的残差方向比较

在已用开发数据上配对 **16 个原件配置、64 对 20→20 窗口**。档案里两侧原始时间步均为 **0.005 s**，实际预测间隔为 **0.02 和 0.04 s**。面积降采样后，实测有效横纵格距约 **4.67、5.03 mm**，数值约为 **5.06、5.42 mm**。两侧的观测终点时间核对到 20 微秒以内，按各自真实未来独立计分。方向试验由原已发单轨迹和强组合构造，新去噪计数为零。 [坐标和配对原始表](direction_audit/matched_roster.csv) · [数据背景](https://realpdebench.github.io/datasets/controlled-cylinder/)

在 0.02 秒档，实测余差约 **35.1%** 落在小于 4 cm 波长，数值约 **12.9%**。8–16 cm 波长分别占 **20.4%** 与 **41.3%**。移除逆 MSE 及纯历史方向后，相对各自强组合的完整物理风险，原生差异方向在实测和数值分别降低 **0.132%** 和 **0.035%**。根据两边误差配成相同的相对作用能量后，分别降低 **0.132%** 和 **0.069%**。统一到 0.04–0.40 秒的实际时点，原生方向的相对等能量收益在实测和数值分别为 **+0.015%** 和 **−0.451%**。因此，同一物理尺度和能量条件下仍存在方向与时距交互。 [波段占比](direction_audit/observation_band.csv) · [相同能量的逐窗比较](band_controls/matched_windows.csv.gz) · [汇总](band_controls/summary.csv)

两边的辅助有符号误差方向在相同相对作用能量下分别使整窗误差增加 **0.143%** 和 **0.239%**。对观察内的 0.04 秒辅助预测，同时滤平输入与计分目标时，实测误差低约 **58%**。保持原观测目标并且只滤平输入时，实测误差反而约为原始预测的 **5.0–5.25 倍**，数值为 **3.4–3.8 倍**。低通降低了平滑目标的难度，现有试验没有把介质差异归因于 PIV 测量噪声。 [同目标观察内误差](auxiliary_filter/summary.csv) · [方向及签名对照](direction_audit/signed_blocks.csv.gz)

## 等样本替换介质的真实训练

同工况、同端点、同间隔的源交集原有 48、48、56 对窗口。只用两边都拥有原始去噪阶段缓存的完整文件后，三折各有 **36、36、48** 对。每个训练臂每折使用同样数量的不同窗口及同一组逐步抽样槽。混合组固定把每条训练轨迹的一个端点换成数值资料，另一个保留实测。三种子四臂各 240 步，合计 **8,640** 次更新，每臂 **33,720** 个参数。原始试跑因部分源数值窗口没有阶段缓存而退出；按哈希注册筛选后，浮点 DCT 重建的窗均残留也触发检查。在物理速度输出上显式消除舍入残留后复训，核验通过。 [源坐标核验](source_grids/receipt.json) · [逐槽匹配与初始梯度](coverage_fits/42/receipt.json)

下表给出 240 步三种子整窗 MSE 相对固定双专家组合的降幅，正值代表改善。实测与数值仍使用各自真实的速度标签。

| 训练介质 | 实测留出 | 数值留出 |
|---|---:|---:|
| 仅实测 | −2.66% | −24.85% |
| 仅数值 | −34.39% | +10.63% |
| 同工况混合 | −3.09% | +8.02% |
| 同工况混合，观察运动对照 | −3.04% | +8.05% |

混合签名头相对等范数运动对照，在实测误差高 **0.049%**，数值高 **0.037%**。数值专训头相对冻结专家组合的正收益约 **10.63%**，相对基于同一批窗口、此前已发布的强数值正交读出反而高 **22.50% [14.32%, 29.15%]**。实测侧也保留实际更强的原专家组合。跨介质性能主要受训练介质影响，现有有符号支持信息的独立优势仍未建立。 [原件和 Reynolds 组配对](coverage_score_42_7_109/paired.csv) · [逐种子](coverage_score_42_7_109/by_seed.csv) · [绝对 MSE](coverage_score_42_7_109/absolute.csv)

[实测 20 帧 MSE](coverage_score_42_7_109/measured_original_1_mse.png) · [实测相对 Native 修正率](coverage_score_42_7_109/measured_original_1_correction.png) · [数值 20 帧 MSE](coverage_score_42_7_109/original_endpoints_1_mse.png) · [数值相对 Native 修正率](coverage_score_42_7_109/original_endpoints_1_correction.png)

下一项将已发布强数值预测固定为数值加回点，同时保留实测强专家组合。先重建源折上的真实强锚点并核验对照，再检查同物理带中是否有独立超出组合方向的剩余部分。独立确认仍封存。

## 复现

```bash
source ../native_directional_response/env.sh
export PYTHONPATH="$PWD/../spatial_scale_residual:$PWD/../actuation_state:$PYTHONPATH"
OPENBLAS_NUM_THREADS=1 python audit_directions.py
OPENBLAS_NUM_THREADS=1 python score_band_controls.py
OPENBLAS_NUM_THREADS=1 python control_observed_filter.py
for seed in 42 7 109; do
    OPENBLAS_NUM_THREADS=1 python fit_medium_coverage.py --seed "$seed"
done
OPENBLAS_NUM_THREADS=1 python score_coverage_training.py
```

独立入口为 `python issue_medium_readout.py --input observed.npy --output predicted.npy --rate 1 --dx 0.004675 --dy 0.005031`。格距为样本的有效物理格距，示例数值对应核验原件。单个实测审计记录四次原生去噪并输出 20 帧，和缓存评分逐帧 MSE 的最大绝对差为 **7.47×10⁻⁹ (m/s)²**。 [独立调用日志](standalone_check.log)
