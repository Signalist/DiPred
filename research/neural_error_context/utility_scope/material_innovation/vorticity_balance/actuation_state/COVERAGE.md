# 实测外迫状态可辨识性的开发覆盖

RealPDEBench 受控圆柱由强迫横向振动驱动。公开数据说明在轨迹标识中记录了 Reynolds 数和 0.5–1.4 Hz 外迫频率。 这里只用已发开发窗的原件标识做离线标签清点。模型未来只读当前真实速度窗口及已知采样间隔。 [官方数据说明](https://realpdebench.github.io/datasets/controlled-cylinder/)

已核对三折源与留出原件互斥。留出快档的 20 帧首尾覆盖 **0.228–0.494 个外迫周期**，慢档为 **0.456–0.988 个周期**。第 0、1、2 折留出分别有 **2、1、0 个**该折未见的标称频率值。下一项应给见过的和未见过的频率分别计分，在原 Reynolds 组留出的情况下比较保留时间顺序的观测、时间错配及活动量。实际预测收益必须在相同冻结强 p 下单独验证。 [按折与时距记录](coverage/by_fold.csv)

```bash
source ../native_directional_response/env.sh
python audit_coverage.py
```
