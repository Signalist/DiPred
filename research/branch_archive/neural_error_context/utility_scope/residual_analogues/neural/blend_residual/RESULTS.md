# 固定各半基准之外的圆柱改正

冻结纯历史与 Native 相关预测各半的物理场，训练自由残差，同时要求每帧每个 8×16 块的新增输出与两个点之差正交。四臂使用完全相同的 49,912 个可训练参数、28 条训练文件和实际 20 帧物理 MSE。历史及错配臂只替换新增查询，所有方法都沿用相同含一次原生发报的固定底座和投影。验证是原六条开发原始文件及以前用过的九条同设施文件，各自单列两种倍率。 [预登记](PROTOCOL.md) · [训练和数据身份](records/receipt.json)

| 720 步，原生递推相对固定各半的整窗改善 | 快采样 | 慢采样 |
|---|---:|---:|
| 六个原开发文件 | +3.71% [−2.61%, 8.28%] | −1.48% [−4.54%, 1.68%] |
| 九个已登记复放文件 | +4.85% [−1.14%, 10.82%] | +1.03% [−2.82%, 4.94%] |

正值表示物理 MSE 下降。九文件快采样的绝对风险为改正后 **2.002×10⁻³**、各半基准 **2.103×10⁻³**。在相同物理时刻的快、慢目标上，九文件相对各半分别低 4.94%、2.62%，区间都跨零。快采样有改善信号，首帧却分别比各半高 **37.50%** 和 **39.64%**。九文件相对同容量并行、历史和空间错配均没有稳定优势。同样局部修正能量时，快采样原生递推比空间错配低 0.46%，慢采样高 1.05%，区间均跨零。六文件中的快采样相对等能量历史低 **1.61% [0.52%, 3.23%]**，仍未胜错配和并行。 [逐文件配对和物理时钟](records/paired.csv) · [同能量诊断](records/equal_energy_paired.csv)

## 相同原始文件数的交叉拟合

用同一套四组端点、同一网络和数量完全匹配的 21 条端点拟合文件，比对后级训练时端点是否见过该原始文件。旧冻结底座从未重训，后级模型在完全相同的最终端点上评价。相对使用包含本文件端点的条件，使用排除本文件端点的原生后级读出，在原六文件快、慢倍率分别高 **10.11%**、**5.53%**，在九文件分别高 **8.34%**、**6.15%**。四项配对区间都支持恶化。排除本文件的后级增量在留出面板上的能量为对应控制的 **1.34–2.09 倍**。这项实验没有用交叉拟合消除可见的过度新增修正。单纯修复端点拟合与后级训练重叠没有建立独立的 Native 优势。 [匹配交叉拟合](CROSSFIT.md) · [逐文件和方向](crossfit/paired.csv) · [样本与权重核验](verify_crossfit.log)

## 物理场与真实发行

原试验核验 **57,120** 条真实逐帧及 **13,440** 条等能量记录；分文件交叉拟合再核验 **11,760** 条真实逐帧。独立输入入口在原生/历史新增查询、两倍率共 12 个实际窗口复算，均为一次原生轨迹与四次去噪。A100 单窗暖启动中位数约 **422–425 ms**，最大速度场误差约 **1.5×10⁻⁴**。留存过并发计时作为非独占条件记录，正文使用串行复测。12 条独立确认未打开。 [在线回执](records/online.csv) · [并发计时](records/online_contended.csv) · [核验](issue.log)

[九文件快采样完整 MSE](records/registered_replay_rate1_mse.png) · [快采样相对 Native](records/registered_replay_rate1_correction.png) · [慢采样完整 MSE](records/registered_replay_rate2_mse.png) · [慢采样相对 Native](records/registered_replay_rate2_correction.png) · [交叉拟合曲线](crossfit/registered_replay_rate1_mse.png)

```bash
source env.sh
OMP_NUM_THREADS=4 python tangent_blend.py
OMP_NUM_THREADS=4 python issue_tangent.py --audit
OMP_NUM_THREADS=4 python crossfit_blend.py
OMP_NUM_THREADS=4 python verify_crossfit.py
OMP_NUM_THREADS=4 python issue_tangent.py native_recurrent observed_20.npy forecast_20.npy
```
