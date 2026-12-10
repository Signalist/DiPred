# 上游扰动的已观测到达与未来误差

在 8 条实测开发原件、32 个窗口的观测内留出末四帧，已测上游速度的匹配延迟相对同距反向、原位延迟和供体反序分别降低 MSE **32.40%、32.02%、15.74%**。它仍比保持末观测值高 **61.40%**，四个 Reynolds 组配对区间的误差增幅为 **41.76%–169.94%**。这些是对同一受支持空间带的配对相对变化。上游延迟携带时间结构，短时直接预测仍不足以超过持续性。 [观测内对照](representation/observed_tail_paired.csv) · [每窗距离、延迟和幅度](probe/observed_hindcast.csv)

把同一波形投影到强组合之外并配平能量后，相对冻结强组合，受支持的前五帧中部空间带 MSE 高 **0.060%**，整窗 MSE 高 **0.0017%**。整窗配对区间为 **[−0.0026%, +0.0110%]**。这个中部空间带和前五帧仅占组合剩余总平方误差平均 **2.89%**。真值辅助的正向调幅整窗最多改善 **0.0086%**，放开正负和幅度约束也只能改善 **0.0103%**。同样归一化、不做投影的速度差与强组合的整窗差距接近零。只取供体原波形或纯缩幅时，离线无约束整窗降幅同样都低于 **0.020%**。这些上限均限于单一全窗系数、固定的共同波带以及当前估计出的方向。 [全场及局部逐帧物理误差](probe/forecast_leads.csv.gz) · [离线系数与对齐](ceiling/by_window.csv) · [原波形、缩幅和去投影对照](representation/paired.csv)

本轮瓶颈是已测延迟信号与强组合剩余误差的方向对齐以及有真实上游数据支持的范围。该方向的残差余弦平均 **−0.0026**，32 窗里 14 窗为正。改变固定系数或取消分歧投影都没有释放足够的整窗容量。暂不训练这个波带上的神经读出。该结论适用于已登记的有限距离、网格带及提前量。两批已用开发资料的身份保持明确，独立确认仍封存。下一项先按实际空间尺度和预测段量化剩余误差及其合法方向容量，再选择是否投入可学习的跨尺度残差条件。 [发报及数据回执](probe/issued.json)

```bash
source ../native_directional_response/env.sh
export PYTHONPATH="$PWD/../actuation_state:$PYTHONPATH"
OPENBLAS_NUM_THREADS=1 python probe_arrival.py issue
OPENBLAS_NUM_THREADS=1 python probe_arrival.py score
OPENBLAS_NUM_THREADS=1 python audit_arrival_ceiling.py
OPENBLAS_NUM_THREADS=1 python audit_arrival_representation.py
```
