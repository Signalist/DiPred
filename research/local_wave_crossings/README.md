# 局部形变和穿越时刻的实测检验

[结论](RESULTS.md) · [独立推理](wave_forecast.py) · [数据与权重校验](verification.json)

从上轮 signed-error-dynamics 的 35284f4 建独立分支。沿用 [缓存与原始划分](../residual_state_20x20/results/cache.json)。训练、源验证、旧开发、历史分别有 31/15/12/12 条原始实测轨迹、899/60/48/48 个窗口，各队列原始文件互斥。前缀输入直接读取哈希验证过的原始 X，按前 8 帧和后 12 帧切开，在前 8 帧内部计算均值、振幅和运动特征。20→20 主任务使用原始 X、原生预测以及冻结直接预测。窗口内或跨窗口的真实未来速度均只进入监督与评分。

## 模型和训练

四个模型共享读取两分量的卷积编码器，运动头产生随位置变化的二维速度参数及一个随提前量线性变化的项，经过 tanh 限定为每方向每帧 ±3 格的采样速度。解码器读取末帧及其前 1、3、6 帧的历史波动，按目标提前量反向取样，双线性插值，域外用边缘延伸。非递推网络一次输出全序列。fixed 将偏移置零，global 对位移参数作空间平均，local 保留局部位移，envelope 在同结构中用局部 RMS 替换取样的带符号波形。四臂保留同一主编码器和直接路径；fixed 的运动头被屏蔽，其有效自由度更低。另有同权重置零和空间平均干预，仅种子 42。前缀中的 rigid 是父实验的历史相关速度平移基准，沿用父实现的域外补零；主要机制结论来自边界处理一致的神经网络对照。

每个预测任务、臂、种子在拟合队列抽取 8 窗/步、900 步。种子 42、7、109 的取样在各臂内匹配，按原始文件等概率。AdamW 学习率 0.001、权重衰减 0.0001，梯度范数上限 2。损失为全窗物理 MSE 除以 0.02²，每 75 步在源验证按轨迹等权选最低者，包括零步。前缀零增量为末帧保持，正式 20 帧零增量为强直接。迁移实验以相同预算训练独立读出，短时预测器只提供合法特征，监督目标始终来自真实数据。

## 穿越定义与诊断

半带宽取该点该分量历史 RMS 波动的 0.25 倍与训练集分量下限的较大者。下限从拟合观测历史的绝对中心化样本中位数确定，同样乘 0.25，时空各隔一点取样。仅当末观测相对初始参考值处在带外，才定义起始符号。真实或预测场首次超过反向带宽为首次穿越，两端采用相同阈值。前缀参考为 8 帧局部均值。20→20 的参考为逐帧强直接输出，起始锚点为最后观测减第一个直接预测；这两个任务的时刻指标应各自解读。全窗 MSE 保留带内、带外及未出现事件的全部点。

及时事件 F1 的分子是允许相差一帧的匹配数的两倍，分母是预测和真实事件数之和。未发生的时刻记作 H+1；另存含删失的绝对时间误差、两边均报事件的条件时间误差及精确命中。先在同一原文件内汇总起点和种子的事件数再算 F1，再平均原文件。经验时刻表按训练数据的分量、起始符号、标准化起始幅值分组估计是否报事件，以及三帧命中窗质量最大的时刻。

离线时刻读出在观测窗内预测 12 个首次穿越时刻及未发生类。读出共享网络规模、训练样本、训练标签与决策规则，比较逐点合法历史、历史加冻结固定坐标波形、历史加冻结局部波形。训练 750 步、batch 8，仅以源验证负对数似然选点，事件概率超过一半时报三帧概率质量最大的时刻。这个读出只用于检验波形中有哪些可读信息。所有实际预测均直接从真实速度监督取得。轨迹配对区间按原始文件重采样 5,000 次，不含新工况不确定性。

## 复现

在完整仓库 checkout 使用父项目 CUDA 环境。需准备父实验已登记的真实数据、冻结权重和两个缓存目录，本目录不复制原始流场。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
export PYTHONPATH="$repo_root/research/signed_error_dynamics:$repo_root/research/local_error_source:$repo_root/research/observed_wake_modes:$repo_root/research/residual_state_20x20:$repo_root/Corrector-no-gt:$PYTHONPATH"
cd "$repo_root/research/local_wave_crossings"
python fit_wave.py prefix
python score_wave.py prefix
python timing_probe.py
python fit_wave.py future
python score_wave.py future
python transfer_wave.py
python paired_extra.py
python event_energy.py
python figures.py
python verify_wave.py
python time_forecast.py
python wave_forecast.py observed.npy predicted.npy --task future --arm local
```

独立入口支持无 batch 或有 batch 的 [2,T,32,64] 物理速度数组，prefix 接收 8 帧，future 与 transfer 接收 20 帧。单样本 A100 实测，原强直接整链约 7.67 ms，加入局部读出后 9.34 ms，冻结短时模型的迁移版 9.58 ms。每个数为四次预热后、GPU 同步的三十次中位数。主干调用和原生四步去噪均保持原预算。前缀模型 13,998 个参数，20 帧局部模型新增 18,094 个参数，迁移版训练 15,272 个参数并另用冻结前缀模型。逐窗、逐文件、逐种子、逐帧与所有训练曲线均保存在本目录。[计时](timings.json) · [回放核验](verify.log)
