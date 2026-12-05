# 冻结 DiPred 的全场条件信息实验

[研究结果](RESULTS.md) · [独立推理](predict_context.py) · [输入和采样身份](../reference_error_states/inputs.json) · [权重、实测耗时与核验回执](verification.json)

## 阅读起点与已核对证据

独立分支 full-field-context 从 reference-error-states 的 bded064 开始，上两代为 e8a28b7、35284f4。此次核对时远端 corr、pdf 分别为 28a7423e、05b324e2。新方法、检查点和原始记录均位于本目录。

| 已有结果 | 查证位置 | 留下的问题 |
|---|---|---|
| 三状态检测主要能识别显著误差；专项训练条件符号也仅得到约 52–55% 的能量加权正确率。条件幅值优势未稳定传递到最终物理 MSE。 | [专项符号监督](../reference_error_states/sign_focus_means.csv)、[方向](../reference_error_states/direction_means.csv)、[配对结果](../reference_error_states/paired.csv) | 合法历史场中的空间布局是否能补充符号信息？ |
| 首帧短波形校准收益约 13%，到第 9–12 帧约 0.1%；历史组混合模型相对强直接的窗均改善约 2.38%，去窗均项恶化约 0.18%。 | [短波形逐帧](../reference_error_states/complement.csv.gz)、[窗均与动态](../reference_error_states/performance.csv) | 同一新读出能否改善较晚的提前量？ |
| 已有连续局部读出使用 1×1 后接一次 3×3，六组读出通道。更早工作已检验较大空间邻域与移动采样。 | [读出实现](../reference_error_states/error_model.py)、[合法输入](../reference_error_states/common.py)、[训练](../reference_error_states/train_error.py)、[移动读取](../local_wave_crossings/wave_model.py) | 同容量局部与直接访问完整历史能否区分容量和信息范围？ |

## 协议、容量与成本

输入为两分量 20×32×64 真实历史速度。每个样本一次冻结主干、单条轨迹、四个原生去噪时刻 99、66、33、0。所有增量头输入同一个 122 通道张量，依次为历史均值除以 0.1、全部历史距平均值、全部参考预测距历史平均值、已有直接修正后三组各除以 0.02。只有监督/评分读取 y。局部 b 与 v 已经可能含主干提供的全局信息。

| 头 | 显式信息范围 | 新增/可训练参数 | 整链参数 | A100 单样本中位 ms |
|---|---|---:|---:|---:|
| Native | 原始 DiPred | 0 | 1,616,872 | 7.47 |
| 强直接 | 原发布神经头 | 0 | 1,625,612 | 7.93 |
| L | 122 通道，3×3，宽度 32 | 21,104 | 1,646,716 | 8.17 |
| L-wide | 同一邻域，宽度 68 | 66,608 | 1,692,220 | 8.46 |
| G | L 通路加完整有序历史 | 66,632 | 1,692,244 | 8.48 |

G 以 4×4 不重叠卷积保存 8×16 分块位置，每个位置保留 24 个特征。两层线性映射在 128 个空间位置间混合，随后展开到原分辨率并与局部通路相加。映射可区分绝对位置。完整时间顺序在分块编码之前作为独立输入通道。G 和 L-wide 可训练参数仅差 24。计时为整链含特征获取，预热四次、同步三十次取中位。正式 G 的输出为零，计时仍执行其网络。

31 个拟合文件、899 窗；源验证 15 文件、60 窗；旧开发和历史各 12 文件、48 窗。训练按原文件等概率采样，同种子 42、同批次序、每步 8 窗、1,800 步（14,400 抽样），完整物理 MSE 除以固定常数 0.02²。AdamW 学习率 0.001、权重衰减 0.0001、裁剪范数 2。每 75 步评估一次，含零步。L/L-wide/G 依次选 1050、1275、0 步。延长组从相同种子重训到 3,600 步，后半段学习率降为 0.00025。风险头为预测绝对残差的单独监督任务。主结论没有采用风险头或参考线性模型作监督。没有额外主干调用、蒸馏或对未来真实状态的反馈。

[所有拟合窗初筛](screen_windows.csv.gz) 覆盖 899 个窗。其余高维评分在每个拟合文件等距取四个窗，形成固定 124 窗；三组外部评分均覆盖全部规定起点。逐文件配对区间用固定随机种子的 5,000 次文件重采样。旧基线逐起点来自同一父版本，已核对文件和起点集合。独立命令行从真实 X 重放的最大物理速度偏差小于 3×10⁻⁸；单样本文件往返完全一致。新训练 L 对父版本 wide 在四个复核窗上的输出最大差为 5.46×10⁻⁷。原始权重和输入划分见 [上游原生缓存](../residual_state_20x20/results/cache.json) 与 [核验回执](verification.json)。

## 复现

在完整仓库及上游真实数据环境中运行。已有受哈希核验的缓存可直接复用；需要重建时按 [上游数据准备](../reference_error_states/README.md) 生成。完整工程使用仓库内 Corrector-no-gt/env.sh；稀疏工作树可指向含该文件及 error_transfer 包的外部同版本目录。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
cd "$repo_root/research/full_field_context"
export PYTHONPATH="$PWD/../reference_error_states:$PWD/../local_wave_crossings:$PWD/../signed_error_dynamics:$PWD/../local_error_source:$PWD/../observed_wake_modes:$PWD/../residual_state_20x20:$repo_root/Corrector-no-gt:$PYTHONPATH"
python train_context.py mean G --tiny --steps 300
python train_context.py mean L Lwide G --steps 1800
python screen_context.py
python train_context.py raw Lwide G --steps 1800
python train_context.py risk Lwide G --steps 1800
python train_context.py anchor Ganch Panch --steps 1800
python train_context.py extended Lwide G --steps 3600
python fold_check.py
python evaluate_context.py
python source_probe.py
python context_interventions.py
python summarize.py
python verify_context.py
python predict_context.py observed.npy predicted.npy --arm strong
```

独立入口读取 [2,20,32,64] 或 [N,2,20,32,64] 物理速度，不需要标签或本轮训练缓存。可用 --arm L、Lwide、G 重放三个候选。

## 原始方法与本轮实验的关系

- CorrDiff 分开拟合条件均值和剩余分布。本轮分开测量有符号均值和误差幅值，单样本速度的成绩按真实 MSE 计算。[原文](https://arxiv.org/abs/2309.15214)
- FNO 通过算子层进行全场交互，本轮用保留位置的分块混合检验全场可达性，使用容量匹配的局部组。[原文](https://arxiv.org/abs/2010.08895)
- Mori–Zwanzig 的数据驱动框架区分可观测变量、记忆与未解析成分。由既有观测生成的附加特征只能改变现有信息的利用方式。[原文](https://arxiv.org/abs/2101.05873)
- PDE-Refiner 关注预测中遗漏的非主导频率。本轮以正交尺度分解核对真实方向与净贡献，四次原生去噪预算固定。[原文](https://arxiv.org/abs/2308.05732)
