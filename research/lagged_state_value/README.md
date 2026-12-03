# 上一物理帧的空间隐状态值不值得保留？

本目录承接 `residual-state-20x20@6fd33c75`。本轮开始时远端、检出 HEAD 相同，工作树干净。旧 [实现与报告](../residual_state_20x20/RESULTS.md) 中，probe 的 state、current_state 使用更新后的同帧状态；predicted_previous 才滞后一帧，且为解码增量。Encoder.time 是 20×20 稠密线性层，初始化还使用全窗均值。k4 更新连接将 16 通道分成四组，每组读取一个不同滞后。旧开发的 k1 对 FIR 的整窗 MSE 降幅为 −0.602%，可在上级研究目录 results/paired.csv 核对。上一轮对照测量的是整个已训练预测器，本轮直接评价同一公共当前特征条件下的读出。结论见 [RESULTS.md](RESULTS.md)。

## 共同协议

- 固定已发布第 7,000 步直接网络以及输入标准化，目标为实测速度减去「原生预测＋冻结直接修正」。原生主干与直接基线均见过原实验规定的数据，直接网络和旧状态网络拟合了 31 条源训练轨迹，15 条源验证轨迹用于选权重。冻结主干预训练身份沿用原 checkpoint；本轮分折仅针对新增状态网络与读出。源集有 899 个拟合窗口和 60 个验证窗口，旧开发和历史各 48 窗、各 12 条原始轨迹。所有主要评分在校验过的相同浮点缓存进行；在线仍为单轨迹四次原生去噪。
- 共同输入是冻结直接编码器产生的 16 维 (a_t)、当前直接预测 4×4 双通道 patch 的 32 维物理值、截距、提前量、提前量平方和合法当前输入 RMS。A 的额外 16 个槽为零。主要头为 68×32 线性映射。B 填入全窗 FIR 的上一表示，C 填入 k1 或 k4 的上一隐态，D 填入上一解码增量的 16 维固定随机投影，E 填入同帧隐态。history_feature 和 encoder_prev 分别来自公共编码器、k1 的状态编码器上一特征。各头独立拟合。k4_last4 和 fir_last4 读取最近四个完整表示，补零缺失滞后，将 64 维映到同一固定 16 维；full4 保留全部 64 维，使用配对的 116×32 读出。k4 的对照均仅配种子 42。
- 三折按原始文件划分，分组由种子 421 在排序后的文件名上打乱生成。每折用另外两折估计状态输入标准化并监督训练 FIR、k1（种子 42、7）及 k4（种子 42），每臂 1,200 次更新、batch 12。源验证每 100 步选一次，含零更新。cross 在保留折拟合读出；seen 在同一状态网络见过的循环下一折拟合读出。published 使用旧网络和全部 31 条拟合轨迹。random 使用同种子随机初始化的状态权重与同一折特征尺度。每个状态网络有独立读出。各折的权重、标准化、数据清单及验证日志均保存在 fold 目录。[使用清单、哈希与原始源缓存索引](receipt.json)
- 三个岭惩罚 0.001、0.03 和 1 在训练矩标准化后使用，对各头按源验证物理 MSE 独立选择。诊断标量 beta 也只使用源验证数据，由对齐和能量解析计算，统一限制在 [0,2]。原始与校准结果分开。主要诊断对第 2–20 帧各给出一项读出，首帧沿用相同直接预测。部署级 whole 实验从零初始化的线性神经层开始，800 步 AdamW（0.0003，batch 12），在每个时间点都输出增量，以完整 20 帧真实 MSE 拟合。每 50 步在源验证选模。
- prefix 在输入投影前为不可见预测帧构造遮盖输入，仅保留其合法历史观测通道。三角时间混合分别累加可见帧的完整投影和未来帧的已遮盖投影。状态初始化的均值只取全测量历史编码；公共当前头仍读取原始全窗特征。测试与逐帧显式遮盖后重新编码的结果比较。该控制只约束 corrector 显式读取的预测帧，同次主干内部仍作联合 20 帧预测。
- 逐窗和逐帧 CSV 在 scores/ 下按模式、折、种子分开。alignment 为两倍剩余误差与增量的内积，energy 为增量平方能量，两者之差等于物理 MSE 降幅。conditional.csv.gz 的内积基准是已固定的 A。轨迹内平均起点、折和种子，按原始文件配对 bootstrap 5,000 次；这里的区间条件于当前数据、已训练状态和冻结基线。[逐轨迹数据](trajectory.csv.gz) · [配对区间](paired.csv) · [20 帧完整曲线](curves.csv) · [实测成本](cost.csv)

## 复现与独立推理

在完整检出中准备原实验的 CUDA/PyTorch 环境及冻结主干。缓存缺失时，用父实验 state_data.py 从原始 HDF5 重建。当前机器实际运行时从同一父提交的旧发布检出导入 Corrector-no-gt 依赖。配置如下。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
export PYTHONPATH="$repo_root/research/residual_state_20x20:$repo_root/Corrector-no-gt:$PYTHONPATH"
cd "$repo_root/research/lagged_state_value"
python -m unittest -v test_protocol
python experiment.py
python readouts.py
python experiment.py --prefix
python readouts.py --prefix --folds 0 1 2
python readouts.py --random-control --folds 0 1 2
python whole_window.py
python conditional.py
python analysis_tables.py
python infer.py --audit
python audit.py
python infer.py --input measured.npy --output forecast.npy --kind whole --arm k1_prev --fold 0 --seed 42
```

入口接收一个实测前缀，输入、输出都为物理单位的 `[2,20,32,64]`。各协议单元测试使用真实流场，覆盖标签扰动、前帧/同帧对齐、零增量、oracle 入口隔离、折分组和编码前限制。成本回执还校验从实测前缀开始的输出与缓存、读出评分记录一致。
