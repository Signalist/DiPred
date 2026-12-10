# 强直接预测的参考误差状态

[研究结论](RESULTS.md) · [缓存和原始文件/起点索引](inputs.json) · [在线入口](predict_error.py) · [核验回执](verification.json)

本分支从 local-wave-crossings 的 e8a28b7 建立；其父 signed-error-dynamics 为 35284f4。冻结同一 DiPred、归一化、原生采样器、SimpleRes 和强直接网络。重复历史工作只用于核对原始结果。新研究仅考察显著负、近参考、显著正三状态与条件幅值，另以首次显著正误差为单个时刻诊断。没有增加主干采样、未来观测回填、蒸馏或固定模板监督。

## 帧、监督与数据身份

20 帧物理速度 X 产生一次 20 帧预测 b，原生去噪时刻为 99、66、33、0；冻结直接头产生 v。物理 MSE 使用两个速度分量、32×64 全网格和所有指定帧。主要标签 e=y−v。短波形只从同一 X 的末 8 帧生成，诊断 w−v 与 e 的对齐时严格限定 1–12 帧。两个短波形网络均取父提交的种子 42；各比较读出都保持这一输入身份。短时模型、主干、直接头和上下游派生缓存的 SHA-256 已保存。拟合 / 源验证 / 旧开发 / 历史分别为 31/15/12/12 个原文件、899/60/48/48 窗。拟合队列中的上游模型和新增时刻头曾使用这些轨迹。所有选步仅使用源验证；旧开发与历史均为探索性，无独立盲确认声明。[上游原始张量哈希、分割、尺度与权重](../residual_state_20x20/results/cache.json) · [复核的短波形权重](verification.json)

阈值取拟合文件等权的每分量剩余误差 RMS，全提前量共用。低于 −τ、位于闭区间 [−τ,τ]、高于 τ 三类覆盖所有点。首次进入正状态从窗首开始计数，保留第 1 帧进入及第 21 类“20 帧内未发生”，没有资格掩码。时刻分布由单独的 21 类 softmax 监督，逐帧状态由独立的三分类边际评分。时刻先验按分量从拟合集取 21 类频率，时刻头以验证多类 NLL 选步。时刻 F1 的诊断规则是窗内发生概率大于 0.5 时报告概率最大的事件帧，允许相差一帧；物理评价始终逐帧严格对齐。

## 神经对照与成本

- 主编码器的合法输入为历史绝对均值、全部 20 帧历史相对均值、全部 20 帧参考预测相对均值和已有修正量 v−b。使用共同的 1×1 和 3×3 卷积编码器。概率与幅值通过两个输出组计算。负、正幅值大小为 τ × (1 + softplus)，中性幅值为 τ × tanh。主前向只对预测概率和预测幅值取加权和，初始化增量为零。无约束直接读出具有线性连续路径和非线性读出通道，MT 共用这个读出。普通直接回归的无监督概率通道不参与连续修正，wide 额外将这些通道用于连续输出，实现所有参数均参与回归的容量对照。
- 所有连续模型采用全场物理 MSE 除以 0.02²，MT 和 mix_ce 另加 0.1 倍状态交叉熵，mix_zero 的交叉熵权重为零。mix_cond 再加 0.25 倍真实类别对应的幅值监督平方误差除以 0.02²。真实类别只索引该单独的损失项，从不进入主预测路径。选步均依据源验证完整物理 MSE。训练日志包含实际预测损失、CE、总损失和梯度。单独按同批拟合数据计算每个辅助项对编码器的加权梯度大小及与预测梯度的夹角余弦。[梯度核对](objective_gradients.csv.gz)
- 经验对照使用训练数据的分量和提前量先验，另比较历史波动 RMS、当前预测相对历史均值以及两者共同分箱的条件频率。所有分箱以训练阈值 τ 为单位，幅度边界为 0.5、1、2；相对预测边界为 −1、−0.25、0.25、1。训练文件等权，类别计数加十个对应先验的伪观测。state_only 仅优化逐帧多类 NLL；最后的符号检验仅在拟合集中类别非中性的点优化条件正负 NLL。评估组合预测时，事件概率和幅值都由合法输入产生，完整场 MSE 保留所有点。离线提供真实类别的结果单列。[特权原始评分](oracle.csv.gz) · [合法替换评分](legal_controls.csv.gz)
- 表示比较为独立的同容量读出试验。第一组的共同输入为绝对均值、参考预测与已有修正，42 个通道位置留给原始历史、短波形差或主任务时刻分布。第二组 rep_plus 在每臂的共同输入中额外保留全部原始历史，检验附加价值。未满 42 通道的表示补零。时刻头在拟合集上预训练并冻结，对下游读出没有整管线折外训练。读出训练目标始终为实测速度。只有得到的全场速度预测计入主成绩。
- AdamW 初始及全程学习率 0.001，权重衰减 0.0001，主试验梯度范数上限 2，每批 8，按原始文件等概率抽窗口，跨臂同种子同顺序。每 75 步验一次，含零步。主试验先筛 900 步，再以 1,800 步和种子 42、7、109 检查预算。各表示读出 900 步，时刻头取公共种子 42。两个标签专项诊断均 1,800 步。先聚合文件内起点与种子，再按原文件等权；成对区间使用 5,000 次文件重采样。不同工况过少和模型选择带来的不确定性没有包含在区间中。
- A100 单样本、相同 20→20 输入，强直接整链中位数 7.51 ms，加概率混合后 7.94 ms，全容量直接和其他方法沿用同样的一次主干四次去噪。计时为预热四次、GPU 同步三十次的中位数。各主增量模型 21,104 个参数，原主干及冻结直接头分别为 1,616,872 和 8,740 个参数。输入文件往返、同批缓存重放和逐帧 MSE 恒等式均已核验。[计时和权重身份](verification.json)

## 从原始论文落实的约束

TrajGRU 先生成空间连接的位置，再对前一隐状态取样、聚合并做门控更新。父实验移动读取的是已经观测到的速度场。本轮先检验误差状态能否贡献于物理修正，结果不足以引入动态循环连接。[Shi 等，2017，模型第 3 节](https://papers.nips.cc/paper_files/paper/2017/file/a6db4ed04f1621a119799fd3d7545d3d-Paper.pdf)

PhyDNet 的 PhyCell 在潜空间做受约束的推进，并在有观测时用编码观测校正；互补分支学习其余视频动力学。本轮在起报时刻估计误差分布，之后仅使用既有合法输入。DiPred 的剩余误差有单独的监督定义。[Le Guen 与 Thome，2020，模型方程 6–7](https://openaccess.thecvf.com/content_CVPR_2020/papers/Le_Guen_Disentangling_Physical_Dynamics_From_Unknown_Factors_for_Unsupervised_Video_Prediction_CVPR_2020_paper.pdf)

DILATE 以软时间对齐度量形状差异，并对对齐路径偏离同一时刻单独计时序代价。本轮分开检查首次事件与连续场，全部物理 MSE 均保留真实提前量。[Le Guen 与 Thome，2019，第 3 节](https://papers.nips.cc/paper_files/paper/2019/file/466accbac9a66b805ba50e42ad715740-Paper.pdf)

PDE-Refiner 先预测下一状态，再通过不同噪声尺度的细化学习非主导频率分量。本轮有依据检验的是参考误差符号；实验没有建立某个遗漏频带可预测的证据，沿用冻结的四次去噪预算。[Lippe 等，2023，算法与训练目标](https://proceedings.neurips.cc/paper_files/paper/2023/file/d529b943af3dba734f8a7d49efcb6d09-Paper-Conference.pdf)

## 复现

使用完整仓库与上游的实测缓存。默认缓存位置为 /tmp/dipred-residual-state-20x20、/tmp/dipred-observed-wake-modes，本轮新派生缓存默认放在 /tmp/dipred-reference-error-states，可用 DIPRED_REFERENCE_CACHE 更改。以下为在独立复现 checkout 中的命令。独立推理只需物理量纲 [2,20,32,64] 或 [N,2,20,32,64] 的历史观测及权重，无需标签或本轮拟合缓存。

```bash
repo_root=$(git rev-parse --show-toplevel)
source "$repo_root/Corrector-no-gt/env.sh"
export PYTHONPATH="$repo_root/research/local_wave_crossings:$repo_root/research/signed_error_dynamics:$repo_root/research/local_error_source:$repo_root/research/observed_wake_modes:$repo_root/research/residual_state_20x20:$repo_root/Corrector-no-gt:$PYTHONPATH"
cd "$repo_root/research/reference_error_states"
python prepare_state.py
python benchmark_states.py
python train_error.py clock rep_history rep_fixed rep_local rep_clock direct wide mt mix_zero mix_ce
mkdir -p screen900
for arm in clock rep_history rep_fixed rep_local rep_clock direct wide mt mix_zero mix_ce; do
  cp "${arm}_42.pt" "${arm}_42_train.csv.gz" screen900/
done
python train_error.py direct wide mt mix_zero mix_ce mix_cond --steps 1800 --seeds 42 7 109
python train_error.py rep_history rep_fixed rep_local rep_clock --seeds 7 109
python train_error.py rep_plus_history rep_plus_fixed rep_plus_local rep_plus_clock --seeds 42 7 109
python train_error.py state_only --steps 1800
python score_error.py
python summarize_error.py
python directions.py
python sign_check.py
python audit_focus.py
python gradient_check.py
python case_view.py
python verify_error.py
python predict_error.py observed.npy predicted.npy --arm mix_ce --seed 42
```
