# 数值数据与复现

本目录发布实测输入、实际发出的预测、训练和评估数值以及自动化校验。新实验权重、模型热身、优化器与完整训练语料留在本地运行目录。根级清单为 [manifest.json](manifest.json)。无需 Git LFS。

## 直接读取

- [逐更新步曲线](statistics/training/) 按阶段和位置分表。每行保留种子、方法、位置、损失、更新步、近似 epoch、学习率、λ、目标 ρ、优化更新之前的同批训练和选择集 MSE、原始与加权损失、梯度范数、全局和各层余弦、裁剪记录、批平均谱及有效秩和谱隙。向量字段 `sigma_mean` 以 JSON 列表存于 CSV。协方差定义为 `M Mᵀ / 128`，所以训练曲线中奇异值均值对应 `M/√128`。导出实测帧的 `__sigma` 对原始矩阵直接分解。
- [实验注册表](statistics/registry.csv) 以 `id` 关联步曲线、终点选择误差及 [训练回执](statistics/receipts.json)。`screen` 和 `extended` 为 40 步筛选，`full` 为 600 步正式训练，`warm` 为共享 300 步热身。固定 λ 压力对照为 12 步。每步选择分数是同一轮更新前的值。裁剪后范数由实际裁剪前范数与该 PyTorch 版本的乘法系数复算，同时保留原生记录的裁剪上界。更新后的终点在注册表及 [选择集逐窗评分](statistics/selection_scores.csv.gz) 中。
- [校准批数据](statistics/calibration_batches.csv.gz) 记录相同八个拟合批、共同参数梯度、梯度余弦、谱及计算 λ 的系数。全局 `cosine` 只计算同时有两项梯度的参数。未被当前 tap 影响的层用空值表示。`weighted_applied_svd_grad_norm` 和 `applied_ratio` 反映投影后的实际使用梯度。后者与原始加权项可独立比较。
- [短程网格](statistics/screen_grid.csv) 给出每个位置与损失的实际 λ 和 ρ。固定 λ 的改善使用相同 12 步纯 MSE 对照。ρ 网格使用同 40 步纯 MSE 对照。这两个阶段都用选择集，不用于对历史测试结果作推断。
- [逐轨迹逐 Lead 逐速度分量](statistics/test_by_track_lead_channel.csv.gz) 每行在同条原始轨迹的 829 个窗口内求均值。包含 MSE、相对主干及 SimpleRes 的改善率、余弦、修正能量 Q、对齐 A、选择集固定幅值后的 MSE、净 MSE 改善和 Relative L2。分开裁决不同分量，不把速度模长替代原 u/v。
- [配对区间](statistics/paired.csv) 在原始轨迹内平均种子，按原始轨迹重采样 5,000 次。`lead=0` 表示完整 20 帧。[种子分数](statistics/paired_seed.csv) 保留同种子对照，[逐 Lead 汇总](statistics/test_by_lead_channel.csv) 可直接画曲线。

## 数值流场和谱

[流场索引](statistics/field_manifest.json) 指定每个轨迹、实际帧索引、采样间隔、网格、物理/模型归一化及相同窗口下的模型集合。源 HDF5 的原始 u/v 历史和标签均以 64×128 保存。冻结主干实际计算在 32×64 上进行，所有方法的修正和预测均保留其完整计算分辨率。源样点及模型预测均来自原始记录或模型实际输出。源网格坐标原精度保留。另附一条受控圆柱轨迹，按最低登记 Reynolds 和文件顺序选择起点 0。源 Arrow 原始数值与经哈希核验的历史模型网格均随包发布。圆柱模型网格用原研究的 2×2 面积池化，保留真实原网格源数据。

原翼型测试队列是同一测量几何。三条翼型代表轨迹按预先规定的三个 Reynolds 档及匹配无约束模型表现选择，起点取该轨迹 Native 的中位误差窗。沿所有方法共用同一 `shared.npz`。其中 `residual_gt` 同时是 `error_before`。Native 的最终场与共享主干数组相同。HDF5 若缺实体/流体域标注，用索引中的缺失状态表示，`measurement_valid` 只表示源观测有限。它不能充当翼型实体或流体掩码。

每个方法文件用 `corrector, pred, error_after` 存物理量。部分模型附 `latent_shallow, latent_deep`。谱的多数组用 `场名__指标` 命名，涵盖完整奇异值、累计能量、有效秩、前五左右向量、相邻秩 4 投影距离和四个主角度。构造 (σ_k u_k v_k^T) 即得相应带符号模态，物理 patch 可通过 `pixel_shuffle(4)` 写回原网格。代码支持拼装共享数组与模型数组并核对 SHA。

~~~python
import json
from pathlib import Path
from research.svd_position.verify import read_case

report = Path('reports/svd_position')
release = json.loads((report/'statistics/field_manifest.json').read_text())
entry = release['windows'][0]
arrays, window, model = read_case(report, entry['trajectory'], 'SimpleRes')
print(arrays['history'].shape, arrays['pred'].shape, arrays['error_after__sigma'].shape)
~~~

## 复现实验

从 DiPred 根目录执行。需要已经通过上一轮 `replay` 和源审计的 `cache`，包括 fit.pt、selection.pt、archive、历史测试主干缓存。它们的内容哈希需与上一轮协议一致。运行 Python 3.8、CUDA PyTorch、NumPy、pandas 和 h5py。另取一个不覆盖其他工作的 `run` 目录。数值包检查只要求 Python、NumPy，提供 `--source` 时再使用 h5py 核对原始 HDF5。

~~~bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=.cache/svd-position
cache=/path/to/previous/.cache/residual-research
raw=/path/to/realpdebench-competition/data/train_real
cylinder=/path/to/Corrector-no-gt/.cache/complement
arrow=/path/to/RealPDEBench/controlled_cylinder/hf_dataset/real
report=reports/svd_position
stats="$report/statistics"

python -m research.svd_position.train screen "$cache" "$run"
python -m research.svd_position.select extend "$run"
python -m research.svd_position.train extended "$cache" "$run"
python -m research.svd_position.select full "$run"
python -m research.svd_position.train full "$cache" "$run"
python -m research.svd_position.evaluate freeze "$run" "$cache" "$raw" "$run/test"
python -m research.svd_position.evaluate score "$run" "$cache" "$raw" "$run/test"
python -m research.svd_position.summarize "$run" "$run/test" "$cache" "$stats"
python -m research.svd_position.export "$run" "$cache" "$raw" "$run/test" "$stats"
python -m research.svd_position.transfer "$run" "$cache" "$raw" "$cylinder" "$stats"
python -m research.svd_position.attribution "$run" "$cache" "$raw" "$stats"
python -m research.svd_position.export_cylinder "$run" "$cache" "$arrow" "$cylinder" "$stats"
python -m research.svd_position.verify index "$report"
python -m research.svd_position.verify verify "$report" --source "$raw" --arrow "$arrow"
~~~

可选制图使用 Noto Sans CJK SC 的 OTF 字体文件，命令如下。统计表和 NPZ 均可独立制图，无需加载模型权重。

~~~bash
python -m research.svd_position.figures "$report" /path/to/NotoSansCJKsc-Regular.otf "$report/figures"
~~~
