# 复现与数据角色

在仓库的 `Corrector-no-gt/` 目录运行。受控 PDE 可在纯 CPU 上从零生成训练和确认轨迹。圆柱 PIV 从公共归档按字节范围下载选定的测量段。翼型 DiPred 需要 GPU 和 RealPDEBench 竞赛版 NACA4418 原始 `train_real` HDF5，文件名与完整 SHA-256 在[数据指纹](results/data_provenance.csv)中。远端仓库的 `reliability/`、`results/residual_dynamics/protocol.json` 与 `Corrector-no-gt/` 为同级目录；旧工作区使用相邻的 `Corrector/`，加载器支持两种布局。

已有结果、权重及盲测封存清单位于 `residual_evolution/results` 和 `weights`。训练或重新生成数据请在单独副本中进行。以下命令覆盖该副本中相应结果。本机保留了历史空间子空间实验的表和权重。

## 数据与运行环境

```bash
export DIPRED_DATA_ROOT=/path/to/competition/data/train_real
source env.sh
python -m residual_evolution.audit provenance
python -m residual_evolution.audit algebra
```

可用 `DIPRED_SOURCE_ROOT` 明确指定含 `reliability/` 与原协议的目录。实际训练环境为 A100 80 GB、Python 3.8、PyTorch 1.14.0a0+44dac51、NumPy 1.22、pandas 1.5、h5py 3.11。纯 CPU 路径另在空虚拟环境以 PyTorch 2.2.2+cpu 实测。

## 翼型的参数估计及评分

```bash
python -m residual_evolution.sensitivity --arms A --seeds 7
python -m residual_evolution.sensitivity --arms rank2 half matched --seeds 42 109
python -m residual_evolution.position --seeds 109 42 7
python -m residual_evolution.distill --seeds 42 109 7
python -m residual_evolution.propagate
python -m residual_evolution.recurrence
python -m residual_evolution.intervention --seeds 42 109 7

python -m residual_evolution.score --names native analogsplit analogdiagonal
python -m residual_evolution.score --seeds 42 109 --names C D E rank2 half matched
python -m residual_evolution.score --seeds 42 109 7 --names A frame prior shared frame_norm prior_norm shared_norm scalar scalar_lock frame_norm_lock frame_lock flat stage distill distill_lock
python -m residual_evolution.score --names prop_ordered prop_reversed prop_shuffle prop_shared prop_diagonal prop_blockreset prop_reencode prop_bridge prop_meanlock prop_parity prop_even prop_null prop_paritylock prop_evenlock
python -m residual_evolution.score --names ar_direct ar_within ar_rebased ar_scrambled ar_smooth ar_locked
python -m residual_evolution.score --seeds 42 109 7 --names direction_plus direction_minus direction_shuffle direction_energy direction_fixed direction_shared direction_early direction_late
python -m residual_evolution.cost
```

`prop` 与 `ar` 使用闭式回归，文件名中 42 是与冻结背景匹配的标识。这两组的点估计没有独立的神经训练随机种子。三个 A 头各自按训练数据拟合位置侧估计器、缩幅和方向干预。42 的 A、109 的 A 以及 42 的估计器沿用 f2daceda 的冻结结果。固定先验随当前阶段和 lead 改变；窗内共享时所有帧共用一个位置投影；`norm` 只匹配方向投影后的增量范数。`scalar` 用训练集闭环风险在五个全局缩幅中选择；`stage` 用训练监督误差拟合分阶段最小二乘；`distill` 用训练先验的投影范数拟合三个标量，发布时无需位置估计器。

## 受控训练、冻结与独立确认

在纯 CPU 虚拟环境中可使用以下依赖。初次实验按开发、封存、确认的顺序执行。验证已发布封存时保留其原权重并直接运行 `confirm`。若跨 PyTorch 版本重新拟合，应在独立工作副本使用新的封存并比较数值；二进制序列化哈希用于保护同一轮封存。

```bash
# 在单独的源码副本、Corrector-no-gt/ 下执行
python3.8 -m venv .venv-residual-cpu
source .venv-residual-cpu/bin/activate
python -m pip install -r residual_evolution/requirements-cpu.txt
# 归档随仓库发布的旧清单，让该副本建立自己的训练封存
seal_backup=$(mktemp -d)
for experiment in controlled shear deformation; do
  mv "residual_evolution/results/${experiment}_freeze.json" "$seal_backup/"
done
python -m residual_evolution.controlled train --fitseeds 71301 78221 22207
python -m residual_evolution.controlled dev
python -m residual_evolution.controlled freeze
python -m residual_evolution.controlled confirm
python -m residual_evolution.shear smoke
python -m residual_evolution.shear freeze
python -m residual_evolution.shear confirm
python -m residual_evolution.deformation train
python -m residual_evolution.deformation dev
python -m residual_evolution.deformation freeze
python -m residual_evolution.deformation confirm
```

四谐波的文件 `controlled_{dev,confirm,confirm_shift}*` 保存两个主干、两个符号可辨识条件和各个拟合重复的成绩，`curve` 表为 800 个逐帧总体均值。实物网格重建核对了 Fourier 系数空间的 MSE。第一份剪切确认表 `shear_confirm` 保留固定初始基底移植失败，第二份 `deformation_confirm` 使用另一批初始条件，检验能产生新模式的特征线表示。后者与前者用不同的速度族和初始条件，不能在两表之间做逐轨迹配对。

如果只核对发布权重，在未改动的源码副本使用上述 CPU 环境，分别运行 `python -m residual_evolution.controlled confirm`、`python -m residual_evolution.shear confirm` 和 `python -m residual_evolution.deformation confirm` 即可。此模式直接验证原封存的权重和代码指纹。

## 外部圆柱 PIV 与汇总

```bash
source env.sh
python -m residual_evolution.external freeze
python -m residual_evolution.external acquire
python -m residual_evolution.external score
python -m residual_evolution.analyze
python -m residual_evolution.details
python -m residual_evolution.audit files
python -m residual_evolution.audit external
python -m residual_evolution.figures
```

此组命令在独立 CUDA 环境与未重新训练的发布权重上运行。外部实测与受控实验的逐帧文件均已发布，只重算汇总和图时可以从 `analyze` 开始。

公开源为 Renn、Palmer 与 Gharib 的 [CaltechDATA 记录](https://data.caltech.edu/records/g2z1f-nex65)。默认把 12 个记录段缓存在 `.cache/caltech-piv`，可用 `DIPRED_CALTECH_CACHE` 指向其他目录。`external_sources.json` 记录 6 个原文件的形状、下载范围对应的两个记录段以及各分量原始切片的 SHA-256。原测量数据使用发布者的数据许可，仓库保留获取代码、来源和评分。

## 如何读表

- `frames_*.csv.gz` 的行键是轨迹、初始化起点、模型、种子与预测帧。双分量均值给出点 MSE。`windows_*.csv.gz` 同时给出窗均误差、块内波动误差、能量、中心化场相关、时间 lag 1 相关、位置能量分布的总变差距离和跨窗增量误差。
- `trajectory.csv.gz` 与 `paired.csv.gz` 保存轨迹级数据与描述性 95% 配对区间。首 400 帧使用两个起点。800 帧只使用有足够参考帧的起点 40；起点 400 的完整参考到 440 帧。区间 4,000 次重采样。位置误差等损失以百分比下降计，相关性以绝对差计。
- `position_diagnostic_*.csv` 是 A 自身轨迹上共同历史投影和幅值诊断，每个起点抽取第 1、2、5、10、20 窗。带 `oracle` 的表项仅作离线诊断。`directional_common_*.csv.gz` 在共同历史上严格等均值、等能量，拆分初始化活跃区和 5 帧提前量。`ar_teacher.csv.gz` 分开记录代入真上一帧误差和连续使用自身预测的结果。
- `controlled_paired.csv.gz` 先在每个新前缀内合并双未来及训练重复，随后对独立前缀重采样。`external_paired.csv.gz` 的抽样单位是 6 个实验工况，另列各 Re 自身的相对效应。与 NACA 的百分比在各自数据集内计算。

## 发布副本完整性

从仓库根目录进入 `Corrector-no-gt/` 后运行 `sha256sum --quiet -c residual_evolution/SHA256SUMS`。该清单覆盖本轮源码、权重、报告、图和结果表，也覆盖所用旧修正器的代码与模型。首次运行先校验发布副本，再在工作副本重训。压缩表的时间戳或 PyTorch 序列化细节可能随重建变化，重建比较使用轨迹键和数值。[受控实验的空环境对账](results/cpu-reproduction.json) · [CUDA 独立源码目录对账](results/gpu-reproduction.json)
