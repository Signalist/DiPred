# 复现物理时距与空间切向实验

在本目录执行。使用既有 CUDA 环境、项目授权流场数据和 DiPred 发布权重。优先用单独工作树从头重跑，避免替换归档模型及结果。

## 核验已提交产物

```bash
source env.sh
python -m py_compile *.py
python verify.py
```

校验 68 个独立拟合头、654,720 行物理提前量评分（包含各组共同中心的重评分）、62,080 行公共时刻诊断、89,280 行离线空间投影和 39 张图片。核验全部物理误差分解、每窗 20 帧、10 个公共目标的物理提前量、权重及拟合代码的 SHA-256、相同的批次抽样指纹、初始零增量、早期卷积梯度、5:2 图幅及发行去噪次数。三份训练阶段的脚本身份都可从当前源码和压缩快照分别核对。

源选定训练窗为 2199，验证窗为 372，验证文件为 63。高、低尾部训练各去掉 112 窗，选模去掉对应 16 窗，在两个被去掉的原始文件上计算外带指标。雷诺数分界为 3913.5 及 8835.5，由原始工况字段确定。拟合日志每次保留未平滑的训练误差和梯度，按 150 步报告一次验证值。学习候选采用相同 AdamW（学习率 0.0015、权重衰减 0.0005、全局梯度裁剪 3），每头 1200 次更新，共 81,600 次。选模只读保留下来的训练划分与验证划分。三种子统计只平均每文件每参照的风险。各模型的预测场不混合。每域每倍率内按原始文件等权，整体相对值使用各域各倍率的等权对数风险比，重采样单位为原始文件且两倍率成对。

## 缓存与身份

如本机缺少原生缓存，按已有的[配对采样提取步骤](../cadence_train/Reproduce.md)生成六个已登记源角色的缓存。其各角色 `*_identity.json`、逐窗物理收据和 `pair_lineage.json` 记录采样、输入内容、归一化、权重身份与数据划分。只运行该复现文件前段的数据提取命令即可，本实验不重训该目录的旧修正器。

本目录 `clock_data.py` 和 `phase_data.py` 继承已锁定的源窗口、历史锚点、冻结 `state_carry_42_1800.pt` 与观测回测缓存的内容身份。新缓存文件名由上游身份和表征代码哈希构成，重读会复核身份。每个权重旁的 JSON 保留六个角色的输入哈希、实际样本数、批序和选模步。默认缓存位于本机临时目录，可使用 `DIPRED_PHYSICAL_CLOCK_CACHE` 和 `DIPRED_PHASE_SPACE_CACHE` 指向独立的临时位置。冻结参照及其旧分数从仓库相邻目录按身份读取。

## 从合法轨迹重算

```bash
source env.sh
python shared_directions.py
python summarize_shared.py
python spatial_probe.py
python analyze_spatial.py

python clock_data.py
python train_clock.py --seeds 42
python train_clock.py --scopes all cylinder_high --seeds 7 109
python score_clock.py --seeds 42
python score_clock.py --scopes all cylinder_high --seeds 7 109 --skip-plots
python summarize_repeats.py

python phase_data.py
python train_phase.py --seeds 42
python train_phase.py --scopes all cylinder_high --seeds 7 109
python score_phase.py --seeds 42
python train_phase.py --scopes all cylinder_high --seeds 42 7 109 --arms center_no_support center_mispaired_support
python score_phase.py --scopes all cylinder_high --seeds 42 7 109 \
  --arms center_full center_displaced center_history temporal_match center_no_support --skip-plots
python score_phase.py --scopes all cylinder_high --seeds 42 7 109 \
  --arms center_mispaired_support --skip-plots --output-tag support_pairing
python summarize_phase_seeds.py
python audit_clock_issue.py
python verify.py
```

保留原始训练 CSV、文件尺度指标、所有真实提前量记录及已纠正的旧模块名导入失败。两种时距的真值辅助诊断单独位于 `matched_leads.csv.gz`，空间切向真值投影位于 `spatial_oracle_leads.csv.gz`。学习模型的完整逐窗逐帧分数位于 `fit_*/physical_leads.csv.gz` 和 `phase_*/physical_leads.csv.gz`，额外空间错位回测对照在每个对应 `support_pairing/` 子目录。原始分数保留窗均和动态误差、一帧和四帧增量、波动能量、波动相关及修正能量。各倍率、工况和种子级曲线及汇总保留为 CSV。

## 独立推理

```bash
source env.sh
python issue_clock.py observed.npy forecast.npy --method phase --scope all --seed 42
python issue_clock.py observed.npy clock.npy --method clock --scope all --seed 42
```

`observed.npy` 为未经内部归一化的物理速度，float32，形状 `[2,20,32,64]` 或 `[N,2,20,32,64]`。预测为 float32，形状 `[N,2,20,32,64]`。输入只需自身的观测序列，支持任一已保存的匹配模型和种子。单窗四次去噪已用缓存中的真实流场复核。可用 `--scope cylinder_high --arm center_mispaired_support` 重放高尾部空间错位对照。
