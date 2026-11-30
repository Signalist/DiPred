# 复现跨骨干实测

从 DiPred 仓库的 `Corrector-no-gt/` 运行。预评分模型和实验清单已在 `a754fbe211276cdacc4c95991208920ee0eb1fe2` 发布。完整复现使用单张 A100 80 GB、Python 3.8.10、CUDA PyTorch 1.14.0a0+44dac51、NumPy 1.22.2、pandas 1.5.2、pyarrow 9.0.0、h5py 3.11.0、SciPy 1.6.3 和 requests 2.28.2。绘图另需 matplotlib。旧模型依赖的 `reliability/` 随同仓库提供。下载的原测量文件与本机缓存均不进入版本库。

完整发布清单可从 `Corrector-no-gt/` 通过 `sha256sum --quiet -c long_piv/SHA256SUMS` 核对。

## 用发布的预测表复核

在有上述 Python 依赖与数据索引的环境中运行以下命令。汇总器直接读取发布的逐帧和逐窗记录。最终审计还检查封存和训练/确认文件身份，需有圆柱官方索引及仓库内的模型文件。无需重新下载水槽 MAT 或重训即可重算主表。

```bash
export REALPDEBENCH_ROOT=/path/to/RealPDEBench
source env.sh
python -m long_piv.portable check
python -m long_piv.analyze
python -m long_piv.mechanism
python -m long_piv.precision_summary
python -m long_piv.audit
python -m long_piv.figures
python -m long_piv.render
```

`portable check` 先验证公开盲测清单自身的 SHA-256，再逐项校验代码与模型。旧工作目录把原 DiPred 检查点写为 `../Corrector/reliability/checkpoints/current.pt`，独立源码根目录会产生另一个显示名。校验器仅统一这一项的路径名称，要求检查点字节指纹完全一致。

## 从原始测量重算

- RealPDEBench 使用版本 `0ae4426085d250787f96d5456bc0d30ce5f277d2`。需要 `cylinder`、`controlled_cylinder`、`foil` 下的 `hf_dataset/real/*.arrow` 和 `*_index_real.json`。官方时间窗口索引有跨文件角色重叠，使用本研究封存的整条记录清单。[公开数据仓库](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/tree/0ae4426085d250787f96d5456bc0d30ce5f277d2)
- 竞赛版 NACA4418 使用已有训练/开发文件，文件身份可逐条核查。[原始翼型指纹](../residual_evolution/results/data_provenance.csv)
- 独立水槽的 `cylinder_vel.mat` 应为 1,082,404,799 字节，发布者 MD5 为 `4cc876439c48f7970afa477ea17d217a`。下载器支持断点分块，并在组装后校验完整文件。可将已校验的原 MAT 放在同名缓存位置。[Shang 与 Tu，原始测量](https://zenodo.org/records/20765567)

```bash
export DIPRED_DATA_ROOT=/path/to/competition/data/train_real
export REALPDEBENCH_ROOT=/path/to/RealPDEBench
export LONG_PIV_CACHE=/path/to/piv-cache
source env.sh
python -m long_piv.acquire
python -m long_piv.portable cache
python -m long_piv.observe
python -m long_piv.precision
python -m long_piv.analyze
python -m long_piv.mechanism
python -m long_piv.precision_summary
python -m long_piv.audit
python -m long_piv.figures
python -m long_piv.render
```

`observe` 可按 `--domains cylinder`、`--systems fno_cylinder`、`--seeds 42` 缩小为单次重放。它直接使用封存的 `evaluate.predict`。原评分程序遇等均值/等能量阈值越界时会中断。发布的观察程序保留每个越界窗口，继续计算同一定义的 MSE 和可精确核对的归因。双精度的 `precision` 是补充性的共同历史实验。[数值评分补记](SCORING_AMENDMENT.md)

## 重新训练与独立重放

在另一个源码副本中重训，保留一个原样的发布副本用于对账。训练文件固定，每条取三段。通过 `python -m long_piv.io_data` 构建的源训练缓存会执行 SHA-256 核对。正式评分始终以发布封存的模型为准。

```bash
source env.sh
python -m long_piv.io_data
python -m long_piv.backbone
python -m long_piv.correction
```

只复核实验施行时，可在独立导出的源码目录中运行 `long_piv.replay`。它从原 Arrow 或原始 MATLAB 流场重新取首个确认文件、起点 0，独立实现空间重采样及 NumPy 双精度逐窗 MSE，并对比发布表。同域 FNO 使用种子 42。正式复核包含两个设施、五项策略、每项 40 窗。

```bash
python -m long_piv.replay --reference /path/to/release/long_piv/results \
  --mat /path/to/piv-cache/cylinder_vel.mat --out /tmp/piv-replayed.json
```

## 表中各行

`frames` 以文件、起点、策略、预测 lead 为键，`windows` 以每 20 帧窗口首个 lead 为键。模型和种子写入文件名。`common_audit` 给出同一中心历史上逐窗原始数值偏差及误差分解。`precision` 保留两个训练来源的 FNO 在原中心轨迹上的补充双精度结果。`sources` 的哈希分开覆盖每个起点的初始化和评分目标。`tracks` 在文件内部合并起点。`comparisons` 按 Re 配对，并保留逐种子结果、等权 Re 相对效应及按初始能量标准化的 MSE。`by_condition` 保留每个 Re。`common_attribution` 和 `rollout_attribution` 分别对共同输入和独立闭环做分解。以上百分比均在各自的目标域内计算。逐任务 JSON 中的批次墙钟时间包含共享 GPU 调度及暂停。比较推理成本请用单独同步测得的 [timing.json](results/timing.json)。

## 将方向检验用于自己的模型

`long_piv.equal_energy` 仅依赖 PyTorch。输入是相同历史上的中心预测和候选方向，形状均为（样本、通道、时间、高、宽）。函数使用 float64 构造三种预测。真值只在离线评分时出现。若中心完全静态但方向能量非零，等范数缩放对照在该通道没有定义，使用返回的有效性标记。

```python
from long_piv.equal_energy import pair
forward, reversed_sign, matched_energy, valid = pair(center, signed_increment)
axes = (1, 2, 3, 4)
loss_forward = (forward - target).square().mean(axes)
loss_reversed = (reversed_sign - target).square().mean(axes)
```

对同一条轨迹内的窗口先汇总，再在独立轨迹或工况之间配对。检验长期部署性能时，还需让各方向策略从同一初始化出发、沿自己的发布值独立滚动。
