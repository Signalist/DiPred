# 执行记录与复核范围

起始远程 CL 为 `b74a3e374def068f2d115e2444471a4916ecc20a`。在独立 worktree 中复用已有缓存，一次运行一个本研究的 GPU 作业。研究预算为 6,000 秒 GPU 作业墙钟、52,000 次批主干预测、新产物 7 GiB。一次批主干预测包含四次去噪器调用；批尺寸和实际轨迹数见各评分归档。A 的评分复用已校验的原生预测，端到端延时重新执行主干。GPU 作业内部的加载和同步计入墙钟，独立进程启动及作业外数据预载分列为范围限制。[环境](results/environment.json) · [资源账](results/resources.json) · [实际命令及代码版本](results/experiments.csv)

| 观察 | 处理和证据 |
|---|---|
| 解析波首次生成时批、通道维广播不匹配 | 记录 FAILED，修复张量维度后重新生成并训练三种对照。[初次异常](results/controls/initial-error.txt) |
| 首次直接头 C 校准沿用了第一窗归一化尺度 | 将 32 宽 FULL/POOL 的三种子六份原始评分标记 INVALID，其预测路径与独立实测窗训练不一致。修复为每窗重算，重发并核验。首轮 A、独立启动的 64 宽 C 和按定义保留初始尺度的状态族均有各自的发布记录。[作废归档](results/invalid) · [追加台账](results/ledger.jsonl) |
| 九窗训练的首个 RESET260 作业耗时约 999 秒 | 保存第 65 步快照、完整验证曲线和 260 步试验面向验证选出的权重。1 个 CARRY 作业由预算调度主动中断，另 1 个在实现切换时中断。保留结束状态及调用计数；两个被中断的前缀合计至多有 18 次尚未刷新到台账的批调用。[原曲线](results/pilots/curve-RESET-337-260.csv) · [中断记录](results/execution) |
| 快照目录变量与路径计算函数同名 | 第一次重启在训练前中止，记录 FAILED；改名后重跑。[错误日志](results/controls/sequence-start-error.txt) |
| 冻结去噪网络 CUDA Graph 在四种实际历史上的输出相同 | 前后两次原生测时与图重放未达到登记的 15% 改善，训练继续使用原生主干。[实测](results/capture-profile.json) |
| 新头空洞卷积的 CUDA 慢路径同步读取偏置 | 四种批尺寸的真实激活上，设备端加偏置的输出逐元素一致。独立种子的训练、同种子整段复训、合法发布哈希分别审核。核验使用的原实现和训练时的等价实现都有源记录。[数值与速度](results/bias-profile.json) · [同初值参考](results/pilots) · [源审计](results/audit-source.json) |
| 单次特权刷新首次独立进程使用 PyTorch 默认后端设置 | 保存首次结果，再按仓库的确定性后端设置重算。源诊断只在规定的第五帧注入；全部注入产物留在单独目录。[首次结果](results/oracle/initial) · [最终刷新记录](results/oracle) |

新头、继承组件、输入和发布归档的标识可由权重表、冻结清单和文件 SHA-256 联查。相同文件上的起点、窗口和像素在配对区间中共用一个抽样单位。训练曲线记录的是随机优化或岭回归的真实检查点，跳过的后端试验、作废评分、主动中断以及训练时长调整都有来源。[权重与训练来源](results/weights.csv) · [源选择](SOURCE_SELECTION.md) · [完整清单](results/artifacts.csv)
