# 冷启动 180 帧速度场预测

从第 1–20 帧物理速度起报，共计分第 21–200 帧。A 在 9 窗发布完成后评分；B 在每个 20 帧窗口发布后刷新真实历史，第 9 次揭示仅验收。两任务分别选择参考、训练、搜索和评分。数值与置信区间见 [研究报告](REPORT.md)，协议及因果信息见 [协议](eval_protocol/protocol.md) 和 [审阅记录](evidence.md)。

## 部署

CUDA 环境下从仓库根目录导入。输入、返回值和揭示值均为物理单位 float32，形状为 `[1,2,20,32,64]`，通道顺序为 u、v。每条并行流单独建实例，每次开始 episode 调用 reset。初始化检查本轮 corrector 和原冻结 backbone 的 SHA-256。默认使用开发 run 保留的方案。可用 `arm` 指定 [封存表](results/outer-lock.json) 中的对照。

```python
from research.protocol180.predict import Predictor

forecaster = Predictor(task="A", seed=42)
forecaster.reset(initial_h20, dt=dt, first_time=t0)
issued = [forecaster.predict_block()[1] for _ in range(9)]

online = Predictor(task="B", seed=42)
online.reset(initial_h20, dt=dt, first_time=t0)
for k in range(9):
    native_block, issued_block = online.predict_block()
    archive(k, native_block, issued_block)
    observed = wait_for_complete_block(k)
    last = 40 + 20*k
    online.reveal(observed, last_frame=last, observed_through=t0+(last-1)*dt)
```

`archive` 和 `wait_for_complete_block` 是调用方的持久化与采集操作。A 的 reveal 总是拒绝；B 的预测不接收标签，未验收前一整窗时会拒绝下一次预测。时间参数是轨迹的物理时间，帧号相对本次 episode 从 1 开始。

使用仓库随附的真实速度场样例，运行 `python -B -m research.protocol180.release.smoke` 可直接完成两个九窗流。运行摘要见 [部署重放](results/deployment-smoke.json)。

## 已封存结果的复算

部署只需 Git 中的权重和归一化。重放评测另需登记的物理观测。用 `DIPRED_PARENT` 指向有 `.cache/output-calibration`、`.cache/identified-state` 的 DY 数据工作区；[数据清单](eval_protocol/episodes.json) 给出每个源快照和实测速度文件的摘要。原始 CFD 数据和实发浮点场留在数据工作区，Git 收录逐帧物理误差、完整回执和权重。默认 `DIPRED180_CACHE` 是当前仓库的 `.cache/protocol180`。父数据构建入口见 [输出校准](../output_calibration/README.md) 及 [历史状态实验](../identified_state/README.md)。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
python -m research.protocol180.eval_protocol.register dev outer
for task in A B; do
    python -m research.protocol180.release.outer "$task"
    python -m research.protocol180.release.analyze "$task"
    python -m research.protocol180.release.verify "$task"
done
python -m research.protocol180.release.contrasts
python -m research.protocol180.release.outcomes
python -m research.protocol180.release.transfer
```

`release.outer` 只执行已封存的配置和权重，训练无关。原始回执的 `offset` 以字节计，指向同任务、方法和种子的 `fields.f32`，每条按 `[native/issued, u/v, 20, 32, 64]` 排列。恢复从任一中断的单元重跑时，重新发布该方法/种子的整批次。`frame-channel.csv.gz` 的 `position` 是 1–180，`local_lead` 是 1–20，`k` 是零基窗序。各表数值单位为物理速度平方；机读改进率单位为百分数。

## 重做训练与搜索

在独立工作树从审计提交 `a214b2f3dc02be7dc3ad223b78a7c2cec2001f3b` 和相同父数据开始，避免改写已发布实验。旧 SimpleRes 与 patch 初始化可在父 DY 仓库运行 `python -m research.horizon_scale.package restore` 从已发布分卷恢复。科学运行使用 Python 3.8、PyTorch 1.14.0a0+44dac51、CUDA 12.0、A100-SXM4-80GB。控制器使用单独的 Python 3.11 环境。每个任务有独立的三个训练种子 42、7、109。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
python -m research.protocol180.eval_protocol.register train inner dev
python -m research.protocol180.eval_protocol.audit
for task in A B; do
    python -m research.protocol180.eval_protocol.baselines "$task"
    python -m research.protocol180.eval_protocol.freeze "$task"
done
python -m research.protocol180.eval_protocol.preflight
python -m research.protocol180.eval_protocol.freeze lock
```

原仓库登记阶段先运行 `python -m research.protocol180.eval_protocol.register register`。复算现有清单无需重新选文件。基线重建会实测墙钟和写入本地运行元数据；新的冻结记录应保存在自己的运行中。仅将权重摘要、发布字节和数值与历史运行比较。

控制器使用固定版本 [codex-autoresearch 0089369](https://github.com/leo-lilinxiao/codex-autoresearch/tree/0089369d803a2f3fa2a804aaf854c194cbc00241)。对 A 和 B 分别执行以下命令，`ctl` 指向该工具的 `scripts/autoresearch.py`，`python3.11` 为控制器解释器。每次 finish 前只在对应 candidates 子目录应用一项历史试验的补丁。实际提交、测量标准输出、保护结果和回退均在 [A 运行日志](results/controller/A/ledger.json) 与 [B 运行日志](results/controller/B/ledger.json) 中，原生 events、report、history 和 stderr 在同目录。

```bash
python3.11 "$ctl" init --repo . --goal "$task physical Open or delayed-reveal 180 trajectory MSE under worst-domain guard" \
  --scope "research/protocol180/candidates/$task" --metric-name "J_$task" --direction lower \
  --metric-key J --target 0.95 --max-iterations 3 --timeout-seconds 900 \
  --verify "OPENBLAS_NUM_THREADS=1 python -B -m research.protocol180.eval_protocol.search $task measure" \
  --guard "OPENBLAS_NUM_THREADS=1 python -B -m research.protocol180.eval_protocol.search $task guard"
python3.11 "$ctl" finish --repo . --description "$hypothesis"
```

两个控制器停止后，将各自的原生 run、events、history、status、report 和 logs 导出到 `$DIPRED180_CACHE/controller/{A,B}`，再运行 `python -m research.protocol180.release.seal` 封存主方法、对照、源码与三个种子权重。封存提交以后才解码本轮外层目标。部署和上述复算直接读取仓库已发布的封存表。

每份 `fit.json` 包含实际训练曝光、验证曲线、选点、离线耗时和训练/选点骨干调用数。与冻结参考的配对区间按域内整条轨迹重采样；同一轨迹的种子、episode 与相邻帧始终保持在同一组。末窗、三段和所有 180 个位置均来自实发数组。

在备齐全部训练、开发与外层观测时，运行 `python -m research.protocol180.release.data_audit` 可核对 1,040 个不同的物理块以及父训练文件重叠。`python -m research.protocol180.release.manifest check` 逐文件校验 Git 交付物；本地实发浮点档案可按 [字节数与 SHA-256](results/issued-archives.csv) 逐项比对。
