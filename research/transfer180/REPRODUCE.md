# 重放与使用

在本仓库根目录、CUDA A100 环境使用 Python 3.8 和已有 PyTorch 1.14.0a0+44dac51。物理观测来自上一轮 protocol180，清单和 SHA 见其 eval_protocol/episodes.json。设置 DIPRED180_CACHE 指向保存 observations 的父缓存，或使用旧 register 从已登记的源快照准备。固定所有旧部署模型均在原 DY 中。新的研究权重随本地交付包提供，按 results/weights.json 核对；将包解至仓库根目录即可。Git 仓库保存源码、指标、回执、谱系和模型哈希；原数据、实发浮点场和本轮私有权重留在授权工作区。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
python -m research.transfer180.audit
python -m research.transfer180.baseline
python -m research.transfer180.score baselines
python -m research.transfer180.freeze
```

从全新工作树重建时，以上命令各自写入本地的运行计时与选点记录，需为新 run 生成独立冻结表。训练命令复用共享的离线训练设计矩阵，仅在输入哈希匹配时读取。A 的新闭环轨迹每次重新执行骨干，B 的在线更新只访问已成熟块。控制器使用 `../feedback-research/python/bin/python3 ../feedback-research/controller/scripts/autoresearch.py`。以各 run 的 run.json 中的 goal、scope、上限、超时复现，前台实际参数为

```bash
python3.11 "$ctl" init --repo . --goal "$hypothesis_family" \
  --scope "research/transfer180/candidates/$task" --metric-name "J_$task" \
  --direction lower --metric-key J --target .95 --max-iterations "$family_size" --timeout-seconds 1500 \
  --verify "OPENBLAS_NUM_THREADS=1 python -B -m research.transfer180.score measure $task" \
  --guard "OPENBLAS_NUM_THREADS=1 python -B -m research.transfer180.score guard $task"
python3.11 "$ctl" finish --repo . --description "$node_name"
```

每个 finish 之前应用对应试验提交中的 node.json。每一族结束后保存工具原生 run.json、events.jsonl、logs、status、history 与 report，再执行 archive。源码与旧权重在父提交可追溯，逐节点记录见 results/lineage.json。部署锁定命令为 `python -m research.transfer180.seal`。以下复算只加载封存的模型与配置，不做外层选择。

```bash
for task in A B; do
    python -m research.transfer180.outer "$task"
    python -m research.transfer180.summarize "$task"
    python -m research.transfer180.mechanisms "$task"
done
python -m research.transfer180.certify
```

```python
from research.transfer180.predict import Predictor

model = Predictor("B", seed=42)
model.reset(initial_h20, dt, first_time=t0)
for k in range(9):
    native, issued = model.predict_block()
    persist(native, issued)
    end = 40 + 20*k
    model.reveal(wait_for_block(k), last_frame=end, observed_through=t0+(end-1)*dt)
```

输入和输出均为物理 float32，形状 [1,2,20,32,64]。persist 和 wait_for_block 由调用方提供。A 使用相同 reset 和 predict_block，连续发布九窗。每条并行流使用独立实例。输出字段偏移相对本地 `.cache/transfer180/outer/<task>/<arm>/<seed>/fields.f32`，按 native/issued、u/v、lead、y、x 排列。改变缓存根目录可设置 TRANSFER180_CACHE。

### 分支与机制复算

完整的验证命令保存在每个研究族的 `results/controller/<族>/run.json` 中。上面的 `score measure A|B` 对应全读出和分组、共享更新器。16 参数增益用 `compact measure`，两通道嵌套更新用 `nested measure`，有界物理头用 `separate measure`。三者的对应 guard 均与 measure 使用同一模块且不带任务参数。每次独立初始化均重测固定参考。控制器的 Git 洁净性检查也包括单独诊断产生的新文件；在运行间执行写出公共目录的诊断，或在隔离工作树运行。

封存前，先在登记的训练样例验证两个梯度路径与物理头的恒等初始化，再拟合无前缀诊断。开发取消实验使用该节点的真实试验提交，例如

```bash
python -m research.transfer180.gradient_paths
python -m research.transfer180.health audit
python -m research.transfer180.memory train
python -m research.transfer180.mechanisms dev closed_grad3 02aa6d312442a9c738736f510de0c332b7a2a81a
```

封存之后运行两任务的 outer、summarize 和 mechanisms，然后按顺序生成互相依赖的物理、统计和部署复核。

```bash
python -m research.transfer180.diagnose
python -m research.transfer180.memory test
python -m research.transfer180.health sensitivity
python -m research.transfer180.split_intervention
python -m research.transfer180.physical_check
python -m research.transfer180.parent_replay
python -m research.transfer180.tables
python -m research.transfer180.report_data
python -m research.transfer180.all_curves
python -m research.transfer180.mechanism_figures
python -m research.transfer180.repeat
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m research.transfer180.determinism
python -m research.transfer180.certify
python -m research.transfer180.package pack
python -m research.transfer180.package index
python -m research.transfer180.package check
```

`results/artifacts.csv` 的每一行对应可从 Git 单独取出的文件。实发档案的大文件保存在本地缓存，其大小和 SHA 在 `results/issued-archives.csv`。本地权重包对应的清单和 SHA 在 `results/local-bundle.json`，每个模型单独的 SHA 在 `results/weights.json`。包仅含校正器参数，压缩时间、运行耗时、重新打包时的归档哈希可变化；数值复现使用实际张量差、实发指标和独立文件 SHA。原始训练快照与发布场须在获授权的数据环境中访问。
