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
