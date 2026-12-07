# 重放与使用

所有命令均从 TS 的 `research/autoresearch_error_context` 执行。原始实验在 TS 内的独立 Git 工作树 `.cache/error-context-worktree` 上提交。没有远程推送。各实验的 commit、父实验、精确命令、输入和决策分别见 campaign_ledger.tsv、runs 下的 receipt.json 和 evidence.jsonl。

## 发布模型

需要原项目 Python、PyTorch、CUDA、XGBoost 和登记的 Git 对象。在本机 TS 工作区可直接运行以下命令。

```bash
python bootstrap.py
source env.sh
python predict_prefix.py observed.npy forecast.npy
python predict_prefix.py observed.npy source_best.npy --arm affine_mask
python predict_prefix.py observed.npy diagnostic.npy --arm affine_signed
python predict_prefix.py observed.npy history.npy --arm history_only
python predict_risk.py observed.npy distribution.npz --seed 20261207
```

输入是一条物理速度观测，形状为 2×20×32×64。点预测也接受批次；风险入口每次发布一条观测的 32 个完整场。返回的 NPZ 有 fields、queries 和单独的确定性 point。直接联合模型的空间提升仅保证六个锁定查询一致，不能把其余区域作为经过验证的全场风险预测。预测不需要登记文件名、工况、测试校准或未来标签。

默认点预测保留强仿射。源验证 MSE 最低的新拟合是 affine_mask；它未达到推进门槛。affine_signed 用于重演被检验的机制。两者的小型拟合权重已随账本保存。纯历史入口无需创建 DiPred。direct_task.pt 是源拟合的低维概率参数。可分离与全场协方差比较的完整拟合状态保存在 TS 的 `.cache/error-context-fields/risk_fit.pt`，散列见 risk_lock.json；assess.py 可从冻结拟合窗重建它。

## 重新评分

```bash
source env.sh
python assess.py validation outer old_panel fresh
python replay.py
python lineage.py
python summarize.py
python attribute_queries.py
python render_report.py
```

以上命令会重新写入派生评分。如需保留首轮输出，先创建临时 Git 工作树并设置 DIPRED_TS_ROOT 为原 TS 的绝对路径。大缓存保留在 TS 下。回放首先核对 Git 及输入收据；评分重放可用 `python locked_run.py D_replay validation outer old_panel fresh` 创建新的日志。缓存依赖原 /tmp/dipred-residual-state-20x20、/tmp/dipred-neural-error-v5 和 /tmp/dipred-transferable-residuals 的物理释放，以及本地 PIV_ARCHIVE。若缓存缺失，分别用固定提交的 state_data.py、issue_v5_cache.py、external_data.py 从原始授权数据恢复。既有内容索引用 v5 的 lineage.py old 建立。项目预训练模型或数据不随本研究对外分发。

frozen_eval/prepare.py 会核验已有清单与缓存哈希。重新生成已封存的数据时在临时工作树内保存原清单副本，将该工作树的 data_<role>.json 移至备份目录再运行 prepare.py，比较逐窗张量与元数据。序列化容器或耗时字段可能随 PyTorch 版本改变，物理数组和重复评分是跨环境的复核依据。切勿在用户树上 reset。

## 复现实验环

program.md 是编码代理实际执行的规则。P00 的版本只实现基线，此后每个 P 实验的提交实现其唯一新增或替换。运行时选择 ARM 环境变量，RUN_DIR 必须指向新的本地目录。例如在与 P06 收据相同的代码版本，仅重放该头的全量确定性拟合可执行以下命令。

```bash
source env.sh
mkdir -p "$STUDY_CACHE/replay-p06"
ARM=affine_signed RUN_DIR="$STUDY_CACHE/replay-p06" python train.py
```

使用最后版本可重放所有已登记的拟合。P 账本保留逐逻辑步骤的代码版本，D 及独立重放另列。重新产生的统计分数与原 runs/P06/point.csv.gz 比较。所有封存分数仅用于复核，不能追加到源选择过程。
