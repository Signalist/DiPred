# 复现与检查

在仓库根目录运行，使用原实验的 PyTorch、NumPy、Matplotlib 环境、有权限的原始 32×64 配对窗口及同身份 Native 缓存。冻结权重在 checkpoints/，训练数据及数据缓存不随 Git 发布。

```bash
source env.sh
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"
export OPENBLAS_NUM_THREADS=2
python -m research.corrector_autonomous_exploration.delivery verify
python -m research.corrector_autonomous_exploration.replay
```

第一条 Python 命令逐文件核验发布哈希及数值一致性。第二条在独立临时目录重跑全部正式队列、干预与配对统计，另用 NumPy 求历史时间核、独立 CPU FP64 卷积复算开发及历史每轨迹各一个窗口，重新执行一例前一窗和当前窗各一次四次去噪，退出后清理临时文件。需要同布局的原始输入和前置研究缓存。首次运行 Matplotlib 可能需要重建本地字体缓存。

## 从训练重建

使用同一历史仓库和数据布局的干净副本，提供本研究源码及 PROTOCOL.md，把该 Markdown 放入新建 results/corrector_autonomous_exploration。训练命令在已经冻结的发布目录会停止。按下列顺序执行；原研发阶段部分独立工作并发，重建可按此顺序串行运行。

```bash
PKG=research.corrector_autonomous_exploration
python -m "$PKG.probe"
python -m "$PKG.training" --arms Transfer DelayTransfer Delay --terminal 1000
python -m "$PKG.spectral"
python -m "$PKG.modes"
python -m "$PKG.training" --arms DelayTransfer --terminal 6000
python -m "$PKG.selection" analytic
python -m "$PKG.selection" choose
python -m "$PKG.auxiliary"
python -m "$PKG.patch_probe"
python -m "$PKG.training" --arms Delay --terminal 6000
python -m "$PKG.selection" freeze
python -m "$PKG.evaluation"
python -m "$PKG.replay" --record
python -m "$PKG.delivery" generate
python -m "$PKG.delivery" verify
```

训练使用原采样表和零输出头初始化。每个新方法的留存记录列在 idea_registry.json、screening_results.csv 与 retained_methods.csv。按开发规则入选的模型及正式对照列在 FROZEN.json。SHA256 可核验具体权重文件；设备库版本、计时、文件序列化和 Git 提交时刻会影响字节级哈希。墙钟起点是原始研究运行的审计元数据。
