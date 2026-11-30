# 复现追加探索

从 Corrector 仓库根目录运行，使用前轮相同的真实窗口、Native 缓存、PyTorch、SciPy 与 A100 环境。审计已发布文件可直接执行以下命令。

```bash
source env.sh
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"
export OPENBLAS_NUM_THREADS=2
python -m research.corrector_autonomous_extension.delivery verify
```

重新训练使用同布局的干净副本，保留基线提交 0b85bc5 的完整数据引用与模型。复制本次 research/corrector_autonomous_extension 及本目录的 PROTOCOL.md、REPRODUCE.md 到干净副本的对应位置。使用新的追加结果和运行缓存目录，避免修改发布版本。以下顺序与实际选择一致。

```bash
PKG=research.corrector_autonomous_extension
python -m "$PKG.probe"
python -m "$PKG.motion_probe"
python -m "$PKG.screen" --terminal 1000
python -m "$PKG.polyphase" --factors 1 2 --terminal 1000
python -m "$PKG.reduced"
python -m "$PKG.dispersion"
python -m "$PKG.screen" --arms Motion --terminal 2000
python -m "$PKG.polyphase" --factors 1 --terminal 2000
python -m "$PKG.polyphase" --factors 1 --wide --terminal 1000
python -m "$PKG.polyphase" --factors 1 --wide --terminal 2000
python -m "$PKG.evaluation"
python -m "$PKG.checks"
python -m "$PKG.replay_motion"
python -m "$PKG.fast_motion"
python -m "$PKG.delivery" generate
python -m "$PKG.delivery" verify
```

Wide 在固定 1000 步达到协议的接续条件后才执行 2000 步。两次接续都恢复完整 AdamW、随机状态和学习率调度。重建时仍采用历史研究的 6000 步余弦日程，实际只执行签署的短训练更新。历史门槛和完整候选预算见 PROTOCOL.md 及前轮 experiment_budget.json。三级检查分别覆盖数据身份与采样、独立 CPU 数值复算，以及按轨迹重聚合所有逐帧数据。计时分别记录 GPU 训练循环墙钟、缓存恢复、闭式模型数据流与交付前墙钟，并发阶段不等同于串行总时长。
