# 复现及文件索引

从 DiPred 根目录运行。使用发布的 `pdf` 源权重、原始比赛 Foil HDF5、Python 3.8、NumPy、SciPy、pandas、Matplotlib、h5py 和 CUDA PyTorch。实际 GPU 和卷积设置见 [重放回执](statistics/replay_audit.json) 及 Native 的 `configure()`。历史环境如需 h5py，可把共享 `OLD/REALPDE/WEN/FREE/runtime/py38` 加到 `PYTHONPATH`。

~~~bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
raw=/path/to/realpdebench-competition/data/train_real
runtime=/path/to/Forecast/Runtime
cyl=/path/to/Corrector-no-gt/.cache/complement
run=.cache/residual-research
published=research/residual_20to20/results
report=reports/residual_research

mkdir -p "$run/archive" "$report/statistics" "$report/figures"
for name in residuals raw_scores models; do
    tar -xf "$published/$name.tar.gz" -C "$run/archive"
done
curl -fLsS 'https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf' \
  -o "$run/NotoSansCJKsc-Regular.otf"
python -m pytest -q research/residual_research/test_diagnostics.py \
  research/residual_20to20/test_protocol.py research/structured_residual/test_protocol.py
python -u -m research.residual_research.replay "$raw" "$run"
python -m research.residual_research.source_clock "$raw" "$report/statistics/source_clock.json"
python -u -m research.residual_research.structure "$run" "$raw" "$report/statistics"
python -m research.residual_research.gradient_audit "$run" "$report/statistics/old_corrector_gradients.json"
python -m research.residual_research.attribution "$raw" "$run" "$report/statistics"
python -u -m research.residual_research.transfer "$runtime" "$cyl" "$report/statistics"
python -u -m research.residual_research.ablation fit "$run" "$run/ablation"
python -m research.residual_research.shrinkage "$run" "$report/statistics/shrinkage_freeze.json"
python -u -m research.residual_research.replay "$raw" "$run" --test
python -m research.residual_research.shrinkage "$run" "$report/statistics/shrinkage_freeze.json" \
  --evaluate "$report/statistics/shrinkage_paired.csv"
python -u -m research.residual_research.cpu_score "$run" "$run/ablation" "$raw" "$run/ablation/scores-cpu"
python -m research.residual_research.cpu_score "$run" "$run/ablation" "$raw" \
  "$report/statistics/cpu_gpu_score_parity.json" --parity
python -m research.residual_research.package "$run/ablation" "$report/statistics"
python -m research.residual_research.aggregate "$run" "$report/statistics" \
  --models "$run/ablation" --scores "$run/ablation/scores-cpu"
python -m research.residual_research.figures "$report/statistics" "$run/assessment-modes.npz" \
  "$run/NotoSansCJKsc-Regular.otf" "$report/figures"
~~~

`replay --test` 默认 batch 48。每个 NPZ 先写到临时文件再原子落盘，固定每条历史 test 轨迹的全部 829 个起点。中断可用同命令追加 `--resume` 续跑。其评估缓存和逐起点分数用于复核汇总，工作树发布每轨迹、种子、Lead 和速度分量的全覆盖聚合。重量较大的历史原始数据及预测缓存按回执哈希识别，保存在独立的本地运行目录。CPU 评估入口验证消融权重冻结记录和评分来源身份。全部新消融模型使用相同 CPU 计算和同一份冻结主干预测。旧模型及原主干在 CUDA 上重放。CPU/GPU 逐模型误差核验使用三处真实起点、全部通道和 Lead。 [数值核验](statistics/cpu_gpu_score_parity.json)实际运行里旧权重测试回放和新消融训练并行，后者仅加载审计生成的 fit/selection 两个张量，没有读取历史 test。

跨域使用项目已有受控圆柱实测重采样数组、Navier–Stokes 校准研究的已发出回归模型验证缓存，以及 PDEBench Burgers 回归预测验证缓存。由 [来源清单](statistics/transfer_provenance.json) 固定文件身份。老 checkpoint、训练日志与结果位于发布目录，详情见 [数据审计](data_audit.md) 和 [历史基线审计](corrector_baseline_audit.md)。


幅值实验的独立推理只需 `observed.pt` 物理速度张量和下列原发布的一份 C0 权重。命令输出主干、修正量与相加后的预报。

~~~bash
python -m research.residual_research.predict_calibrated observed.pt \
  "$run/archive/trained/42/C0/model.pt" "$report/statistics/shrinkage_freeze.json" forecast.pt \
  --seed 42 --mode lead
~~~

- [三窗观测输入推理验证](statistics/calibrated_inference_smoke.json)
