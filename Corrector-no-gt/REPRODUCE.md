# 复现与使用

从本目录运行。依赖使用工作区内原有 PyTorch、CUDA、HDF5 和 Corrector 包。env.sh 将缓存写入本目录。原始 HDF5、相邻 Corrector 的权重和实现以只读方式引用。历史结果表由代码生成，文件名中的起点 400、40 使用零基帧编号。

## 从 20 帧预测

输入是原始速度量纲的 torch.Tensor，形状为 [B,2,20,32,64]，速度分量顺序 u、v。输出形状为 [B,2,horizon,32,64]。点预测默认使用冻结的 36 系数修正器。bridgeon 用种子决定一条联合残差路径，每一条都独立闭环，自身输出可作为后续历史。

```bash
source env.sh
python predict.py --input initial.pt --output prediction.pt --method analogsplit --horizon 200
python predict.py --input initial.pt --output sample.pt --method bridgeon --seed 11 --horizon 400
```

20→5、20→10 点预测使用 `--stride 5` 或 `--stride 10`。路径库支持 20→20，最长 400 帧。点预测只需当前主干、流型模板与所选步长的系数文件。动态路径还需 motion_bank.pt、boundary_gain.pt 及相应中心权重。

## 从原始数据重建研究结果

为保留封存结果，完整重训应使用具有相同依赖布局的独立工作副本。代码按相邻 Corrector 及原始数据的相对位置解析依赖。下列命令在本研究目录结构的干净副本中执行。对已经交付的结果可直接使用末尾的只读权重校验与汇总命令。

```bash
source env.sh
python audit.py
python probe.py
python oscillator_probe.py
python correct.py
python atlas.py --build
python reduced.py
python neural.py
python analog.py --build --arms analogmean analogphase analogreverse analogsplit analogsegmentmean analogmiddle analogdiagonal
python equilibrium.py
python transport.py --probe
for s in 10 5; do
  python atlas.py --stride "$s" --arms podshared podframe
  python analog.py --stride "$s" --arms analogsplit analogdiagonal
  python score.py --stride "$s" --arms native podshared podframe analogsplit analogdiagonal
done
for k in 7 109; do
  python analog.py --seed "$k" --arms analogsplit analogdiagonal
  python score.py --seed "$k" --arms analogsplit analogdiagonal
done
python motion_bank.py
python bridge.py
python score.py --arms native initial oldA oldG frame shared joint current pooled
python score.py --arms podstatic podshared podframe poddual podlead podnobasis
python score.py --arms rrpred4 rrpca4 rrdct4 rrfull0 rrpred1 rrdct1
python score.py --arms nnlag nncos nnreverse nnshared nnfree
python score.py --arms analogmean analogphase analogreverse analogstatic analogsplit analogmiddle analogdiagonal analogsegmentmean equilibrium
python score.py --arms trordered trshuffle trdc rescenter resordered resperm bridgeon bridgeoff bridgeperm
python compare_relations.py
python distribution.py
python - <<'PY'
import torch
from distribution import score_distribution
from flow import cases
with torch.no_grad():
    score_distribution('development',cases('development',[400,40],400),[400,40],['bridgeon','bridgeoff','bridgeperm'],'_bridge')
PY
python verify.py numerics
```

## 封存评分

首次冻结在干净副本执行 `python final_score.py freeze`，随后执行 `python final_score.py score`。冻结命令拒绝覆盖已有清单，评分时重新计算绑定文件的哈希。清单保存本机源文件的绝对路径；在相同布局重训后，使用新生成的清单。历史测试不会在训练、探索或开发分析时读取。只复核已交付分数时执行以下命令。

```bash
source env.sh
python summarize.py
python release_tables.py
python verify.py products
python benchmark.py
python reversal_check.py
python field_figure.py
```

results/development 与 results/test 保存每个配置的逐帧、逐 20 帧物理时间段和完整摘要。短发布步长也按 20 帧共同区间汇总，每个实际发布窗的 u/v 与合并 MSE 另存于 *_release_windows.csv。results/stride_relations.csv 为每个实际发布窗的真残差诊断。两组 *_contrasts.csv 以轨迹配对，百分比取等权轨迹均值的比，区间为 5000 次轨迹配对 bootstrap 的描述性百分位区间。它们没有校正探索中的多重比较。所有 MSE 都基于相同物理 u/v 张量。
