# 复现条件残差实验

从仓库的 `Corrector-no-gt/` 运行。使用与上轮相同的 Python、CUDA 和数据版本。A100 上运行的模型与逐工况结果都已发布。数据源为 RealPDEBench 修订 `0ae4426085d250787f96d5456bc0d30ce5f277d2` 的 real Arrow 字段。重新评分需要圆柱、受迫圆柱、翼型、FSI 的原文件和索引。旧 DiPred 使用仓库内现有检查点和原来源的归一化。[原数据版本](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/tree/0ae4426085d250787f96d5456bc0d30ce5f277d2) · [上轮环境](../long_piv/REPRODUCE.md)

## 核对发布表

```bash
source env.sh
sha256sum --quiet -c conditional_rollout/SHA256SUMS
python -m conditional_rollout.seal verify
python -m conditional_rollout.analyze
```

`scores_*.npz` 中 `frames` 的轴是初始化、方法、未来帧。`windows` 是初始化、方法、20 帧窗口、统计量。`files`、`re`、`start`、`arms`、`metrics` 给出每个轴的键。确认记录另有按窗的 `gains` 与 `numeric`。后者保存双精度等均值误差、等能量误差、有效缩放对照的能量误差，以及每窗两个分量中可定义的数量。误差均按初始观测能量或 RMS 归一化。源开发的早期筛选文件只含前 11 个统计量，每个文件自带列名。

## 用封存模型重算

```bash
export REALPDEBENCH_ROOT=/path/to/RealPDEBench
export CONDITIONAL_CACHE=/path/to/writable/conditional-cache
source env.sh
python -m conditional_rollout.data fit dev
python -m conditional_rollout.seal verify
python -m conditional_rollout.data new_cylinder new_foil new_fsi new_controlled_cylinder
for d in new_cylinder new_foil new_fsi new_controlled_cylinder; do
    python -m conditional_rollout.evaluate --role "$d" --model fno --common
done
python -m conditional_rollout.evaluate --role new_cylinder --model naca_fno --common
python -m conditional_rollout.evaluate --role new_cylinder --model dipred --common
python -m conditional_rollout.analyze
python -m conditional_rollout.audit
python -m conditional_rollout.timing
```

审计程序从原 Arrow 独立切片并用 NumPy 空间平均重算两条完整轨迹。窗口和起点不会被当成独立工况。计时含从 20 帧建立记忆、连续发布和回传到 CPU，不含离线权重载入与评分。所有确认策略都沿自己的发布值继续前进。名字含 `common` 的干预与仅用于对照的开环集成另有标记。

## 重训

在单独副本执行以下命令以保留发布的权重与封存指纹。CPU 线程、PyTorch 构建、GPU 与介质格式会影响数值、时间和压缩文件字节。开发分组及确认记录 ID 仅从官方索引和元数据确定。

```bash
source env.sh
python -m conditional_rollout.data roles fit dev
python -m conditional_rollout.center
python -m conditional_rollout.memory
python -m conditional_rollout.background
python -m conditional_rollout.probe
python -m conditional_rollout.policy
python -m conditional_rollout.train
python -m conditional_rollout.rate
python -m conditional_rollout.source
python -m conditional_rollout.adapt
python -m conditional_rollout.defect
python -m conditional_rollout.evaluate --role dev
python -m conditional_rollout.evaluate --role dev --adapt
python -m conditional_rollout.evaluate --role dev --transport
python -m conditional_rollout.seal create
```

源内 FNO 是上轮冻结的三个独立种子；未以新确认数据再拟合。模型中的近邻库只用 34 个来源工况。源拟合和开发由固定 ID 规则决定，各算法的随机数在代码内显式设定。对于初始物理参考的残差响应，时序斜率指 20 帧真实初始化相对于该参考的变化。每次发布都根据当前已发历史重新调用冻结主干。
