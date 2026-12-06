# 外部圆柱数据的格式与物理资格

CaltechDATA 有公开的静止圆柱尾流 PIV，涵盖 (Re=240) 至约 (2520)。通过官方文件清单和实际 HDF5 对象头核对了 1890、2520 两份数据。每份只传输 4096 字节元数据。HDF5 中分别有 472、490 个 100 帧片段，两个速度分量的空间尺寸均为 (89	imes133)，数据集为未压缩的连续 float64 数组。HDF5 根和两速度数组没有属性，物理网格原点、时间及速度尺度需要绑定论文或采集元数据。片段处于每个雷诺数的同一归档，独立采集批次的身份还需核实。这轮未请求速度数组元素。 [CaltechDATA v2](https://data.caltech.edu/records/g2z1f-nex65) · [实验与采样说明](https://doi.org/10.1038/s41597-026-07368-z) · [已核对的清单与 HDF5 对象](caltech_metadata.json)

两设施圆柱近邻的关系明确。Caltech 圆柱静止，记录的相邻帧约为 (0.18D/U)。RealPDEBench 受控设置的圆柱位移是横向谐振，幅度为 (0.5D)，直径 30 mm。其速度预测使用已绑定的原数据时间戳 0.02 或 0.04。实测静止数据适合检验冻结候选对激励退出和采样变化的鲁棒性。两个条件的物理时距需要分别报告，并以原始采集作为聚类依据。 [Caltech 采样说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434176/pdf/#page=3) · [RealPDEBench 装置与驱动](https://arxiv.org/html/2601.01829v2#S10.SS3) · [项目坐标与时间绑定](../calibrated_transfer/freeze.json)

真正有横向驱动的外部候选仍包括 4TU/VUB 的 31×31 尾流场和 Paris-Saclay 的 (Re=185) 数据。前者提供多种激励，尺度和时间映射有待在技术报告与档案中核对。后者的场快照间隔为 0.4 个无量纲时间单位，外部访问由发布方按请求提供。现有信息可以登记候选，还不足以视作同协议独立确认。 [4TU/VUB 基准](https://www.nonlinearbenchmark.org/benchmarks/unsteady-fluid-mechanics) · [Paris-Saclay 数据说明](https://datasetmeca.lisn.upsaclay.fr/doku.php?id=datasetmeca%3Aflow2dpastosccylinder1)

```bash
source ../aligned_innovations/env.sh
python inspect_caltech.py
```
