# 队列身份、单位和使用范围

| 来源 | 登记及实测范围 | 可支持的独立性 |
|---|---|---|
| RealPDEBench v2.0.1 | 四类流动的 675 个原始实测/数值条目逐条盘点 | 七批和原源外仅剩 3 个实验文件，均已有其他任务评分。数值额外 71 个原文件全部属于邻组源优化池，16 个还在旧 Corrector 中打分。未给这些剩余文件重新运行主干。 |
| The Well 周期剪切流 | 官方 test 28 个原文件，分期各 6 个文件，每个只发出 1 条所选 member 的首、末两窗 | 两期的 Re、文件和模型锁独立登记。12 个已选 member 共 2,400 帧参与内容身份审计，16 个未分配文件保留。使用登记时间顺序后得到 6 与 5 个内容独立文件。 |
| 首尔国立大学水槽 | D2Q1 一个实测序列，15 Hz，预定 8 个无重叠 40 帧区间 | 单一设施、单一工况与单一原档的描述性外部证据。首尔公开档案来自不同作者和设备，使用史扫描未发现本项目前次打分。 |

**历史来源。** 七批记录与含真实误差的旧 Corrector 原始表、相邻任务的训练/完整评价索引进行了 typed ID 及跨期物理帧复核。详细分母、分类、原始文件和旧表日期见单独使用史审计。对剩余 RealPDE 数值，排除已核实打分/拟合后，保留 42 个受控圆柱、4 个普通圆柱、3 个流固耦合和 6 个翼型。额外登记从中按几何内 Re 分成互不重叠的 12/10 个文件，作用限于旧设施内新 Corrector 输入，未提升为新的外部盲测。[V5 历史敏感性](HISTORY.md) · [逐文件剩余清单](realpde_remaining_files.csv) · [可重放的数值登记](realpde_remaining_reservation.json)

**剪切流。** 检查官方 H5 原始头和时间坐标，实物为 [4,200,256,512,2]，使用发布者 (x,y) 和 (u_x,u_y)。转换到 [T,C,Y,X] 后用互不重叠的 16×4 单元平均得到 32×64；同一冻结 DiPred 归一化，没有按目标域拟合增益。保留原时间步 0.1 和仿真速度单位。两窗起点 0、160。前期 Re 500000/100000，后期 Re 50000/10000。同一文件的多个窗口只贡献一个统计单位；同一 Re 下三个文件挑选不同内嵌 member。Schmidt 对被动标量的影响不保证速度轨迹独立。[官方数据](https://huggingface.co/datasets/polymathic-ai/shear_flow) · [元数据锁](well_reservation.json) · [推理入口](panel_data.py)

在完整两个速度分量上，复现 Re10000 的 Sc 1.0 / member 0 与 Sc 0.1 / member 2 有 38 个投影帧精确相等，且 200 帧投影后的整体速度相对 RMS 差约 10⁻⁹。保留注册原表，在内容敏感性中去掉后登记的 Sc 0.1。另一对跨期记录在投影后只有 1 帧完全相同。与旧源、旧五批、旧 v5 及模拟源缓存所覆盖的约十万种投影帧无法找到一个逐字节相同帧。绝对哈希只检出精确重复，故另附所有 66 对文件的初、末和整窗场距离。计划以外的文件和未选 member 保持未读。[全 200 帧哈希](well_whole_trajectories.csv) · [所有逐对匹配](well_cross_file.csv) · [近重复场距离](well_near_trajectory.csv) · [范围回执](well_lineage.json)

**首尔实测。** Ree 与 Hwang 发布的 D2Q1 圆柱直径 0.02 m，Re 563，15 Hz，共 1,500 图像对，测量平面为流向 x 和竖直 z。只取得出版 ZIP 的目录、说明与单个公开 MAT 成员的压缩字节，总计 112,390,681 字节速度成员；无需下载同 ZIP 中的其他仿真场。成员解压后 CRC 与出版目录吻合。发布者确认坐标单位为米、速度为 m/s，导出的 v 是物理 w。实际解析 61×83，经源端登记的 filtered 速度对和保守面积平均，320 个研究帧全部有有效覆盖。固定间隔原点 0、200、…、1400，同一文件发出 8 个原生预报、32 次去噪。采用与两期剪切流相同候选与端点。独立入口 `seoul_panel.iteration()` 提供物理 X、b、v、Simple、线性，以及分开的标签和身份。原生误差尺度与数值域不合并。[发布者与 CC BY 4.0](https://data.mendeley.com/datasets/jfjz6zfxwg/1) · [原始网格及覆盖](seoul_layout.json) · [源与缓存身份](seoul_cache.json) · [第三设施锁](seoul_freeze.json)

解封过程中曾将元数据登记脚本的输出名改作区别，其字节变动触发原锁校验；首尔在读取任何 MAT 数值之前中止。将脚本恢复为 b9a803d3 中的相同字节后，两期锁重新通过，才发布第三设施预报。额外档案查询已另存成独立程序。这次停止与修复没有改动模型、网格、原点、端点或数据筛选。[原始守卫回执](seoul_predecode_dependency_failure.log) · [分段下载与 SHA](seoul_range_checksums.json)

已搜索 DiPred+ResCrct、TransPDE、NHP-PDE、DPOT+VAE+Di、OLD 中可读研究文本的具体记录名、发布 ID 与通用 shear_flow 标识。缓存、环境依赖、大文本及不公开训练历史不在范围。RealPDEBench 许可 CC BY-NC 4.0，The Well 和首尔实测均按 CC BY 4.0 发布。仓库只分发程序、元数据、误差和指纹。[使用史搜索范围](prior_search.json) · [RealPDEBench 发布者](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench)
