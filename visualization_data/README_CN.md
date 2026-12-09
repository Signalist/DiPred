# DiPred CL 代表性真实流场

公开核心集保留 **3 条轨迹、37 条任务／方法运行记录**。翼型用 `3750_5.h5`，受控圆柱用 `9843_0.5.h5`，单圆柱用 `8531.h5`。这三条都有 A、B、C 的合法记录，且保留了 9843 的旧 J-G（811）与 FIXED（719）长程对照。全部轨迹、更多种子和扩展机制保存在本地归档。[归档清单及 SHA-256](release.json)

- A 保留 20 帧预测，B 和 C 保留连续 9 窗的全部 180 帧。三个几何均保留冻结 Backbone、SimpleRes、协议强基线和当前候选。A/C 的协议强基线为 spectral-plain，候选为 RPOOL。B 的强基线为 episode_plain，候选为 FIXED。
- NPZ 保留初始真实历史、各窗实际输入、真值、发布场、带符号残差及适用的模块输出。候选还保留其实际隐状态和阶段快照。B 各方法以自己的上个预测窗回填。C 每窗先预测和计分，再揭示真值并更新状态。
- 文本提供所有入选运行的初始历史、真值、预测和坐标，可按任务、方法、轨迹、提前量和速度通道读取。其他中间字段从案例 JSON 指向的 NPZ 读取。逐帧、逐窗及有记录的区域评分均有独立索引。

[案例和 NPZ 入口](manifest.json) · [CSV/JSON 入口](text/index.json) · [逐帧评分](metrics/index.json) · [模型定义及公式](model_definitions.md) · [绘图参数](plotting_style.json) · [数据来源和许可](DATA_LICENSE.md)

## 读取

```bash
python visualization_data/examples/read_text.py --ref CL --task B --method FIXED --file 9843_0.5.h5 --seed 719 --lead 180 --channel v
python visualization_data/examples/read_case.py --ref CL --task B --method FIXED --file 9843_0.5.h5 --seed 719
```

预测、真值和初始历史的存储轴为 `[u/v, time, row, column]`，实际输入历史为 `[window, u/v, time, row, column]`，评估网格为 32×64。NPZ 使用键 `value`，可用 `np.load(path, allow_pickle=False)`。数组来自已核验的冻结研究输出，沿用归档的评估网格、原帧索引及原数值。网格元数据记录具体时间、坐标和上游采样约定。上游速度文件未显式声明 SI 单位，亦未随流场提供标注的掩码和几何边界。

文本使用逐值核验的十进制 CSV。案例的张量描述按 C 顺序列出每个平面的切片。每个 `[page, first_row, row_count]` 指向 `text/blocks/w{width}/g{page//256:04}/{page:06}.csv` 中的零基行范围。用于指标的分片在 `text/metrics/blocks/`。提前量从 1 开始，预测第 1 帧对应时间数组索引 20。GitHub Contents API 可返回 Base64 包装的完整单个分片，示例读取器核验解码字节长度和 Git blob 哈希。

如需复刻 CL 图件，`plotting_style.json` 记录 RdBu_r、共享色标、原始空间方向和历史绘图逻辑。源评估网格和真实坐标均随案例提供。[绘图与 NumPy 示例](examples)
