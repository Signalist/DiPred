# 数据来源与署名

实测翼型历史来自 NeurIPS 2026 RealPDE Competition 公开训练发布中的 train_real。DiPred 的 test、validation 和 calibration 是研究者对公开训练文件的划分。主干重放、数值圆柱、流固耦合与早期配对域的清单分别绑定各自的公开源文件、行索引和起点。封闭竞赛评测服务器的隐藏文件不在本库的数据来源中。[RealPDE Competition 公开数据与许可](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDE-Competition-Data/blob/main/README.md) · [RealPDEBench 数据与许可](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/blob/main/README.md)

原数据由西湖大学 AI for Scientific Simulation and Discovery Lab 及 RealPDEBench 作者团队发布，采用 Creative Commons Attribution–NonCommercial 4.0 International。使用和转发原数据及其改编时须署名、标明改动，并遵守非商业许可条件。[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

**基准论文**　Peiyan Hu, Haodong Feng, Hongyuan Liu, Tongtong Yan, Wenhao Deng, Tianrun Gao, Rong Zheng, Haoren Zheng, Chenglei Yu, Chuanrui Wang, Kaiwen Li, Zhi-Ming Ma, Dezhi Zhou, Xingcai Lu, Dixia Fan, Tailin Wu. *RealPDEBench: A Benchmark for Complex Physical Systems with Real-World Data*. ICLR 2026. [论文](https://openreview.net/forum?id=y3oHMcoItR)

本次改编沿用各研究已登记的采样与评估网格，选取历史及预测窗口，并从 DiPred 冻结实验导出模型输出、残差、状态和评分。文本分片仅把已有数值写为可无损回读的十进制 CSV。原始训练文件、全部原始分片和模型权重不随核心库发布。来源提交、派生方法和变换记录见各案例 JSON、grids、provenance 与 plotting_style.json。
