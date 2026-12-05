# 研究来源与适用边界

本轮读取了 12 个公开代码仓库的 42 个文件。GitHub 连接器解析仓库及提交，随后将锁定提交下取得的文件字节与递归 Git 树逐个核对。提交号、许可证来源、文件路径、Git blob 与 SHA-256 见[来源锁](SOURCES.lock.json)。外部代码仅供阅读，本轮沿用 DiPred 环境和真实数据。

## 用于当前实验的四项实践

| 来源与实际版本 | 采用内容 |
|---|---|
| [The Agentic Researcher · 82d1e3f](https://github.com/ZIB-IOL/The-Agentic-Researcher/blob/82d1e3fec5f78863c70c015d2090b9823966e97b/INSTRUCTIONS.md) · MIT | 先验证张量、梯度与小样本，再检查真实留出预测；用实际代码或回执支持结论，保留实施失败与方法表现的区分。 |
| [AI Scientist v2 · 96bd516](https://github.com/SakanaAI/AI-Scientist-v2/blob/96bd51617cfdbb494a9fc283af00fe090edfae48/ai_scientist/perform_ideation_temp_free.py) · 自定义 AI Scientist Source Code License 1.0 | 反思每个假设能否被更简单实验否证，采用并列实验及其父假设。bfts_config.yaml 中的草案、调试和多种子属于不同实验阶段。 |
| [AutoResearchClaw · be4ba47](https://github.com/aiming-lab/AutoResearchClaw/blob/be4ba4755bf1b52220f25e13b2293b5956590070/prompts.default.yaml) · MIT | 读取 hypothesis_gen、experiment_design、result_analysis、research_decision、knowledge_archive，对应否证条件、匹配对照、实测数值、继续或转向、保留可重放结果。 |
| [autoresearch · 228791f](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) · README 声明 MIT | 冻结评价过程和累计记录。本轮保留崩溃及未达门槛的实际状态，由多项预登记对照决定下一步。 |

## 机制依据

**CCDM。** Li、Chen、Xiong 的预印本于 2024 年发布，期刊 DOI 对应 2026 年 IEEE Transactions on Artificial Intelligence。模型以历史条件 x 和扩散步 k 对加噪未来进行预测。network.py 将时间向量嵌入各变量 token 后做跨变量交互。启用窗内归一化时，未来与历史使用同一组历史均值和标准差。正例主要监督可切换为噪声或干净数据。model.py 的 variation 负例按八帧重排，scaling 对每通道作幅度扰动。20 帧直接用整数除法后重塑为 2×8 会出现形状错误。cal_contrastive_loss 的负例目标始终使用 neg_noise，若选择 y0 参数化，正负例评分的量便不同。本轮的同轨迹、同提前量、近幅度观测是检验方向信息的对照，时间置乱只适合单独诊断。CCDM 固定树中未发现许可文件，代码依赖 PyTorch、NumPy、SciPy 和本地模块。[预印本](https://arxiv.org/abs/2410.02168v1) · [期刊](https://doi.org/10.1109/TAI.2026.3679847) · [正负例代码](https://github.com/LSY-Cython/CCDM/blob/a9a4998d397861b5a3f081ed7f05baeedc88cd2b/model.py#L130) · [反向核](https://github.com/LSY-Cython/CCDM/blob/a9a4998d397861b5a3f081ed7f05baeedc88cd2b/diffusion.py#L43)

**CGFM 与 CN-Diff。** CGFM 提出从辅助预测的条件分布出发，将路径两端都与同一段历史配对。本任务将可分离高斯作为候选起点，用相同网络的非相关噪声臂隔离起点贡献。仿射路径上的线性插值导数给出逐例速度目标；积分时钟在一次完整 20 帧预测内部运行。Meta 的通用路径与 ODE 接口对应这一数学操作，setup.py 要求 Python ≥3.9、PyTorch、NumPy 和 torchdiffeq，仓库采用 CC-BY-NC-4.0。本轮未采用带版本回执的 CGFM 作者代码。CN-Diff 的条件来自历史，训练时对未来作可学习变换并加噪。其 p_sample_loop 以历史条件加新噪声初始化，传入的 batch_y 用于形状。训练代码变量 pred_noise 在配置分支中实际与 batch_y 比较。它提供了条件先验的对照思路，代码使用训练数据拟合 StandardScaler；固定树中未发现许可证文件。[CGFM v3](https://arxiv.org/abs/2507.07192v3) · [仿射路径参考](https://github.com/facebookresearch/flow_matching/blob/11568d37f8d5a080e12aa7b5305d9c35ae07d136/flow_matching/path/affine.py) · [CN-Diff 原文](https://proceedings.mlr.press/v267/rishi25a.html) · [条件正反过程](https://github.com/quest-lab-iisc/CNDiff/blob/6020b42c98599bee101ea13d409651d129e3aa9d/models/diffusion_model.py#L64)

**联合评价。** Lakatos 将能量评分与 variogram 组成天气站集合后处理目标，前者检验集合与实况之间的距离及集合离散度，后者针对配对差值。这里按预登记的空间、时间或分量关系解释各项，本轮不需引入天气站图。Pic 等的命题 1–2 支持对固定变换后的分布和观测计分，再以预定非负权重聚合；有限组非单射变换只检验其可识别部分。区域均值、区域差和极值之间的冲突应保留。其 R 仓库 MIT，模拟用 scoringRules 等包，和本地 PyTorch 实现无运行时依赖。[天气后处理原文](https://doi.org/10.1002/qj.70119) · [聚合与变换原文](https://ascmo.copernicus.org/articles/11/23/2025/) · [R 实现](https://github.com/pic-romain/aggregation-transformation/tree/d6a7e403707a7082746e9c9e85c5f0e59e496907)

## 已核对的备选实现

- Rank-N-Contrast 的 loss.py 用连续标签距离给同批负例排序，如需迁移到速度场，应区分误差幅度与归一化后的方向距离。此树未发现独立许可文件。[实现](https://github.com/kaiwenzha/Rank-N-Contrast/blob/eca433b44650846c063f466a6cfb0f298f8c64e1/loss.py)
- PhysicsNeMo 的 generative/corrdiff 已迁至 weather/corrdiff，后者也已明确停止维护。该提交推荐 regional_weather_diffusion，覆盖条件降尺度和自回归区域预报。根目录采用 Apache-2.0。[旧入口](https://github.com/NVIDIA/physicsnemo/blob/23159a0154f03053a2dab038bc7dbdeaaeaa7114/examples/weather/corrdiff/README.md) · [维护入口](https://github.com/NVIDIA/physicsnemo/blob/23159a0154f03053a2dab038bc7dbdeaaeaa7114/examples/weather/regional_weather_diffusion/README.md)
- PDE-Refiner 原文第 4 节给出 pdearena，当前的 pderefiner.py 采用多步细化来降低弱频率误差。DYffusion 在生成过程中调用时间插值器。两者分别采用 MIT、Apache-2.0，未运行。[PDE-Refiner 原文](https://arxiv.org/html/2308.05732v2) · [实现](https://github.com/pdearena/pdearena/blob/78a8b03d50115d8bb24ce9f04efa5b920fcd4369/pdearena/models/pderefiner.py) · [DYffusion](https://github.com/Rose-STL-Lab/dyffusion/blob/f34e96a2b9e3df43ba4e1e4461c9e1ffef652e7a/src/diffusion/dyffusion.py)

## DiPred 阅读起点

按源验证、旧开发、历史顺序，3a26fa7 的三种子空间差分头相对强直接的物理 MSE 优势为 0.882%、0.653%、0.796%。同一提交中，固定联合因子对晚段中央区域的 CRPS 为 0.006345、0.004671、0.006319，而每区域一个标量尺度为 0.006233、0.004706、0.006160。历史覆盖 66.7% 与名义 90% 之间仍有差距。三个队列有使用史。fit_law.py 对已按条件尺度标准化的误差积累未中心化二阶矩；类别为 joint 的模型仅在两个轴对内联合，样本的主要条件依赖来自尺度。这些结果支持将空间差分、每查询标量和静态相关场列为竞争对照。早期全场读出、符号与短波形的配对证据，以及有反馈的 DY/TS、32 原生轨迹的 others 等协议，均在上次固定版本的地图中分列。[点确认](../residual_joint_law/point_confirmation.csv) · [概率评分](../residual_joint_law/prob_summary.csv) · [统计构造](../residual_joint_law/fit_law.py) · [已有协议地图](../residual_joint_law/EXPLORATION_LOG.md)
