# 执行方式与溯源

运行时只使用已有 Python、CUDA 和仓库依赖。以下项目在启动时核对了仓库、固定提交的 README 与执行入口。没有安装或拷贝第三方执行代码。

| 项目及固定版本 | 查验的执行方式 | 许可证及采用范围 |
|---|---|---|
| [karpathy/autoresearch](https://github.com/karpathy/autoresearch/tree/228791fb499afffb54b46200aca536f79142f117) | program.md 指导修改 train.py，固定时间运行 uv run train.py | 仓库 API 的许可证字段为空，固定提交的根目录 LICENSE 返回 404。只借鉴预先写明目标和预算 |
| [leo-lilinxiao/codex-autoresearch](https://github.com/leo-lilinxiao/codex-autoresearch/tree/0089369d803a2f3fa2a804aaf854c194cbc00241) | Codex 技能以指定命令校验试验，记录保留、回滚及失败 | 根目录 LICENSE 为 MIT。借鉴独立校验和可恢复台账 |
| [WecoAI/aideml](https://github.com/WecoAI/aideml/tree/b39bb0e145e7785bcbc29e1b5d123f01d8f04c2c) | Python 包和 aide CLI 在实验树上生成并评估候选 | 根目录 LICENSE 为 MIT。借鉴父实验关系，无需另接服务或 API |

本轮 GPU 为 NVIDIA A100-SXM4-80GB。每个训练 / 评估事件记录 PyTorch、CUDA、Python、代码提交、配置及父实验。每个头有独立初始化种子，封存的 SimpleRes 种子单独标明。台账使用两个追加事件保存运行前记录和终态时间、实际调用、原始文件指针。相同科学 ID 的重试带独立的 @ 序号。报告把先验候选和对照的结论分表保存。

调用从仓库根执行，预先加载 research/temporal_residual/env.sh。独立 worktree 的 .cache/temporal_residual 和 .cache/observable_dynamics 指向已有物理数据和发布缓存；本轮产生的大型训练片段另存 .cache/residual_ar。源登记含划分、物理文件名、窗口和依赖哈希。确认时使用只读已锁定权重，数值评分直接调用旧 CL measures。

部署表中 KEEP_DEPLOY 表示锁定方法通过历史翼型动态区间及完整 MSE 门槛；KEEP_RESEARCH 表示锁定比较未通过晋级条件，但保有研究证据；DROP 表示退出对应协议的部署竞争。机制表中的 KEEP_RESEARCH 也用于有鉴别力的负结果。执行失败可记 FAILED 并保留异常；若样本、缓存或信息边界审计失效，记 INVALID 并排除关联数值。实验台账在重试时追加事件。历史启动行的短模块名由 experiments.csv 恢复成可执行命令。
