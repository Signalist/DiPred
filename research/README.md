# 冻结 DiPred 残差研究索引

| 研究 | 问题 | 入口 |
|---|---|---|
| 完整时序与独立记忆 | 同容量整窗与分区读出、持续状态与重置、合法相位推断、闭环扰动和跨几何误差 | [中文报告](residual_memory_closure/REPORT.md) · [源选择](residual_memory_closure/SOURCE_SELECTION.md) · [复现](residual_memory_closure/README.md) |
| 残差状态与闭环训练 | 首帧与持续测量的效应、一步创新、跨冻结主干反传、初始历史记忆及实测错位发布 | [中文研究报告](residual_autoresearch/REPORT.md) · [部署与机制证据](residual_autoresearch/README.md) |
| 残差可观测性 | 历史空间基、合法系数、测量刷新、窗口计数与跨几何差异 | [报告](observable_dynamics/REPORT.md) · [方法](observable_dynamics/METHOD.md) |
| 时序残差与原 CL 专用头 | 局部相位读出、逐窗无观测回填及 LTTTA 测量更新 | [报告](temporal_residual/REPORT.md) · [复现](temporal_residual/README.md) |

其他模型家族、分位数预测及项目文档可从[仓库首页](../README.md)进入。
