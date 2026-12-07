# 方法近邻

- ICON 使用输入输出示例识别微分方程算子。这里的示例是同一过去观测内由严格前缀得到的真实短误差，检验的是已发终态速度修正的方向迁移。 [ICON 原始论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10523630/) · [作者代码](https://github.com/LiuYangMage/in-context-operator-networks)
- Test-Time Training 在测试样本构造自监督任务并更新参数。本次短预测的辅助权重预先冻结，部署仅做前向计算。方向重训在源未来标签上进行。 [Sun 等原始论文](https://proceedings.mlr.press/v119/sun20b.html)
- 组合比较沿用源域与强度匹配的参数。固定分量线性混合保留为强竞争，重点证据来自状态使用的同容量重训。 [既有 FFORMA 和 Synapse 身份](../../../../SOURCES.lock.json)
