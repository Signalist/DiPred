# 历史核验前的源选择

三组种子按轨迹配对。A、B、C 的完整 MSE 非劣门槛分别为 0.5%、2%、0.2%。合格候选中选择校准动态 MSE 最低者；每项只解锁一个候选及其匹配对照。

| 协议 | 冻结候选 | 匹配对照 | 相对强基础的动态改善及 95% 区间 | 相对匹配对照 |
|---|---|---|---|---|
| short | direct-RPOOL | direct-RFULL | +0.2103% [-0.2740, +0.4701] | +0.0965% [+0.0186, +0.3196] |
| unobserved | unobserved-FIXED | unobserved-CARRY | +1.1915% [-0.2578, +2.3791] | +0.6262% [-0.1353, +1.2531] |
| lttta | direct-RPOOL | direct-RFULL | +0.2006% [-0.4690, +0.5268] | +0.1368% [+0.0609, +0.3591] |

## 全部具备三种子校准结果的登记候选

| 协议 | 候选 | 完整改善 | 动态改善 | 完整门槛 |
|---|---|---:|---:|---|
| short | direct-POOL | +0.0794% | +0.0400% | 通过 |
| short | direct-FULL | +0.0329% | +0.0264% | 通过 |
| short | direct-RPOOL | +0.7281% | +0.2103% | 通过 |
| short | direct-RFULL | +0.6557% | +0.1140% | 通过 |
| short | direct-RTIED | +0.2193% | +0.1913% | 通过 |
| short | direct-RLOW | +0.3933% | -0.1106% | 通过 |
| short | direct-RSHRINK | +0.4031% | -0.0959% | 通过 |
| unobserved | unobserved-CARRY | +0.1985% | +0.5689% | 通过 |
| unobserved | unobserved-RESET | +0.2016% | +0.5378% | 通过 |
| unobserved | unobserved-CARRY260 | +0.1235% | +0.5613% | 通过 |
| unobserved | unobserved-RESET260 | +0.1228% | +0.5287% | 通过 |
| unobserved | unobserved-FIXED | +0.3550% | +1.1915% | 通过 |
| lttta | direct-POOL | +0.0671% | +0.0404% | 通过 |
| lttta | direct-FULL | -0.0803% | -0.0321% | 通过 |
| lttta | direct-RPOOL | +0.2567% | +0.2006% | 通过 |
| lttta | direct-RFULL | +0.1417% | +0.0639% | 通过 |
| lttta | direct-RTIED | -0.5198% | -0.2438% | 超出 |
| lttta | direct-RLOW | -0.0573% | -0.1044% | 通过 |
| lttta | direct-RSHRINK | -0.0586% | -0.0960% | 通过 |
| lttta | lttta-CARRY | +0.3374% | +0.1603% | 通过 |
| lttta | lttta-RESET | +0.3245% | +0.1557% | 通过 |

结果来自十条源校准文件。多次源探索和检查点选择会产生选择偏差。历史翼型与受控圆柱在以前的研究中均已暴露。原始选择值、所有允许权重与数据依赖的哈希均已冻结。[冻结清单](results/lock.json) · [逐轨迹配对表](results/source-tables/paired.csv)
