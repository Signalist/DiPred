# 恢复与边界

本轮以机制证据结题。已完成扩容与预算复核、三种子 flow、匹配 P/D 对照、两个几何条件及第二个冻结主干的真实场验证。可在研究目录直接重算配对表和验收记录。

```bash
source setup.sh
python campaign_tables.py
python counterexample_tables.py
python verify_campaign.py
```

主判断使用 [三种子比较](wide_confirmation/queries_pairs.csv)、[点风险](wide_confirmation/point_pairs.csv) 及 [中心交换](centre_cross_summary.csv)。直接复核首轮权重可运行 `python freeze_transfer.py`。主评估时的三份模型实现仍可由 `git show 2ea7478:research/residual_campaign/fine_point.py` 等方式取回。

这两组圆柱数据已用于检验。若新增独立条件并另启实验，优先检验在发报前能否识别条件均值的符号风险，先锁定独立轨迹或采集条件，再评估。现有四个合法统计量的留一轨迹探针未能预警普通圆柱的错向修正。再次调整既有种子、积分步数或压缩比例，对这个问题缺少判别力。
