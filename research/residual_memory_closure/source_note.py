"""Render the recorded source selection before the authorized historical forecasts."""
import pandas as pd
from .common import HERE,OUT
from .lock import REF,verify


def main():
    lock=verify();p=pd.read_csv(OUT/"source-tables/paired.csv")
    lines=["# 历史核验前的源选择","",
           "三组种子按轨迹配对。A、B、C 的完整 MSE 非劣门槛分别为 0.5%、2%、0.2%。合格候选中选择校准动态 MSE 最低者；每项只解锁一个候选及其匹配对照。",
           "","| 协议 | 冻结候选 | 匹配对照 | 相对强基础的动态改善及 95% 区间 | 相对匹配对照 |",
           "|---|---|---|---|---|"]
    for t,m in lock["selected"].items():
        c=lock["controls"][t];s=p[(p.role=="calibration")&(p.task==t)&(p.method==m)&(p.metric=="dynamic")]
        def estimate(r):
            q=s[s.reference==r].iloc[0]
            return f"{q.gain:+.4f}% [{q.lo:+.4f}, {q.hi:+.4f}]"
        lines.append(f"| {t} | {m} | {c} | {estimate(REF[t])} | {estimate(c)} |")
    lines+=["","## 全部具备三种子校准结果的登记候选","","| 协议 | 候选 | 完整改善 | 动态改善 | 完整门槛 |","|---|---|---:|---:|---|"]
    for t,entries in lock["calibration"].items():
        for k,v in entries.items():
            lines.append(f"| {t} | {k} | {v['mse_gain']:+.4f}% | {v['dynamic_gain']:+.4f}% | {'通过' if v['eligible'] else '超出'} |")
    lines+=["","结果来自十条源校准文件。多次源探索和检查点选择会产生选择偏差。历史翼型与受控圆柱在以前的研究中均已暴露。原始选择值、所有允许权重与数据依赖的哈希均已冻结。[冻结清单](results/lock.json) · [逐轨迹配对表](results/source-tables/paired.csv)"]
    (HERE/"SOURCE_SELECTION.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":main()
