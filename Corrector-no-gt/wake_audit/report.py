"""Render condition-level results without selecting a winner on the confirmation set."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"results"


def render():
    effects=pd.read_csv(DATA/"comparisons.csv.gz")
    scores=pd.read_csv(DATA/"by_condition.csv.gz",dtype={"condition":str})
    clocks=pd.read_csv(DATA/"clock_contrasts.csv")
    costs=pd.read_csv(DATA/"accuracy_cost_curve.csv")
    include_new="sealed" in set(scores.cohort)
    tags=[("forced_test","源端历史 4 Re"),("historical","外部既有 5 工况")]+([("sealed","外部预注册 12 工况")] if include_new else [])
    def effect(tag,arm,base,start=1,stop=200):
        df=effects.query("cohort==@tag and arm==@arm and against==@base and lo==@start and hi==@stop")
        return df.iloc[0]
    def row(values):return "| "+" | ".join(map(str,values))+" |"
    def table(header,rows):return "\n".join([row(header),row(["---"]*len(header))]+[row(v) for v in rows])
    doc=["# 早期神经计算在无后续观测的尾流预测中值多少？",
         "本文评估在相同的初始 20 帧、最终参考和交接权重下，用神经轨迹替换廉价局部轨迹带来的误差与成本。在时钟干预中，同一次真实流动、发布时刻、可用观测数和物理验证时刻相同。源端和外部设施分别分析。[匿名论文](paper/main.pdf) · [复现说明](REPRODUCE.md) · [数据使用史](HISTORY.md)",
         "## 主比较",
         "MSE 按种子与起点、文件、物理工况逐级聚合。收益为 100 × (1 − 方法平均 MSE / 对照平均 MSE)。最后一列分别给出胜出的工况数和配对工况重采样区间。区间描述同设施工况间变异。"]
    rows=[]
    for tag,lbl in tags:
        for arm,base in [("handoff","full"),("handoff","mean"),("local_handoff","handoff"),("handoff","anchor"),("handoff","open")]:
            r=effect(tag,arm,base)
            rows.append([lbl,arm,base,f"{r.mse:.7f}",f"{r.base_mse:.7f}",f"{r.gain:+.1f}%",f"{r.wins}/{r.conditions}，[{r.low:+.1f}, {r.high:+.1f}]%"])
    doc.append(table(["队列","方案","对照","方案 MSE","对照 MSE","200 帧收益","胜数与 97.5% 区间"],rows))
    doc.append("full 为全程宽 FNO；handoff 为平滑交接；local_handoff 只将早期轨迹换成本地谐波预测，参考和交接权重相同；anchor 为源开发集选出的零神经调用类比增量；open 为独立训练的开环读出。[所有时段与对照](results/comparisons.csv.gz)")
    doc.extend(["## 逐工况与预注册判断","前 200 帧逐工况绝对 MSE，单位为 10⁻³。不同队列间的物理时间与信号能量都可能不同。"])
    rows=[]
    for tag,lbl in tags:
        g=scores.query("cohort==@tag and lo==1 and hi==200").pivot(index="condition",columns="arm",values="mse")
        for idx,r in g.iterrows():
            rows.append([lbl,idx]+[f"{1000*r[k]:.3f}" for k in ["full","mean","reference","anchor","open","handoff","local_handoff"]])
    doc.append(table(["队列","工况 ID","全 FNO","前缀均值","参考","类比增量","训练开环","神经交接","廉价交接"],rows))
    if include_new:
        a=scores.query("cohort=='sealed' and lo==1 and hi==200").pivot(index="condition",columns="arm",values="mse")
        assert len(a)==12
        joint=((a.handoff<a.full)&(a.handoff>a["mean"])).sum()
        fh=effect("sealed","handoff","full");mh=effect("sealed","handoff","mean")
        result="支持" if fh.gain>0 and mh.gain<0 else "未满足"
        late=[effect("sealed","handoff",k,161).gain for k in ("full","mean")]
        doc.append(f"{result}登记的总体双方向预测。相对完整 FNO 和前缀均值，{joint}/12 个工况同时呈预期方向；第 161–200 帧的两项平均收益分别为 {late[0]:+.1f}% 和 {late[1]:+.1f}%。新队列包含同一外部水槽剩余的全部 12 个减缩速度。")
    else:doc.append("另 12 个工况尚未完成冻结评分。")
    doc.extend(["## 验证时刻与检索时钟","下表的两个时钟分别决定匹配哪一段捐献轨迹，以及沿该轨迹以多快的步长读出。所有格用相同的候选端点和真值时刻，两种时钟均按帧序号索引为对照。"])
    rows=[]
    for tag,lbl in [("forced_dev","源开发 2 Re"),("forced_test","源历史 4 Re")]+([("sealed","外部预注册 12 工况")] if include_new else []):
        for s in ([4] if tag=="sealed" else [4,16]):
            part=clocks[(clocks.cohort==tag)&(clocks.stride==s)&(clocks.span.str.startswith("common_"))&(clocks.base_history=="index")&(clocks.base_future=="index")]
            vals=[part[(part.history==h)&(part.future==f)].iloc[0] for h,f in [("physical","index"),("index","physical"),("physical","physical")]]
            q=vals[-1]
            rows.append([lbl,s]+[f"{v.gain:+.1f}%" for v in vals]+[f"{q.wins}/{q.conditions}，[{q.low:+.1f}, {q.high:+.1f}]%"])
    doc.append(table(["队列","步长","仅检索","仅读出","两个时钟","两者胜数与区间"],rows))
    doc.append("源端每格 1,769 个端点，验证到 4 秒。外部辅助比较单独使用既有五工况拟合的库，共 155 个端点，验证到 20 秒。主要跨设施预测仅用原源端资料。[每一格及配对对照](results/clock_contrasts.csv) · [主图](paper/clocks.pdf)")
    doc.extend(["## 部署成本","每次一条轨迹，从 CPU 上的输入到完整连续 CPU 输出。8 个前缀，每个重复 3 次。下表为源评测的种子 42，精度主表另外平均了训练种子。"])
    rows=[]
    for h in (200,1200):
        for name in ("full","handoff","open","anchor","local_handoff","state"):
            a=costs.query("tag=='forced_test' and horizon==@h and arm==@name").iloc[0]
            rows.append([h,name,f"{a['mse'+str(h)]:.6f}",f"{a.mean_calls:.2f}/{a.p95_calls:.0f}",f"{a.p50_ms:.2f}/{a.p95_ms:.2f}",f"{a.assets_bytes/1e6:.2f}"])
    doc.append(table(["帧","方案","MSE","平均/p95 调用","p50/p95 毫秒","权重及库 MB"],rows))
    doc.append("全部预算、冷启动、传输字节和原始计时分别见[精度与成本](results/accuracy_cost_curve.csv)、[逐次测量](results/latency_samples.csv.gz)。")
    doc.extend(["## 适用范围","在既有源工况，神经路径相对外部替换路径有收益。在既有水槽工况，局部谐波替换改善平均点预测。源端跨时钟干预表明，同一个冻结模型仅改变帧索引和物理时刻的对应，就足以改变它与前缀均值的优劣。采样、视野、支撑和未知驱动同时变化的自然实验不能唯一识别跨设施失效原因。没有用水槽真值重新选择交接时机、符号或预测器。"])
    doc.append("完整场点预测、历次负结果、按工况统计的绝对误差和训练数据使用史均保留。[旧水槽结果](../complement/FACILITY_RESULTS.md) · [最近工作对照](RELATED.md) · [提交与披露](SUBMISSION.md)")
    (ROOT/"REPORT.md").write_text("\n\n".join(doc)+"\n")


if __name__=="__main__":render()
