"""Render a Chinese decision report and figures from the final signed tables."""
import csv
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research.corrector_window_study.data import read_json

from .protocol import FIGURES, FOCAL, HISTORICAL, OUT


def read(name):
    with (OUT/f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def pct(value):
    return f"{float(value):+.3f}%" if value not in ("",None) else "—"


def gain(row,base="B_pct"):
    return float(row[base])


def conclusion(frozen):
    scores=read("scores")
    lookup={(r["split"],r["policy"],r["arm"]):r for r in scores}
    changes=read("contrasts")
    primary={(r["split"],r["control"]):r for r in changes if r["arm"]=="AE0_EN" and r["policy"]=="fixed"
             and r["comparison"] in ("P1","P2")}
    hist=lookup["historical_test","fixed","AE0_EN"]
    later=[lookup[key,"fixed","AE0_EN"] for key in ("period_new","period_extended")]
    confidence=lambda r:f"{pct(r['pct'])} [{pct(r['lower_pct'])}, {pct(r['upper_pct'])}]"
    concentrated=next(r for r in read("trajectory_concentration") if (r["split"],r["arm"],r["baseline"])==("historical_test","AE0_EN","B"))
    omit=next(r for r in read("trajectory_sensitivity") if (r["split"],r["arm"],r["baseline"],r["scenario"])==
              ("historical_test","AE0_EN","B","exclude_top_2"))
    lead=read("lead_gain_decomposition")
    lead2=[r for r in lead if (r["scope"],r["axis"],r["lead"],r["arm"])==("global","lead","2","AE0_EN")]
    train_lead=read("development_gain_diagnostics")
    dev2=[r for r in train_lead if (r["axis"],r["lead"],r["arm"])==("lead","2","AE0_EN")]
    new_channels=[r for r in train_lead if (r["split"],r["axis"],r["lead"],r["arm"])==
                  ("development_extended","lead_channel","2","AE0_EN")]
    channel_text="扩展开发的分通道第 2 帧净收益为 "+"，".join(f"{r['channel']} {float(r['G_B']):+.4g}" for r in new_channels)+"。"
    support=[r for r in read("boundary_support") if (r["arm"],r["lead"],r["geometric_support"])==("AE0_EN","2","True")]
    known_lags=sorted(int(r["physical_lag"]) for r in support)
    window_support=f"现有 CNN 三层零填充卷积下，第 2 帧只能读取历史第 {min(int(r['input_lead']) for r in support)}–{max(int(r['input_lead']) for r in support)} 帧，跨窗距离为 {known_lags[0]}–{known_lags[-1]} 帧。梯度探针验证支持范围。"
    stage=[r for r in changes if (r["split"],r["policy"],r["comparison"])==("historical_test","fixed","P3")][0]
    switch=read("reference_switch_contrasts")
    full=[r for r in switch if r["arm"]=="AE0" and r["switched_reference"]=="full"]
    mixed=[r for r in switch if r["arm"]=="AE0" and r["train_reference"]=="mixed"]
    selections=frozen["selections"]
    reported={}
    for rule in ("old","extended","early","archived_old","archived_early"):
        winner=selections[rule]
        label=f"rule_{rule}"
        arm=winner["arm"]
        reported[rule]=dict(winner,transfer={s:lookup[s,label,arm] for s in HISTORICAL})
    def description(rule):
        q=reported[rule]
        return f"{q['arm']} 第 {q['step']} 步，历史 24 窗 {pct(q['transfer']['historical_test']['B_pct'])}，额外 168 窗 {pct(q['transfer']['period_extended']['B_pct'])}"
    native_improvement=hist["native_pct"]
    runtime=read("inference_cost")
    latency={r["arm"]:r for r in runtime if r["mode"]=="release"}
    historical_b=primary["historical_test","B"]
    historical_a0=primary["historical_test","A0_EN"]
    late_mechanism="。".join(f"{split} 的 C_B {float(lookup[split,'fixed','AE0_EN']['C_B']):+.4g}，U_B {float(lookup[split,'fixed','AE0_EN']['U_B']):.4g}"
                            for split in HISTORICAL)
    stage_value=lambda r: f"{r['train_reference']} 的匹配减切换 G_B {float(r['G_B_difference']):+.4g} [{float(r['G_B_lower']):+.3g}, {float(r['G_B_upper']):+.3g}]，G_H {float(r['G_H_difference']):+.4g} [{float(r['G_H_lower']):+.3g}, {float(r['G_H_upper']):+.3g}]"
    temporal=read("history_temporal_relations")
    relationship="。".join(f"{kind} 相邻窗的第 20→1 帧平均 Pearson {mean(float(r['pearson']) for r in temporal if r['history']==kind and r['lag']=='1'):+.3f}"
                           for kind in ("R","E0","E1"))
    risk=read("trajectory_concentration")
    time_coverage="。".join(f"{r['split']} 有 {r['improved_tracks']}/{r['tracks']} 条轨迹、{r['improved_windows']}/{r['windows']} 窗优于 B"
                           for r in risk if r["arm"]=="AE0_EN" and r["baseline"]=="B" and r["split"] in HISTORICAL)
    tracks=read("trajectories")
    def track_gains(scope):
        return {r["trajectory"]:float(r["G_B"]) for r in tracks if (r["split"],r["arm"],r["policy"])==(scope,"AE0_EN","fixed")}
    original_tracks,latest_tracks=(track_gains(scope) for scope in ("historical_test","period_extended"))
    flips=sum(original_tracks[k]>0 and latest_tracks[k]<0 for k in original_tracks)
    modes=[r for r in lead if (r["scope"],r["axis"],r["arm"])==("global","mode","AE0_EN")]
    mode_text=[]
    for scope in ("historical_test","period_extended"):
        values=[]
        for group in (range(1,11),range(11,21)):
            values.append(sum(float(r["G_B"])/40 for r in modes if r["split"]==scope and int(r["mode"]) in group))
        mode_text.append(f"{scope} 的低序和高序模式净收益贡献为 {values[0]:+.4g} 和 {values[1]:+.4g}")
    optional=frozen["optional"]
    strong=lambda rows: all(float(r["G_H_lower"])>0 and float(r["G_B_lower"])>0 for r in rows)
    rules_same=selections['old']['arm']==selections['extended']['arm']
    questions=[
        ("收益集中","支持",f"历史 24 窗中 {concentrated['improved_tracks']}/{concentrated['tracks']} 条轨迹有净收益。正收益最大的两条占 {float(concentrated['top_two_share']):.1%}，剔除两条后的描述性变化为 {pct(omit['pct'])}。"+time_coverage+"。"),
        ("历史早期与较晚时段","支持","、".join(f"{key} 相对 B {pct(lookup[key,'fixed','AE0_EN']['B_pct'])}" for key in HISTORICAL)+f"。有 {flips} 条轨迹从历史 24 窗净改善变为额外 168 窗净退步。逐轨迹和去重的累计收益见时间数据。"),
        ("内积和能量的变化","支持",late_mechanism+"。较晚时段的净收益变化主要伴随有效内积下降，修正能量接近原水平。"+"。".join(mode_text)+"。模式贡献按全 20 帧及两通道归一。"),
        ("第 2 帧是否有可复现的训练侧原因","部分支持" if frozen["exploration"]["repeated_early_lead"] else "未支持",
         "。".join(f"{r['split']} 第 2 帧相对 B {pct(r['B_pct'])}，C_B {float(r['C_B']):+.4g}，U_B {float(r['U_B']):.4g}" for r in (*dev2,*lead2))+"。"+channel_text+window_support+"收益变化对 padding 的归因需要配对对照。"),
        ("R、E0 和 E1 的条件价值","部分支持",relationship+f"。真实历史下 AE0 对 A0 的补充收益为 {confidence(historical_a0)}。状态分层给出可观测条件、覆盖和实际净收益。"),
        ("同阶段 E1","支持" if float(stage['lower_pct'])>0 else "部分支持",f"AE1_EN 对 AE0_EN 的配对改善为 {confidence(stage)}。E1 是冻结基座生成的派生表示。"),
        ("相对 A0 的收益何以没有总是超过 B","支持",f"历史 24 窗相对 A0 为 {confidence(historical_a0)}，相对 B 为 {confidence(historical_b)}。G_B 等于相对 A0 的收益加上 A0 相对 B 的收益，较晚队列逐项列出。"),
        ("匹配参考是否更有效","支持" if strong(full) else "部分支持", "。".join(stage_value(r) for r in full)+"。同一开发轨迹上比较，两个折共享评价对象。"),
        ("切换完整部署参考时的下降","支持" if strong(full) else "未支持","。".join(f"{r['train_reference']} 的绝对 MSE 变化 {float(r['absolute_mse_change']):+.4g}（{pct(r['relative_mse_change'])}）" for r in full)+"。相对于各自 B 的点估计下降，同损失 A0 的增量收益在两折呈不同方向。"),
        ("混合 OOF 是否增强稳健性","未支持","。".join(stage_value(r) for r in mixed)+"。混合模型见过更多训练轨迹，训练量与参考混合的作用相互混杂。"),
        ("原开发时间覆盖","支持",f"原 24 窗覆盖 12 条开发轨迹。登记了 {len(read_json(OUT/'development_expansion.json')['rows'])} 个合法窗口，时间块基于合法索引。所有扩展来自原开发轨迹。"),
        ("扩展开发的选模效果","部分支持" if not rules_same else "未支持",description("old")+"。"+description("extended")+"。轨迹留一的候选稳定性与三块等权排名另表列出。"),
        ("早停能否解决迁移退步","未支持" if selections['early']['step']==6000 else "部分支持",description("early")+"。已有早停口径为 "+description("archived_early")+"。"),
        ("定向修改","部分支持" if optional else "尚未完成",("已登记并执行强 EN 配对对照。相应 P6 表列出原结构和同损失 A0。" if optional else "开发证据未满足登记的联合触发条件，本轮未训练定向修改。")),
        ("是否继续增加第三纠错阶段","未支持" if any(gain(r)<0 for r in later) else "部分支持","继续扩大结构搜索缺少一致的时间覆盖和独立确认。保留已训练头用于机制研究。"),
        ("当前运行及研究模型","支持",f"默认 B。AE0_EN 用于研究样本特定历史，IB_EN 是扩展开发选出的时间迁移候选，ID_TM2 保留为较小发布链对照。B 的配对交错端到端中位延迟为 {float(latency['B']['ms_median']):.2f} ms，AE0_EN 相对 B 的同轮中位差为 {float(latency['AE0_EN']['paired_delta_B']):+.2f} ms。"),
        ("证据与解释边界","部分支持","轨迹等权、时段覆盖与参考切换都有直接证据。输出能量、历史目标相关和参考分布差异属于机制证据，各自不足以识别物理因果。工况为冻结主干下的 Corrector 压力测试。"),
        ("下一轮方向","支持","优先提高开发时间覆盖并获取独立轨迹。保留 B、原 ID 与 AE0 的冻结对照。")]
    title=["# DiPred 历史残差纠错的时间迁移与参考一致性","",
           f"建议默认运行 **B**。保留 **AE0_EN** 作历史机制研究，**IB_EN** 作时间迁移复验，**ID_TM2** 作旧链对照。历史 24 窗 AE0_EN 对 Native 改善 {pct(native_improvement)}，对 S3 改善 {pct(hist['s3_pct'])}，对旧 ID_TM2 改善 {pct(hist['old_ID_pct'])}。", "",
           "## 主要时间与工况结果", "", "| 队列 | AE0_EN MSE | 相对 B | 相对同损失 A0 |", "| --- | ---: | ---: | ---: |"]
    for split in (*HISTORICAL,"holdout_upper","holdout_lower"):
        row=lookup[split,"fixed","AE0_EN"]
        title.append(f"| {split} | {float(row['mse']):.9g} | {confidence(primary[split,'B'])} | {confidence(primary[split,'A0_EN'])} |")
    title.extend(["", "所有 MSE 百分比按轨迹等权聚合后计算。区间按轨迹重抽样 10,000 次。历史队列存在包含关系，额外时段仍沿用同一批轨迹。", ""])
    for i,(question,level,result) in enumerate(questions,1):
        title.extend([f"## {i}. {question}","",f"**{level}。** {result}", ""])
    proof=read_json(OUT/"verification.json")
    cost=frozen["training_cost"]
    title.extend(["## 交付和复现", "",f"新增完整头 {cost['complete_new_heads']} 个，MSE 前缀 {cost['prefixes']} 个，新增参考教师 {cost['reference_training']} 个。"
                  f"归档复现 {proof['replay']['rows']} 项，最大 MSE 差 {proof['replay']['max_error']:.4g}。",
                  "", "```bash", "source env.sh", 'export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"',
                  "python -u -m research.corrector_transfer_diagnosis.run all", "```", "",
                  "[完整逐帧](leads.csv) · [参考切换](reference_switch_matrix.csv) · [时间与轨迹](temporal_transfer.csv) · "
                  "[开发选模](development_selection_comparison.csv) · [交错成本](inference_cost.csv) · [图表](../../.User/corrector_transfer_diagnosis)"])
    (OUT/"DECISION_REPORT.md").write_text("\n".join(title)+"\n",encoding="utf-8")


def figures(frozen):
    FIGURES.mkdir(parents=True,exist_ok=True)
    scores=read("scores")
    cells={(r["split"],r["policy"],r["arm"]):r for r in scores}
    arms=["B","A0_EN","AE0_EN","AE1_EN","ID_TM2"]
    temporal=read("temporal_transfer")
    leads=read("lead_gain_decomposition")
    groups=("historical_test","period","period_new","period_extended")
    colors=plt.get_cmap("tab10")
    def save(fig,number,name):
        fig.tight_layout()
        fig.savefig(FIGURES/f"{number:02d}_{name}.png",dpi=145,bbox_inches="tight")
        plt.close(fig)
    def lines(ax,table,names,key,x,filters):
        for name in names:
            batch=sorted((r for r in table if r["arm"]==name and all(r[k]==v for k,v in filters.items())),key=lambda r:float(r[x]))
            if batch:
                ax.plot([float(r[x]) for r in batch],[float(r[key]) for r in batch],label=name,marker=".",linewidth=1)
        ax.legend(fontsize=7)

    fig,ax=plt.subplots(figsize=(12,4))
    data=read("trajectories")
    labels=sorted({r["trajectory"] for r in data if r["split"]==groups[0]})
    for arm in arms:
        indexed={r["trajectory"]:r for r in data if (r["split"],r["policy"],r["arm"])==(groups[0],"fixed",arm)}
        ax.plot(labels,[float(indexed[k]["mse"]) for k in labels],label=arm,marker=".")
    ax.set_ylabel("Physical MSE"); ax.tick_params(axis="x",labelrotation=50); ax.legend()
    save(fig,1,"trajectory_accuracy")
    fig,axes=plt.subplots(4,6,figsize=(21,12))
    paired_axes=list(zip(axes[:,::2].ravel(),axes[:,1::2].ravel()))
    for (ax,mse),track in zip(paired_axes,labels):
        for i,arm in enumerate(("AE0_EN","AE1_EN","ID_TM2")):
            records=sorted((r for r in temporal if (r["split"],r["trajectory"],r["arm"])==("historical_unique",track,arm)),key=lambda r:int(r["start"]))
            times=[float(r["physical_issue"]) for r in records]
            ax.plot(times,[float(r["G_B"]) for r in records],color=colors(i),label=arm,linewidth=1)
            mse.plot(times,[float(r["mse"]) for r in records],color=colors(i),label=arm,linewidth=1)
        for j,(name,field) in enumerate((("Native","native_mse"),("S3","s3_mse"),("B","B_mse"))):
            mse.plot(times,[float(r[field]) for r in records],linewidth=.8,linestyle="--",label=name,color=colors(j+3))
        ax.axhline(0,color=".6",linewidth=.7); ax.set_title(f"{track} gain vs B",fontsize=9)
        mse.set_title(f"{track} physical MSE",fontsize=9)
    paired_axes[0][0].legend(fontsize=6); paired_axes[0][1].legend(fontsize=6,ncol=2)
    fig.supxlabel("Physical time of last observed frame")
    save(fig,2,"trajectory_time")
    fig,ax=plt.subplots(figsize=(11,4))
    for i,arm in enumerate((*arms[1:],"IB_EN")):
        ax.plot(groups,[gain(cells[s,"fixed",arm]) for s in groups],label=arm,marker="o")
    ax.axhline(0,color=".6"); ax.set_ylabel("MSE reduction versus B (%)"); ax.legend()
    save(fig,3,"temporal_cohorts")
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for ax,split in zip(axes.flat,groups):
        lines(ax,leads,arms[1:],"B_pct","lead",dict(split=split,scope="global",axis="lead")); ax.set_title(split)
        ax.axhline(0,color=".6"); ax.set_xlabel("Lead"); ax.set_ylabel("Reduction versus B (%)")
    save(fig,4,"full_lead_accuracy")
    for number,suffix in ((5,"B"),(6,"H")):
        fig,axes=plt.subplots(2,2,figsize=(12,7))
        for ax,split in zip(axes.flat,groups):
            batch=sorted((r for r in leads if (r["split"],r["scope"],r["axis"],r["arm"])==(split,"global","lead","AE0_EN")),key=lambda r:int(r["lead"]))
            for label,sgn in (("C",2),("U",-1),("G",1)):
                ax.plot(range(1,21),[sgn*float(r[f"{label}_{suffix}"]) for r in batch],label=f"{label}_{suffix}",marker=".")
            ax.axhline(0,color=".6"); ax.set_title(split); ax.set_xlabel("Lead"); ax.legend(fontsize=7)
        save(fig,number,f"lead_decomposition_{suffix}")
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    diagnostics=read("development_gain_diagnostics")
    for ax,split in zip(axes.flat,("train_oof","development","development_extended",*groups[:3])):
        table=diagnostics if split in ("train_oof","development","development_extended") else leads
        for channel in ("u","v"):
            batch=sorted((r for r in table if (r["split"],r["arm"],r["axis"],r["channel"],r.get("scope","global"))==
                  (split,"AE0_EN","lead_channel",channel,"global") and int(r["lead"])<=3),key=lambda r:int(r["lead"]))
            ax.plot([int(r["lead"]) for r in batch],[float(r["G_B"]) for r in batch],marker="o",label=channel)
        ax.set_title(split); ax.axhline(0,color=".6"); ax.set_xticks((1,2,3)); ax.legend()
    save(fig,7,"early_leads")
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    sensitivity=read("trajectory_sensitivity")
    for ax,split in zip(axes,(groups[0],groups[-1])):
        batch=sorted([r for r in sensitivity if (r["split"],r["arm"],r["baseline"],r["scenario"])==(split,"AE0_EN","B","leave_one")],key=lambda r:float(r["pct"]))
        ax.barh([r["group"] for r in batch],[float(r["pct"]) for r in batch]); ax.set_title(split); ax.set_xlabel("Reduction after omission (%)")
    for track in labels:
        batch=sorted([r for r in temporal if (r["split"],r["arm"],r["trajectory"])==("historical_unique","AE0_EN",track)],key=lambda r:int(r["start"]))
        axes[2].plot([float(r["physical_issue"]) for r in batch],[float(r["cumulative_G_B"]) for r in batch],label=track)
    axes[2].set_title("Cumulative net gain by track"); axes[2].set_xlabel("Physical time"); axes[2].legend(fontsize=6,ncol=2)
    save(fig,8,"concentration_sensitivity")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    switch={(r["train_reference"],r["evaluation_reference"]):r for r in read("reference_switch_matrix") if r["arm"]=="AE0" and r["axis"]=="window"}
    trains=("ref0","ref1","mixed"); refs=("ref0","ref1","full")
    for ax,key in zip(axes,("B_pct","A0_pct")):
        values=np.array([[float(switch[i,j][key]) for j in refs] for i in trains]); bound=max(abs(values.min()),abs(values.max()),1e-9)
        im=ax.imshow(values,cmap="RdBu_r",vmin=-bound,vmax=bound)
        for i,j in np.ndindex(values.shape):
            color="white" if abs(values[i,j])>.67*bound else "black"
            ax.text(j,i,f"{values[i,j]:+.2f}",ha="center",va="center",color=color)
        ax.set_xticks(range(3)); ax.set_xticklabels(refs); ax.set_yticks(range(3)); ax.set_yticklabels(trains)
        ax.set_title(key); ax.set_xlabel("Evaluation reference"); ax.set_ylabel("Training reference"); fig.colorbar(im,ax=ax)
    save(fig,9,"reference_switch")
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    distribution=read("reference_distribution")
    for ax,axis in zip(axes,("lead","mode")):
        for name in ("ref0","ref1","full"):
            for field in ("E0","E1"):
                batch=[r for r in distribution if (r["reference"],r["field"],r["axis"],r["channel"])==(name,field,axis,"u")]
                ax.plot([int(r["index"]) for r in batch],[float(r["rms"]) for r in batch],label=f"{name} {field}")
        ax.set_xlabel(axis); ax.set_ylabel("Physical RMS (u)"); ax.legend(fontsize=7)
    save(fig,10,"reference_distribution")
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    relation=read("history_temporal_relations"); limit=max(abs(float(r["pearson"])) for r in relation)
    for row,channel in zip(axes,("u","v")):
        for ax,kind in zip(row,("R","E0","E1")):
            arr=np.empty((20,20))
            for r in relation:
                if (r["channel"],r["history"])==(channel,kind): arr[int(r["previous_lead"])-1,int(r["lead"])-1]=float(r["pearson"])
            im=ax.imshow(arr,vmin=-limit,vmax=limit,cmap="RdBu_r",origin="lower",extent=(.5,20.5,.5,20.5)); ax.set_title(f"{channel} {kind}")
            ax.set_xlabel("Current lead"); ax.set_ylabel("Previous lead"); fig.colorbar(im,ax=ax)
    save(fig,11,"historical_time_relation")
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    strata=read("observable_strata")
    for ax,name in zip(axes.flat,("E0_rms","E1_rms","previous_b_gain","current_native_d1","gradient","cosine_E0_E1")):
        for s in groups:
            batch=sorted([r for r in strata if (r["split"],r["arm"],r["feature"])==(s,"AE0_EN",name)],key=lambda r:int(r["band"]))
            ax.plot([int(r["band"]) for r in batch],[float(r["A0_pct"]) for r in batch],label=s,marker=".")
        ax.set_xticks((1,2,3)); ax.axhline(0,color=".6"); ax.set_title(name)
    axes.flat[0].legend(fontsize=6); fig.supylabel("Reduction versus A0_EN (%)")
    save(fig,12,"observable_strata")
    fig,ax=plt.subplots(figsize=(10,6)); ranks=read("development_selection_comparison")
    lookup={(r["rule"],r["arm"]):int(r["rank"]) for r in ranks if r["rule"] in ("old","extended","early_block","middle_block","late_block")}
    rules=("old","extended","early_block","middle_block","late_block")
    for arm in (*arms,"IB_EN","ID_TM1"):
        ax.plot(rules,[lookup[rule,arm] for rule in rules],marker="o",label=arm)
    ax.invert_yaxis(); ax.set_ylabel("Rank at 6000 updates"); ax.legend()
    save(fig,13,"development_rank")
    fig,axes=plt.subplots(1,2,figsize=(11,4)); training=read("training")
    for ax,scope in zip(axes,("ref0","ref1")):
        lines(ax,training,(f"A0_EN_{scope}",f"AE0_EN_{scope}",*frozen["optional"]),"train_mse","step",{})
        ax.set_title(scope); ax.set_ylabel("Training MSE"); ax.set_xlabel("Update")
    save(fig,14,"training_curves")
    fig,axes=plt.subplots(1,2,figsize=(12,4)); scope=("holdout_upper","holdout_lower")
    for ax,key in zip(axes,("B_pct","A0_pct")):
        for a in ("AE0_EN","AE1_EN","ID_TM2"):
            ax.plot((*groups,*scope),[float(cells[s,"fixed",a][key]) for s in (*groups,*scope)],marker="o",label=a)
        ax.tick_params(axis="x",labelrotation=30); ax.axhline(0,color=".6"); ax.legend(); ax.set_ylabel(f"{key} (%)")
    save(fig,15,"coverage")
    fig,axes=plt.subplots(1,2,figsize=(12,5)); runtime=[r for r in read("inference_cost") if r["mode"]=="release"]
    axes[0].barh([r["arm"] for r in runtime],[float(r["ms_median"]) for r in runtime]); axes[0].set_xlabel("Interleaved release latency (ms)")
    for r in runtime:
        label=r["arm"]
        arm=label[:-5] if label.endswith("@6000") else label
        if (groups[0],"fixed",arm) in cells:
            axes[1].scatter(float(r["parameters"]),float(cells[groups[0],"fixed",arm]["mse"]),label=arm)
    axes[1].legend(fontsize=7); axes[1].set_xlabel("Parameters"); axes[1].set_ylabel("Historical physical MSE")
    save(fig,16,"accuracy_cost")


def generate(frozen):
    conclusion(frozen)
    figures(frozen)
