"""Render the human-readable decision and figures from frozen score tables."""
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research.corrector_window_study.data import read_json

from .validation import read_rows

HIST="historical_test"
FOCAL=("B","A0_MSE","AR_MSE","AE0_MSE","AE1_MSE","ID_TM2")


def read(out,name):
    return read_rows(out/f"{name}.csv")


def pct(x):
    return f"{float(x):+.3f}%" if x not in (None,"") else "—"


def describe(rows):
    if not rows:
        return "登记范围内缺少对应成对评价。"
    return "。".join(f"{r['arm']} 对 {r['control']} 为 {pct(r['effect_pct'])} "
                    f"[{pct(r['lower_pct'])}, {pct(r['upper_pct'])}]" for r in rows)+"。"


def evidence(rows):
    if not rows:
        return "数据不足"
    if all(float(r["lower_pct"])>0 for r in rows):
        return "支持"
    return "部分支持" if any(float(r["effect_pct"])>0 for r in rows) else "未支持"


def decision(out,frozen,plan):
    scores={(r["split"],r["policy"],r["arm"]):r for r in read(out,"scores")}
    rows=read(out,"contrasts")
    by=defaultdict(list)
    for r in rows:
        if (r["split"],r["policy"])==(HIST,"final"):
            by[r["comparison"]].append(r)
    choice=frozen["selection"]["final"]
    early=frozen["selection"]["selected"]
    historical=[r for typ in ("P1","P2") for r in by[typ] if r["arm"]==choice]
    pressures=[r for r in rows if r["split"].startswith("holdout_") and r["policy"]=="final" and
               r["comparison"] in ("P1","P2") and r["arm"]==choice]
    baselines=[r for r in rows if r["comparison"]=="baseline" and r["arm"]=="B" and r["control"]=="S3" and
               r["policy"]=="final" and (r["split"]==HIST or r["split"].startswith("holdout_"))]
    baseline_ok=len(baselines)==3 and all(float(r["effect_pct"])>0 for r in baselines)
    deploy=("B" if baseline_ok else "S3")
    if len(historical)==2 and evidence(historical)=="支持" and len(pressures)==4 and all(float(r["effect_pct"])>0 for r in pressures):
        deploy=choice
    proof=read_json(out/"verification.json")
    count=proof["budget"]
    donor=proof.get("donors",{}).get("main",{})
    gradients=defaultdict(list)
    for row in frozen["gradients"]:
        gradients[row["branch"]].append(row)
    ratio="，".join(f"{name} {frozen['beta']*sum(r['energy_grad'] for r in batch)/sum(r['mse_grad'] for r in batch):.3f}"
                    for name,batch in gradients.items())
    ans=["# DiPred 冻结无历史基座后的历史专属纠错","",
         f"固定步候选 **{choice}**。早停候选 **{early}**（第 {frozen['models'][early]['selected']['step']} 步）。"
         f"此前正式研究候选仍为 **ID_TM2**。默认运行建议 **{deploy}**。",
         f"新增完整头 {count['main_heads']+count['outer_heads']+count.get('explorations',0)} 个、参考训练 {count['references']} 个、"
         f"纯 MSE 前缀 {count['prefixes']} 个。主部署 S3、I0 与既有候选沿用签名档案，两个工况复用各自完整 S3。",
         f"A0 的八批训练梯度固定共同 EN 系数为 {frozen['beta']:.8g}。"
         f"主队列各结构的八批梯度范数总和比为 {ratio}。逐批数据见[梯度诊断表](gradient_diagnostics.csv)。","",
         "## 固定历史 24 窗核心矩阵","",
         "| 模型 | 物理 MSE | 相对 Native | 相对 S3 | 相对 B | 相对同损失 A0 | 相对自身 MSE | 相对旧 ID_TM2 |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    h=lambda arm:float(scores[HIST,"final",arm]["mse"])
    for arm in ("Native","S3","B","I0_MSE_500","ID_TM2",*frozen["models"]):
        score=scores[HIST,"final",arm]
        control="A0_"+arm.rsplit("_",1)[-1]
        a0=pct(100*(1-h(arm)/h(control))) if (HIST,"final",control) in scores else "—"
        ans.append(f"| {arm} | {h(arm):.8g} | {pct(score['native_pct'])} | {pct(score['s3_pct'])} | "
                   f"{pct(100*(1-h(arm)/h('B')))} | {a0} | {pct(score.get('own_pct'))} | "
                   f"{pct(100*(1-h(arm)/h('ID_TM2')))} |")
    ans.extend(["","## 工况与时间窗口","",
        "| 队列 | 固定候选相对 S3 | 固定候选相对 B | 预选历史头相对同损失 A0 |",
        "| --- | ---: | ---: | ---: |"])
    chosen_history=frozen["selection"]["history"]
    cohorts=((HIST,"历史 24"),("period","连续 96"),("period_new","较晚 48"),("period_extended","额外 168"),
             *((f"holdout_{k}",f"Re={v}") for k,v in plan["outer"].items()))
    for split,text in cohorts:
        def gain(model,base):
            a,b=(scores.get((split,"final",key)) for key in (model,base))
            return pct(100*(1-float(a["mse"])/float(b["mse"]))) if a and b else "—"
        ans.append(f"| {text} | {gain(choice,'S3')} | {gain(choice,'B')} | "
                   f"{gain(chosen_history,'A0_'+chosen_history.rsplit('_',1)[1])} |")
    leads=defaultdict(list)
    for row in read(out,"leads"):
        if (row["arm"],row["policy"])==(chosen_history,"final"):
            leads[row["split"]].append(row)
    ans.extend(["",f"{chosen_history} 固定步改善的帧数及相对 B 退步最大的帧。", "",
                "| 队列 | 优于 B | 优于同损失 A0 | 相对 B 表现最弱的帧 |",
                "| --- | ---: | ---: | ---: |"])
    for split,label in cohorts:
        batch=leads[split]
        assert len(batch)==20
        worst=min(batch,key=lambda row:float(row["B_pct"]))
        ans.append(f"| {label} | {sum(float(r['B_pct'])>0 for r in batch)}/20 | "
                   f"{sum(float(r['A0_pct'])>0 for r in batch)}/20 | {worst['lead']} ({pct(worst['B_pct'])}) |")
    risk,= [r for r in read(out,"trajectory_risks") if (r["split"],r["policy"],r["arm"])==(HIST,"final",chosen_history)]
    ans.extend(["",f"历史 24 窗中 {risk['improved_tracks']}/{risk['trajectories']} 条轨迹优于 B。"
                f"收益最大的两条占正收益的 {float(risk['top_two_share_of_positive_gain'] or 0):.1%}。"
                f"按相对 S3 的改善率，最弱工况为 Re={float(risk['worst_re']):g}，变化 {pct(risk['worst_re_s3_pct'])}。"
                "各历史时段来自同一批轨迹，按各队列独立报告。"])
    eligible=[r for r in read(out,"history_pairing_interactions") if
              (r["split"],r["policy"],r["scope"])==(HIST,"final","eligible")]
    sensitivity="。".join(f"{r['arm']} 可置换 {r['windows']} 窗、交互 {float(r['interaction']):+.3g} "
                         f"[{float(r['lower']):+.3g}, {float(r['upper']):+.3g}]" for r in eligible)+"。"
    gh=[r for r in read(out,"history_gain_decomposition") if
        (r["split"],r["policy"],r["scope"],r["dimension"])==(HIST,"final","overall","window")]
    extra="。".join(f"{r['arm']} 的 C_H {float(r['C_H']):+.3g}、U_H {float(r['U_H']):.3g}、"
                   f"G_H {float(r['G_H']):+.3g}" for r in gh if r["arm"] in (choice,chosen_history,frozen["selection"]["anchor"]))+"。"
    dist=read(out,"reference_distribution")
    rms={label:mean(float(r["mse"]) for r in dist if (r["source"],r["field"],r["axis"])==(label,"E1","lead"))**.5
         for label in ("train_nested_oof","train_full_descriptive","development")}
    en=[]
    en_joint=[]
    for m in ("AR","AE0","AE1","AE0_anchor","AE1_anchor"):
        records={r["arm"]:r for r in gh if r["arm"].startswith(m+"_")}
        if m+"_MSE" in records and m+"_EN" in records:
            a,b=records[m+"_MSE"],records[m+"_EN"]
            a_base,b_base=(scores[HIST,"final",m+"_"+loss] for loss in ("MSE","EN"))
            en_joint.append(float(b_base['U_delta'])<float(a_base['U_delta']) and
                            float(b_base['G_delta'])>float(a_base['G_delta']))
            en.append(f"{m} 的 U_B {float(a_base['U_delta']):.3g} → {float(b_base['U_delta']):.3g}，"
                      f"G_B {float(a_base['G_delta']):+.3g} → {float(b_base['G_delta']):+.3g}，"
                      f"U_H {float(a['U_H']):.3g} → {float(b['U_H']):.3g}，G_H {float(a['G_H']):+.3g} → {float(b['G_H']):+.3g}")
    en_summary="数据不足" if not en_joint else "支持" if all(en_joint) else "部分支持" if any(en_joint) else "未支持"
    questions=[
        ("历史增益是否超出额外无历史头",evidence(historical),describe(historical)+extra),
        ("R、E0、E1 的证据",evidence(by["P4"]+by["P3"]),describe(by["P4"]+by["P3"])),
        ("同阶段剩余误差",evidence(by["P3"]),describe(by["P3"])+"E1 由已有物理场和冻结基座确定，比较反映表示与目标匹配。"),
        ("正确样本对应关系",evidence(by["P5"]),describe(by["P5"])+sensitivity+
         (f"主队列有 {donor['moved']}/{donor['assignments']} 次实际换配，{donor['unmatched']} 个无合法供体的训练窗保留原历史。"
          if donor else "")),
        ("冻结 I0 与缺失历史","支持","缺缓存时完整预测精确等于 B，版本错误或窗口不匹配的缓存被拒绝。"),
        ("零历史锚定的精度和运行价值",evidence(by["P6"]),describe(by["P6"])+"零历史两次计算逐位相消，验证了缺失状态的结构保障。热缓存使用两次小头调用。"),
        ("EN 和历史修正能量",en_summary,
         f"历史 24 窗有 {sum(en_joint)}/{len(en_joint)} 组同时降低相对 B 的修正能量并提高净收益。"
         "以下箭头从 MSE 指向 EN。下标 B 表示冻结基座，下标 H 表示同损失 A0。"+"。".join(en)+"。"),
        ("分层参考是否改变此前判断","部分支持",
         f"嵌套训练折外 E1 RMS {rms['train_nested_oof']:.6g}，完整链在曾用于训练的同一批窗口上为 {rms['train_full_descriptive']:.6g}，"
         f"完整链开发 RMS {rms['development']:.6g}。折内训练规模和参考配置均可能影响迁移。"),
        ("是否值得增加端到端成本",evidence(historical),
         f"当前运行建议 {deploy}。热缓存、直接回退、旧窗重算的同硬件结果见成本表。"),
        ("是否继续叠加纠错阶段","未支持","本轮数据只辨识一个新阶段，历史、工况和成本的证据不足以支持继续递归叠加。"),
        ("机制证据及混杂","部分支持","同时检查同损失 A0、正确配对、零锚定和轨迹区间。"
         "A0 与历史头各自训练，G_H 衡量两者的预测差异。输入扰动只反映敏感性。"
         f"独立确认轨迹为 {len(proof['independent']['verified'])} 条。两个工况曾用于研究，冻结主干接触身份、单训练种子和共同历史轨迹限制外推。"),
        ("运行与研究候选","支持",f"运行建议 {deploy}。主队列预选历史研究候选为 {chosen_history}，总体固定步候选为 {choice}。")]
    for index,(title,level,detail) in enumerate(questions,1):
        ans.extend(["",f"## {index}. {title}","",f"**{level}。** {detail}"])
    if frozen.get("exploratory"):
        matching=proof["donors"]["matched_exploration"]
        ans.extend(["","## 可观测状态匹配的探索对照", "",
            f"供体状态的平均标准化距离平方从 {matching['main_distance']:.3g} 降至 {matching['matched_distance']:.3g}。"
            "使用同一标准 MSE 任务和固定评价队列。开发集证据只用于决定是否补做此对照。历史窗成对结果为 "+
            describe(by["exploratory_matching"])])
    elif (out/"exploration_decision.json").is_file():
        choice=read_json(out/"exploration_decision.json")
        why=("候选供体没有降低观测状态距离。" if choice["do_fit"] else "开发集对照未达到登记的一致改进门槛。")
        ans.extend(["","## 可观测状态匹配的探索对照","",why])
    cost=read(out,"inference_cost")
    ans.extend(["","## 发布成本",""])
    if cost:
        setup=cost[0]
        ans.append(f"在 {setup['hardware']} 上预热 {setup['warmup']} 次，测量 {setup['repeat']} 次同步的端到端发布。"
                   "峰值增量以预热后的 GPU 已分配内存为基准，缓存大小按张量字节计。"
                   "成本表也记录含评估程序常驻数据的进程峰值。")
    ans.extend(["", "| 模型 | 路径 | 中位延迟（毫秒） | 新头调用 | 总参数 | 本轮训练参数 | 峰值增量（MiB） | 缓存字节 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for r in cost:
        ans.append(f"| {r['arm']} | {r['mode']} | {float(r['ms_median']):.2f} | {r['head_calls']} | "
                   f"{int(r['parameters']):,} | {int(r['trained_head_parameters']):,} | "
                   f"{int(r['extra_peak_bytes'])/2**20:.2f} | {int(r['cache_bytes']):,} |")
    ans.extend(["", "## 复现", "",
        "从本报告随附的检查点复评时，加载仓库环境后执行 `run all`。"
        "从头重建时，使用保有前序研究档案的独立工作区，在本研究输出目录仅放入预登记的 `PROTOCOL.md`，再依次执行以下命令。"
        "数据目录可通过各阶段的 `--raw` 参数指定，须保有登记窗口及其原始轨迹身份。", "",
        "```bash", "source env.sh", 'export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"',
        "python -u -m research.corrector_anchored_history.run register",
        "python -u -m research.corrector_anchored_history.run s3",
        "python -u -m research.corrector_anchored_history.run core",
        "python -u -m research.corrector_anchored_history.run pressure_s3",
        "python -u -m research.corrector_anchored_history.run all", "```"])
    ans.extend(["","[完整评分](scores.csv) · [20 帧结果](leads.csv) · [主要成对比较](contrasts.csv) · "
                "[训练×评价交互](history_pairing_interactions.csv) · [历史净收益](history_gain_decomposition.csv) · "
                "[发布成本](inference_cost.csv) · [图表](../../.User/corrector_anchored_history) · [复现](PROTOCOL.md)"])
    (out/"DECISION_REPORT.md").write_text("\n".join(ans)+"\n",encoding="utf-8")


def figures_from_results(out,folder,frozen,plan):
    folder.mkdir(parents=True,exist_ok=True)
    def save(f,n):
        f.tight_layout()
        f.savefig(folder/f"{n}.png",dpi=160,bbox_inches="tight")
        plt.close(f)
    scores={(r["split"],r["policy"],r["arm"]):float(r["mse"]) for r in read(out,"scores")}
    leads={(r["split"],r["policy"],r["arm"],int(r["lead"])):float(r["mse"]) for r in read(out,"leads")}
    h=lambda m:scores[HIST,"final",m]
    fig,ax=plt.subplots(figsize=(9,4))
    ax.bar(FOCAL,[100*(1-h(n)/h("S3")) for n in FOCAL])
    ax.set_ylabel("MSE reduction versus S3 (%)")
    save(fig,"01_core_matrix")
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    preferred=frozen["selection"]["history"]
    for ax,against_b in zip(axes,(True,False)):
        for arm in (*FOCAL[1:],preferred):
            baseline="B" if against_b else "A0_EN" if arm.endswith("_EN") else "A0_MSE"
            vals=[100*(1-leads[HIST,"final",arm,i]/leads[HIST,"final",baseline,i]) for i in range(1,21)]
            ax.plot(range(1,21),vals,label=arm)
        ax.set_xlabel("Lead"); ax.set_ylabel(f"MSE reduction vs {'B' if against_b else 'A0'} (%)"); ax.legend(fontsize=7)
    save(fig,"02_full_leads")
    matching=read(out,"stage_matching")
    limit=max(abs(float(r["pearson"])) for r in matching) or 1
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    for c,row in zip(("u","v"),axes):
        for ax,kind in zip(row,("R","E0","E1")):
            mat=np.full((20,20),np.nan)
            for r in matching:
                if (r["channel"],r["history"])==(c,kind):
                    mat[int(r["source_lead"])-1,int(r["lead"])-1]=float(r["pearson"])
            assert np.isfinite(mat).all()
            im=ax.imshow(mat,vmin=-limit,vmax=limit,cmap="RdBu_r",origin="lower",extent=(.5,20.5,.5,20.5))
            ax.set_title(f"{c} {kind}"); ax.set_xlabel("Target lead"); ax.set_ylabel("History lead")
    fig.colorbar(im,ax=axes.ravel().tolist(),label="Pearson correlation",shrink=.9)
    fig.savefig(folder/"03_stage_matching.png",dpi=160,bbox_inches="tight")
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,7))
    cells=[r for r in read(out,"history_pairing_interactions") if
           (r["split"],r["policy"],r["scope"])==(HIST,"final","all")]
    assert len(cells)==4
    for ax,r in zip(axes.flat,cells):
        ax.plot(("Correct","Wrong"),[float(r[k]) for k in ("correct_correct","correct_wrong")],marker="o",label="Correct train")
        ax.plot(("Correct","Wrong"),[float(r[k]) for k in ("wrong_correct","wrong_wrong")],marker="o",label="Wrong train")
        ax.set_title(r["arm"]); ax.set_ylabel("Physical MSE"); ax.legend(fontsize=7)
    save(fig,"04_pairing_interaction")
    fig,ax=plt.subplots(figsize=(10,4))
    names=[m for m in frozen["models"] if "_anchor" in m]
    x=np.arange(len(names))
    ax.bar(x-.2,[100*(1-h(m)/h("B")) for m in names],.4,label="Anchored")
    ax.bar(x+.2,[100*(1-h(m.replace("_anchor",""))/h("B")) for m in names],.4,label="Ordinary")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.legend(); ax.set_ylabel("MSE reduction versus B (%)")
    save(fig,"05_zero_anchor")
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    total={(r["split"],r["policy"],r["arm"]):r for r in read(out,"scores")}
    hist={r["arm"]:r for r in read(out,"history_gain_decomposition") if
          (r["split"],r["policy"],r["scope"],r["dimension"])==(HIST,"final","overall","window")}
    selected=("AR_MSE","AE0_MSE","AE1_MSE","AE1_EN")
    for ax,name,keys,data in ((axes[0],"B",("C_delta","U_delta","G_delta"),{m:total[HIST,"final",m] for m in selected}),
                             (axes[1],"A0",("C_H","U_H","G_H"),hist)):
        x=np.arange(len(selected))
        for j,(k,sg,l) in enumerate(zip(keys,(2,-1,1),("2 C","−U","G"))):
            ax.bar(x+(j-1)*.25,[sg*float(data[m][k]) for m in selected],.25,label=l)
        ax.set_xticks(x); ax.set_xticklabels(selected,rotation=18); ax.set_title(f"Relative to {name}"); ax.legend()
    save(fig,"06_energy_decomposition")
    fig,axes=plt.subplots(1,4,figsize=(16,4))
    arm=frozen["selection"]["history"]
    ax=axes[0]
    positions=np.arange(len(plan["outer"]))
    cohorts=[f"holdout_{scope}" for scope in plan["outer"]]
    own="A0_"+arm.rsplit("_",1)[1]
    for j,control in enumerate(("B",own)):
        ax.bar(positions+(j-.5)*.35,[100*(1-scores[split,"final",arm]/scores[split,"final",control])
                                       for split in cohorts],.35,label=f"vs {control}")
    ax.set_xticks(positions); ax.set_xticklabels([f"Re {v}" for v in plan["outer"].values()])
    ax.axhline(0,color=".65"); ax.set_ylabel("Physical MSE reduction (%)"); ax.legend(fontsize=7)
    for ax,table_name,label in zip(axes[1:],("regimes","trajectories","channels"),("re","trajectory","channel")):
        selected_rows=[r for r in read(out,table_name) if (r["split"],r["policy"],r["arm"])==(HIST,"final",arm)]
        ax.bar(range(len(selected_rows)),[float(r["s3_pct"]) for r in selected_rows])
        ax.set_xticks(range(len(selected_rows))); ax.set_xticklabels([r[label] for r in selected_rows],rotation=60,fontsize=7)
        ax.set_title(label)
    save(fig,"07_coverage")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    distribution=read(out,"reference_distribution")
    for ax,axis in zip(axes,("lead","mode")):
        for source in ("train_nested_oof","train_full_descriptive","development"):
            for field in ("E1","I0"):
                items=[r for r in distribution if (r["axis"],r["source"],r["field"],r["channel"])==(axis,source,field,"u")]
                ax.plot([int(r["position"]) for r in items],[float(r["mse"]) for r in items],label=f"{source} {field}")
        ax.set_yscale("log"); ax.set_xlabel(axis); ax.legend(fontsize=6)
    save(fig,"08_reference_distribution")
    fig,ax=plt.subplots(figsize=(11,4))
    comparable=("A0_MSE","A0_EN","AE0_MSE","AE0_EN","AE1_MSE","AE1_EN")
    x=np.arange(len(comparable))
    for j,policy in enumerate(("final","selected")):
        ax.bar(x+(j-.5)*.35,[100*(1-scores[HIST,policy,m]/h("B")) for m in comparable],.35,label=policy)
    ax.set_xticks(x); ax.set_xticklabels(comparable); ax.legend(); ax.set_ylabel("MSE reduction versus B (%)")
    save(fig,"09_stopping")
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    cost=read(out,"inference_cost")
    names=[r["arm"]+"/"+r["mode"] for r in cost]
    axes[0].barh(names,[float(r["ms_median"]) for r in cost]); axes[0].set_xlabel("End-to-end latency (ms)")
    axes[1].barh(names,[float(r["mse"]) for r in cost]); axes[1].set_xlabel("Fixed-case physical MSE")
    save(fig,"10_release_cost")
    data=read(out,"fixed_fields")
    names=list(dict.fromkeys(r["field"] for r in data))
    fig,axes=plt.subplots(2,len(names),figsize=(5+len(names)*2.2,5))
    limit=max(abs(float(r["value"])) for r in data)
    for channel,row in zip(("u","v"),axes):
        for ax,name in zip(row,names):
            m=np.full((32,64),np.nan)
            for r in data:
                if (r["field"],r["channel"])==(name,channel):
                    m[int(r["y"]),int(r["x"])]=float(r["value"])
            assert np.isfinite(m).all()
            im=ax.imshow(m,vmin=-limit,vmax=limit,cmap="RdBu_r")
            ax.set_title(f"{channel} {name}"); ax.set_axis_off()
    fig.colorbar(im,ax=axes.ravel().tolist(),label="Physical residual",shrink=.8)
    fig.savefig(folder/"11_fixed_fields.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


def report(out,folder,frozen,plan):
    decision(out,frozen,plan)
    figures_from_results(out,folder,frozen,plan)
