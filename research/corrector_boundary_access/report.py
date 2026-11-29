"""Render the fixed decision report and figures from audited physical metrics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research.corrector_window_study.data import read_json

from .protocol import FIGURES, OBJECTIVES, OUT, STRUCTURES, TERMS
from .release import SCOPES, read

DEV="development_extended"
COMPARE=("development_extended","historical_test","period","period_new","period_extended",
         "historical_unique","holdout_upper","holdout_lower")
FOUR=("MAG","DIR","VEL","ACC")


def index(rows,*columns):
    return {tuple(r[c] for c in columns):r for r in rows}


def percent(a,b):
    return 100*(1-float(a["mse"])/float(b["mse"]))


def evidence(contrasts,arm,ref,scope=DEV):
    item=contrasts.get((scope,"fixed",arm,ref))
    if not item:
        return "数据不足"
    value,low,high=(float(item[k]) for k in ("pct","lower_pct","upper_pct"))
    state="支持改善" if low>0 else "未支持改善" if high<0 else "数据不足"
    return f"{state}，MSE 下降 {value:+.3f}%（95% 区间 {low:+.3f}% 至 {high:+.3f}%）"


def write_report(frozen):
    choices=frozen["selections"]
    fixed,early,pressure=(choices[k] for k in ("extended","early_checkpoint","pressure"))
    chosen=fixed["arm"]
    score=index(read("scores"),"split","policy","arm")
    lead=index(read("leads"),"split","policy","arm","lead")
    contrast=index(read("contrasts"),"split","policy","arm","control")
    measure=lambda arm,scope=DEV,policy="fixed":score[scope,policy,arm]
    compare=lambda arm,ref:evidence(contrast,arm,ref)
    cal=read_json(OUT/"boundary_calibration.json")["terms"]
    counts=frozen["training_count"]
    lines=["# DiPred 历史末端可达性与预测重启边界", "",
           f"扩展开发 492 窗、12 轨迹等权，固定第 6000 步选定 `{chosen}`"
           f"（物理 MSE {fixed['mse']:.9g}）。允许早停选定 `{early['arm']}` 第 {early['step']} 步"
           f"（{early['mse']:.9g}）。工况采用事先预定规则选出的 `{pressure['arm']}` 第 6000 步。",
           f"共新增 {counts['new_main']+counts['new_pressure']} 个完整配置，"
           f"复用 {counts['reused_main']+counts['reused_pressure']} 个配置，"
           f"额外短前缀 {counts['additional_prefixes']} 个，完整失败拟合 {counts['failed_fits']} 个。"
           "共享前缀按已保存的模型、AdamW、调度器、随机数和批序状态接续。", "",
           "## 1. 末端信息实际可达吗", "",
           "支持。原分支的三层时间卷积实际覆盖每个输出的相对索引 ±3。"
           "端点分支继续逐帧读取完整历史，另用两个原空槽读取末帧与末两帧差值。"
           "训练第 1000、6000 步的非零检查点在同一个真实案例上均显示来自历史第 19、20 帧的"
           "首两输出梯度与同步重算后的扰动响应；原分支对应响应为 0。"
           "旧 Last 替换相对时间排列，Reverse 反转历史排列，Lag 学习物理滞后映射。"
           "本轮是在保留逐帧历史的同时增加两个确定性读取通路。", "",
           "## 2. 可达性本身能改善预测吗", "",
           f"同为 MSE 的端点与局部比较为 {compare('R-endpoint_MSE','R-local_MSE')}。"
           "下表的结构差同时固定目标、训练窗口、采样顺序、种子和更新次数。", "",
           "| 目标 | R-local MSE | R-endpoint MSE | 端点降幅 |","|---|---:|---:|---:|"]
    for objective in OBJECTIVES:
        local,endpoint=(measure(f"{b}_{objective}") for b in STRUCTURES)
        lines.append(f"| {objective} | {float(local['mse']):.8g} | {float(endpoint['mse']):.8g} | {percent(endpoint,local):+.3f}% |")
    result=percent(measure(pressure["arm"]),measure("R-endpoint_J4"))
    pressure_status=("达到开发集上优于端点 J4 的条件。" if result>0 else
                     "该配置在开发集上未优于端点 J4，工况结果用于机制验证。")
    lines.extend(["",f"工况所用边界配置相对端点 J4 的开发整窗 MSE 下降 {result:+.3f}%。{pressure_status}",
                  "","## 3. 原边界失败能由强度解释吗","",
                  "整个窗口 MSE 给首帧的权重是 1/20。一阶边界权重 1/19，"
                  "二阶边界权重 1/18，第二个边界项含首帧系数 −2 和首两帧交叉项。"
                  "可自由拟合时，一阶边界最优首帧等于真残差和历史末帧按 1/20 与 1/19 加权。"
                  "含二阶时按 2×2 正规方程求解，偏移代价见 boundary_bias.csv。",""])
    for key,r in cal.items():
        lines.append(f"- {key} 的未缩放首两帧梯度比为 {r['legacy_ratio']:.4g}，"
                     f"mu 为 {r['mu']:.8g}，校准后为 {r['calibrated_ratio']:.4g}。")
    for b in STRUCTURES:
        lines.append(f"- {b} 的弱一阶相对 legacy 为 {compare(b+'_weak-RV',b+'_legacy')}；"
                     f"弱二阶相对 legacy 为 {compare(b+'_weak-RA',b+'_legacy')}。")
    lines.extend(["","弱化同时改动了边界项组合。强度单独变化的 0.5 倍与 2 倍对照尚未执行。","",
                  "## 4. 信息可达后残差连续先验如何","",
                  f"端点 legacy 相对端点 J4 为 {compare('R-endpoint_legacy','R-endpoint_J4')}。"
                  "真实残差跳变等于观测流场跳变减去重启后的 Native 跳变。"
                  "两者各自的 RMS、相关系数和乘积期望随边界阶数列于 boundary_statistics.csv。"
                  "边界臂第 2000、4000、6000 步的有效输出与参数梯度比例及冲突见 fitted_gradient_diagnostics.csv。"
                  "结构与边界的交互基于同轨迹物理 MSE 降量之差，见 interactions.csv。","",
                  "## 5. FLOW-A 更适合重启边界吗",""])
    for b in STRUCTURES:
        lines.append(f"- {b} 的 FLOW-A 相对弱残差二阶为 {compare(b+'_FLOW-A',b+'_weak-RA')}；"
                     f"相对同结构 J4 为 {compare(b+'_FLOW-A',b+'_J4')}。")
    lines.extend(["","FLOW-A 约束最终预测速度场的离散二阶差分。"
                  "两个残差二阶项加相应的 Native 差分后恰好给出该目标。"
                  "这是在快速流动下也需实测的有限变化先验。","",
                  "## 6. FLOW-A 的收益需要历史真实残差吗","",
                  f"无历史 FLOW-A 相对无历史 J4 为 {compare('CR0_FLOW-A','CR0_J4')}。"
                  f"端点 FLOW-A 相对无历史 FLOW-A 为 {compare('R-endpoint_FLOW-A','CR0_FLOW-A')}。"
                  "历史残差锚点从流场边界损失的化简式中消去。"
                  "历史输入干预覆盖正确、反转、末帧屏蔽、末两帧屏蔽和有合法供体时的同 Re 异轨错配。"
                  "输入变化后统一重算派生通道，供体覆盖由 verification.json 给出。","",
                  "## 7. MAG 与 DIR 在端点结构上有价值吗","",
                  "| 原约束 | 单项相对端点 MSE | 删除相对端点 J4 |","|---|---|---|"])
    for label,t in zip(FOUR,TERMS):
        lines.append(f"| {label} | {compare('R-endpoint_only-'+t,'R-endpoint_MSE')} | "
                     f"{compare('R-endpoint_drop-'+t,'R-endpoint_J4')} |")
    lines.extend(["","删除列按删除模型为试验组计算，正值表示删除有利。"
                  "MAG 对全部八邻域无向边，DIR 使用真残差阈值 0.05 和范数下限 0.01。","",
                  "## 8. VEL、ACC 与边界项是否互补","",
                  "上表提供 VEL 和 ACC 在无额外边界项时的单项和逐项移除。"
                  "额外边界项和完整 J4 的对比给出组合效果。逐项移除未在最终含边界模型上执行，"
                  "所以单独互补性尚未执行验证。","",
                  "## 9. 首两帧与后续预测如何变化","",
                  "| Lead | 扩展开发 MSE | 较晚 48 窗 MSE | 扩展开发 Native 降幅 |",
                  "|---:|---:|---:|---:|"])
    for k in range(1,21):
        d=lead[DEV,"fixed",chosen,str(k)]
        h=lead["period_new","fixed",chosen,str(k)]
        lines.append(f"| {k} | {float(d['mse']):.8g} | {float(h['mse']):.8g} | {float(d['native_pct']):+.3f}% |")
    lines.extend(["","| 队列 | Lead 1–2 较 Native | Lead 3–20 较 Native | Lead 1–20 较 Native |",
                  "|---|---:|---:|---:|"])
    for split in (DEV,"period_new","historical_unique"):
        effects=[]
        for lower,upper in ((1,2),(3,20),(1,20)):
            rows=[lead[split,"fixed",chosen,str(k)] for k in range(lower,upper+1)]
            effects.append(100*(1-sum(float(r["mse"]) for r in rows)/sum(float(r["native_mse"]) for r in rows)))
        lines.append(f"| {split} | {effects[0]:+.3f}% | {effects[1]:+.3f}% | {effects[2]:+.3f}% |")
    lines.extend(["","逐帧及整窗的 C、U、G、方向和幅度见 leads.csv 与 scores.csv。"
                  "逐窗口和逐轨迹正收益覆盖见 positive_gain_coverage.csv，配对轨迹区间见 contrasts.csv。","",
                  "## 10. 单阶段方案与旧参照","",
                  "| 队列 | 模型 | 整窗 MSE | 较 Native | 较 S3 | 较自身 MSE | 较 B_old |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for split in COMPARE:
        arm=pressure["arm"] if split.startswith("holdout_") else chosen
        cell=measure(arm,split)
        same=score.get((split,"fixed",arm.split("_",1)[0]+"_MSE"))
        own=f"{percent(cell,same):+.3f}%" if same else "数据不足"
        vals=[percent(cell,measure(k,split)) for k in ("Native","S3","B_old")]
        lines.append(f"| {split} ({SCOPES[split]}) | {arm} | {float(cell['mse']):.8g} | "
                     f"{vals[0]:+.3f}% | {vals[1]:+.3f}% | {own} | {vals[2]:+.3f}% |")
    lines.extend(["","两个工况的完整预登记配对采用第 6000 步。","",
                  "| 模型 | Re 25482 物理 MSE | Re 8863 物理 MSE |",
                  "|---|---:|---:|"])
    for arm in ("R-local_MSE","R-local_J4","R-endpoint_MSE","R-endpoint_J4",pressure["arm"]):
        upper,lower=(float(measure(arm,split)["mse"]) for split in ("holdout_upper","holdout_lower"))
        lines.append(f"| {arm} | {upper:.8g} | {lower:.8g} |")
    lines.extend(["","其他冻结强参照包括 IB_EN、ID_TM2、AE0_EN 与旧 CR-RP，具体覆盖见 scores.csv。"
                  "inference_cost.csv 对同一真实案例以单窗批量、FP32、交错重复计时，并区分冷重算和缓存发布。","",
                  "## 11. 哪些假设获得支持","",
                  "可达性审计与边界代数关系得到支持。精度假设依照上述同轨迹效果和区间评价。"
                  "区间跨零时记为数据不足。自举 10000 次，单位为轨迹，固定 seed42。"
                  "多项区间无多重比较校正；历史 24、96、48、168 与去重 264 窗已用于历次研究。"
                  "本地清点未发现独立确认轨迹。工况试验隔离 Corrector，冻结主干见过这些工况。","",
                  "## 12. 下一步与复现",""])
    chosen_branch=chosen.split("_",1)[0]
    if chosen.endswith(("_legacy","_weak-RV","_weak-RA","_FLOW-A")):
        decision=f"保留 `{chosen}` 作为开发侧候选。下一步先在独立轨迹复核边界收益，再验证具体原约束必要性。"
    elif chosen_branch=="R-endpoint":
        decision=f"继续复核 `{chosen}` 的末端传导，用当前数据停止将额外边界项作为默认方案。"
    else:
        decision=f"以 `{chosen}` 作为本轮开发选择，停止扩大当前边界网格。下一步优先复核真实末端信息的独立预测价值。"
    prefix_note=("早停最优点仍在 MSE 前缀，记录为 MSE 前缀表现。" if early.get("mse_prefix") else
                 "早停选择和每个模型的独立选步记录在 selections.json。")
    lines.extend([decision,"",prefix_note,"",
                  "可选训练及开发依据见 exploration_log.md。所有训练、检查点与实际系数冻结后，才统一运行历史评价。"
                  "输入是已观测窗口、单路径 Native 和合法过去残差，发布做一次加法。"
                  "单路径依次执行 99、66、33、0；缓存未命中时合法重算上一窗口。","",
                  "复现时在 Corrector 根目录激活环境并运行：","",
                  "```bash","source env.sh",'export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps" OMP_NUM_THREADS=2',
                  "python -m research.corrector_boundary_access.run all",
                  "python -m research.corrector_boundary_access.run audit","```","",
                  "数据身份见 data_roles.json 与 boundary_chronology.json。"
                  "FROZEN.json 绑定来源和检查点，artifact_audit.json 绑定评分、图与所有结果文件。",""])
    (OUT/"DECISION_REPORT.md").write_text("\n".join(lines),encoding="utf-8")


def draw_figures(frozen):
    FIGURES.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    files=[]
    def save(fig,name):
        path=FIGURES/f"{len(files)+1:02d}_{name}.png"
        fig.savefig(path,dpi=160)
        plt.close(fig)
        files.append(path)

    reach=read("reachability")
    mat=index(reach,"branch","step","target_lead","history_lead")
    fig,axes=plt.subplots(2,2,figsize=(9,8),layout="constrained")
    maximum=np.log10(max(float(r["gradient_rms"]) for r in reach))
    for i,branch in enumerate(STRUCTURES):
        for j,step in enumerate(("1000","6000")):
            z=np.array([[float(mat[branch,step,str(t),str(h)]["gradient_rms"])
                         for h in range(1,21)] for t in range(1,21)])
            image=axes[i,j].imshow(np.ma.masked_less_equal(np.log10(np.maximum(z,1e-30)),maximum-7),
                                   vmin=maximum-7,vmax=maximum,extent=[.5,20.5,20.5,.5])
            axes[i,j].set(title=f"{branch}, step {step}",xlabel="History frame",ylabel="Output lead")
    fig.colorbar(image,ax=axes,label="log10 projected gradient RMS")
    save(fig,"input_dependence")

    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    labels=["19 → 1","20 → 1","19 → 2","20 → 2"]
    for ax,step in zip(axes,("1000","6000")):
        for j,b in enumerate(STRUCTURES):
            rows=[float(mat[b,step,str(t),str(h)]["delta_rms"]) for t in (1,2) for h in (19,20)]
            ax.bar(np.arange(4)+(.18 if j else -.18),rows,.36,label=b)
        ax.set(xticks=range(4),xticklabels=labels,ylabel="Output change, physical RMS",title=f"Step {step}")
        ax.legend()
    save(fig,"endpoint_perturbation")

    stat=index(read("boundary_statistics"),"scope","term")
    labels=("first","acc1","acc2")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,scope in zip(axes,("train",DEV)):
        for j,(key,name) in enumerate(zip(("flow_rms","native_rms","residual_rms"),("Observed","Native","Residual"))):
            ax.bar(np.arange(3)+(j-1)*.23,[float(stat[scope,t][key]) for t in labels],.23,label=name)
        ax.set(xticks=range(3),xticklabels=labels,title=scope,ylabel="Physical RMS")
        ax.legend()
    save(fig,"boundary_statistics")

    bias=index(read("boundary_bias"),"scope","objective","lead")
    objectives=("legacy-RV","legacy-RA","legacy-RVA","weak-RV","weak-RA","FLOW-A")
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    for ax,scope in zip(axes,("train",DEV)):
        for j,lead in enumerate(("1","2")):
            ax.bar(np.arange(len(objectives))+(.18 if j else -.18),
                   [float(bias[scope,t,lead]["shift_rms"]) for t in objectives],.36,label=f"Lead {lead}")
        ax.set(xticks=range(len(objectives)),xticklabels=objectives,title=scope,ylabel="Analytic shift RMS")
        ax.tick_params(axis="x",rotation=25)
        ax.legend()
    save(fig,"objective_pull")

    scores=index(read("scores"),"split","policy","arm")
    leads=index(read("leads"),"split","policy","arm","lead")
    def score(name,scope=DEV):
        return scores[scope,"fixed",name]
    def nums(name,metric,scope=DEV):
        return np.array([float(leads[scope,"fixed",name,str(i)][metric]) for i in range(1,21)])
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,scope in zip(axes,(DEV,"historical_unique")):
        for j,b in enumerate(STRUCTURES):
            ax.bar(np.arange(len(OBJECTIVES))+(.19 if j else -.19),
                   [float(score(f"{b}_{t}",scope)["mse"]) for t in OBJECTIVES],.38,label=b)
        ax.set(xticks=range(len(OBJECTIVES)),xticklabels=OBJECTIVES,title=scope,ylabel="Physical MSE")
        ax.tick_params(axis="x",rotation=25)
        ax.legend()
    save(fig,"structure_boundary_matrix")

    effects=index(read("loss_ablation"),"split","policy","arm")
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for ax,kind in zip(axes,("only","drop")):
        rows=[effects[DEV,"fixed","R-endpoint_"+kind+"-"+t] for t in TERMS]
        y=np.array([float(r["pct"]) for r in rows])
        errors=np.maximum(0,np.array([y-[float(r["lower_pct"]) for r in rows],
                                      [float(r["upper_pct"]) for r in rows]-y]))
        ax.errorbar(range(4),y,yerr=errors,fmt="o",capsize=4)
        ax.axhline(0,color="0.6",linewidth=1)
        ax.set(xticks=range(4),xticklabels=FOUR,title="Single vs MSE" if kind=="only" else "Removal vs J4",
               ylabel="MSE reduction (%)")
    save(fig,"original_loss_ablations")

    chosen=frozen["selections"]["extended"]["arm"]
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax,metric in zip(axes.flat,("native_pct","C","U","G")):
        for name in dict.fromkeys(("S3","B_old","R-local_MSE","R-endpoint_MSE",chosen)):
            ax.plot(range(1,21),nums(name,metric),label=name)
        ax.axhline(0,color="0.6",linewidth=.7)
        ax.set(xlim=(1,20),xlabel="Lead",ylabel="Native MSE reduction (%)" if metric=="native_pct" else metric)
    axes[0,0].legend(fontsize=7)
    save(fig,"lead_gain_decomposition")

    fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    colors=dict(zip(OBJECTIVES,plt.get_cmap("tab10").colors))
    for ax,scope in zip(axes,(DEV,"period_new")):
        for j,b in enumerate(STRUCTURES):
            ref=f"{b}_MSE"
            for method in OBJECTIVES:
                name=f"{b}_{method}"
                x=percent(score(name,scope),score(ref,scope))
                y=100*(1-nums(name,"mse",scope)[:2].mean()/nums(ref,"mse",scope)[:2].mean())
                ax.scatter(x,y,c=[colors[method]],marker=("o","^")[j],label=method if j==0 else None)
        ax.axhline(0,color="0.7",linewidth=.8)
        ax.axvline(0,color="0.7",linewidth=.8)
        ax.set(xlabel="20-lead MSE reduction vs own MSE (%)",ylabel="First-two MSE reduction (%)",title=scope)
        ax.legend(fontsize=7)
    save(fig,"early_whole_tradeoff")

    field=read("fixed_fields")
    names=list(dict.fromkeys(r["field"] for r in field))
    values=index(field,"field","channel","iy","ix")
    ny=1+max(int(r["iy"]) for r in field)
    nx=1+max(int(r["ix"]) for r in field)
    fig,axes=plt.subplots(2,len(names),figsize=(max(11,len(names)*1.85),4.5),layout="constrained")
    lim=max(abs(float(r["value"])) for r in field)
    for i,channel in enumerate(("u","v")):
        for j,name in enumerate(names):
            data=np.array([[float(values[name,channel,str(y),str(x)]["value"]) for x in range(nx)] for y in range(ny)])
            image=axes[i,j].imshow(data,vmin=-lim,vmax=lim,cmap="RdBu_r",origin="lower")
            axes[i,j].set(xticks=(),yticks=(),title=name.replace("_","\n") if i==0 else "")
        axes[i,0].set_ylabel(channel)
    fig.colorbar(image,ax=axes,label="Physical velocity units",shrink=.75)
    save(fig,"fixed_flow_and_residual_fields")

    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    times=COMPARE[1:-2]
    for name in dict.fromkeys(("S3","B_old","R-local_MSE","R-endpoint_MSE",chosen)):
        axes[0].plot(range(len(times)),[float(score(name,s)["native_pct"]) for s in times],"o-",label=name)
    axes[0].set(xticks=range(len(times)),xticklabels=("24","96","late 48","168","unique 264"),
                xlabel="Historical windows",ylabel="Native MSE reduction (%)")
    axes[0].legend(fontsize=7)
    tracks=read("trajectories")
    pressure=frozen["selections"]["pressure"]["arm"]
    for j,scope in enumerate(("holdout_upper","holdout_lower")):
        rows=[r for r in tracks if (r["split"],r["policy"],r["arm"])==(scope,"fixed",pressure)]
        axes[1].scatter(np.arange(len(rows))+j*.15,[float(r["native_pct"]) for r in rows],
                        label=f"{scope}, {len(rows)} tracks")
    axes[1].axhline(0,color="0.6",linewidth=.8)
    axes[1].set(xlabel="Trajectory index in regime",ylabel="Native MSE reduction (%)",title=pressure)
    axes[1].legend(fontsize=7)
    save(fig,"time_regime_coverage")

    grad=read("gradient_diagnostics")
    train=read("training")
    cal=read_json(OUT/"boundary_calibration.json")["terms"]
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for j,b in enumerate(STRUCTURES):
        probes=[r for r in grad if r["branch"]==b and r["step"]=="1000"]
        for i,t in enumerate(("RV","RA","FLOW-A")):
            rows=[r for r in probes if r["term"]==t]
            output=np.mean([float(r["output_first2"]) for r in rows])
            mse=np.mean([float(r["output_mse_first2"]) for r in rows])
            axes[0].scatter(i+(j-.5)*.18,cal[t]["mu"]*output/mse,label=b if i==0 else None)
            axes[1].scatter(i+(j-.5)*.18,np.mean([float(r["parameter_cosine"]) for r in rows]))
        for method in ("MSE","legacy","FLOW-A"):
            rows=[r for r in train if r["scope"]=="main" and r["arm"]==b+"_"+method and r.get("clip_frequency")]
            axes[2].plot([int(r["step"]) for r in rows],[float(r["clip_frequency"]) for r in rows],
                         label=b+" "+method)
    axes[0].axhline(.1,color="0.7")
    for ax,title in zip(axes[:2],("Calibrated first-two ratio","Parameter cosine with MSE")):
        ax.set(xticks=range(3),xticklabels=("RV","RA","FLOW-A"),title=title)
    axes[0].legend(fontsize=7)
    axes[2].set(xlabel="Step",ylabel="Clipped update fraction")
    axes[2].legend(fontsize=6)
    save(fig,"gradients_and_clipping")

    cost=read("inference_cost")
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for row in cost:
        name=row["model"]
        mode=row["phase"]
        label=name if mode=="hot" else name+" cold"
        ms=float(row["median_ms"])
        axes[0].scatter(ms,float(score(name)["mse"]),marker="o" if mode=="hot" else "^",label=label)
        axes[1].barh(label,float(row["incremental_bytes"])/1024**2)
    axes[0].set(xlabel="Median publication latency (ms)",ylabel="Expanded development physical MSE")
    axes[0].legend(fontsize=6)
    axes[1].set(xlabel="Peak incremental memory (MiB)")
    save(fig,"accuracy_and_cost")
    return files
