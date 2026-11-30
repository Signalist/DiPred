"""Audit the final results and render the study report."""
from collections import defaultdict
from csv import DictReader
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from research.corrector.run import sha
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.fit import state_digest
from research.corrector_spacetime_optimization.fit import config_hash
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json

from .protocol import FEEDBACK, FIGURES, OUT, ROOT, STEPS, WEIGHTS


SCOPES = dict(development=24, development_extended=492, historical_test=24, period=96,
              period_new=48, period_extended=168, historical_unique=264)
ARMS = ("Native","A-simple","S3","B","E","R-endpoint_MSE","R-endpoint_J4",
        "R-endpoint_FLOW-A",*WEIGHTS)


def read(name, directory=OUT):
    with (directory/f"{name}.csv").open(newline="") as handle:
        return list(DictReader(handle))


def audit_states(frozen):
    count=0
    for name,weights in WEIGHTS.items():
        fit=read_json(OUT/"fits"/f"{name}.json")
        config=fit["config"]
        assert config_hash(config)==fit["config_hash"] and config["weights"]==weights
        assert [r["step"] for r in fit["states"]]==list(STEPS)
        assert fit["training"][:7]==config["shared"]["training"]
        assert fit["training"][-1]==frozen["new_heads"][name]
        rows={r["step"]:r for r in fit["training"]}
        for r in fit["states"]:
            step=r["step"]
            raw=torch.load(ROOT/r["path"],map_location="cpu",weights_only=False)
            assert raw["step"]==step==raw["scheduler"]["last_epoch"]
            assert raw["schedule_sha256"]==config["schedule"] and raw["config_hash"]==fit["config_hash"]
            assert set(raw["rng"])=={"python","numpy","torch","cuda"}
            assert {int(x["step"]) for x in raw["optimizer"]["state"].values()}=={step}
            model=torch.load(ROOT/rows[step]["path"],map_location="cpu",weights_only=True)
            assert state_digest(model)==state_digest(raw["model"])
            assert all(torch.isfinite(v).all() for v in model.values())
            count+=1
    return count


def audit_scores(frozen,proof):
    scores={(r["split"],r["arm"]):r for r in read("scores")}
    assert set(scores)=={(s,a) for s in SCOPES for a in ARMS}
    assert proof["score_count"]==len(scores)
    leads=defaultdict(dict)
    for r in read("leads"):
        key=r["split"],r["arm"]
        lead=int(r["lead"])
        assert lead not in leads[key]
        assert abs(float(r["G"])-(2*float(r["C"])-float(r["U"])))<1e-15
        leads[key][lead]=float(r["mse"])
    assert set(leads)==set(scores) and proof["lead_count"]==len(scores)*20
    for key,row in scores.items():
        assert set(leads[key])==set(range(1,21))
        assert abs(mean(leads[key].values())-float(row["mse"]))<1e-15
        assert int(row["windows"])==SCOPES[key[0]]
    chosen=frozen["chosen"]["arm"]
    measured=float(scores["development_extended",chosen]["mse"])
    assert abs(measured-frozen["chosen"]["mse"])<1e-15
    assert measured==min(float(scores["development_extended",a]["mse"]) for a in WEIGHTS)
    assert {r["split"] for r in proof["independent"]}==set(SCOPES)
    assert all(r["future_target_invariant"] and abs(r["numpy_mse"]-float(scores[r["split"],chosen]["mse"]))<1e-15
               for r in proof["independent"])
    old={(r["split"],r["arm"]):float(r["mse"]) for r in read("scores",FEEDBACK) if r["policy"]=="final"}
    diffs=[abs(float(scores[scope,arm]["mse"])-old[old_scope,old_arm])
           for scope,old_scope in (("development","development"),("historical_test","test"))
           for arm,old_arm in (("Native","Native"),("A-simple","A"),("B","B"),("E","E"),("S3","S3"))]
    assert max(diffs)<2e-10
    return scores,leads,max(diffs)


def write_report(frozen,scores):
    chosen=frozen["chosen"]["arm"]
    contrasts={(r["split"],r["arm"],r["control"],r["range"]):r for r in read("contrasts")}
    metrics={(r["split"],r["arm"],r["structure"]):r for r in read("boundary")
             if r["channel"]=="all" and r["cohort"]=="all"}
    def reduction(scope,control,region="all"):
        r=contrasts[scope,chosen,control,region]
        return "{:+.3f}%（{:+.3f}%, {:+.3f}%）".format(*(float(r[k]) for k in ("pct","lower_pct","upper_pct")))

    text=[
        "# DiPred 最终预测场四项时空约束","",
        f"开发集锁定 {chosen}。两个新增训练均从端点 MSE 的同一第 1,000 步完整状态接续，在第 6,000 步比较。"
        "四项成组启用，补充配置整体缩放到 0.1 倍。","",
        "## 损失与跨窗对齐","",
        "MSE 保留原残差监督。幅值与方向损失读取 Native + Corrector 的最终速度场，"
        "方向掩码使用真实速度场。空间算子沿用原八邻域公式。速度与加速度在"
        "上一窗已观测第19、20帧与当前预测第1至20帧的拼接序列上计算。"
        "从上一窗第20帧到当前第1帧计入速度，并保留两条跨窗二阶差分。"
        "两项各有 20 个有效差分，历史为发布前已到达的观测。速度用同一历史残差 RMS 缩放。",
        "",
        "A-simple 是历史无反馈的直接残差头。B 读上一窗真实残差，E 还读上一窗 S3 预测残差。"
        "三者均从历史反馈实验的原权重还原。S3 也单独列出。","",
        "## 整窗物理 MSE（轨迹等权）","",
        "| 队列 | "+" | ".join(ARMS)+" |","|---|"+"---:|"*len(ARMS)
    ]
    for s in SCOPES:
        text.append(f"| {s} ({SCOPES[s]}) | "+" | ".join(f"{float(scores[s,a]['mse']):.7g}" for a in ARMS)+" |")
    text.extend(["","## 最终场与同结构残差约束的比较","",
                 "正值为 MSE 下降，括号为 10,000 次同轨迹配对自举的 95% 区间。","",
                 "| 队列 | 相对残差 J4 | 相对自身 MSE | 首两帧相对残差 J4 | 后18帧相对残差 J4 |",
                 "|---|---:|---:|---:|---:|"])
    for s in SCOPES:
        values=[reduction(s,"R-endpoint_J4",region) for region in ("all","first_two","later")]
        values.insert(1,reduction(s,"R-endpoint_MSE"))
        text.append(f"| {s} | "+" | ".join(values)+" |")
    text.extend(["","| 队列 | 相对 Native | 相对 A-simple | 相对 B | 相对 E |","|---|---:|---:|---:|---:|"])
    for s in ("development_extended","period_new","historical_unique"):
        text.append(f"| {s} | "+" | ".join(reduction(s,a) for a in ("Native","A-simple","B","E"))+" |")
    text.extend(["","## 跨窗变化量","",
                 "比较上一窗第20帧到当前第1帧的预测速度变化能量，以及与真实速度变化的匹配 MSE。","",
                 "| 队列 | 模型 | 变化能量 | 真实变化能量 | 匹配 MSE |","|---|---|---:|---:|---:|"])
    for s in ("development_extended","historical_unique"):
        for arm in ("Native","R-endpoint_J4",*WEIGHTS):
            m=metrics[s,arm,"flow_boundary"]
            values=[float(m[k]) for k in ("prediction_energy","target_energy","matching_mse")]
            text.append(f"| {s} | {arm} | {values[0]:.7g} | {values[1]:.7g} | {values[2]:.7g} |")
    dev=contrasts["development_extended",chosen,"R-endpoint_J4","all"]
    held=contrasts["historical_unique",chosen,"R-endpoint_J4","all"]
    if float(dev["lower_pct"])>0 and float(held["lower_pct"])>0:
        verdict="开发与历史队列均支持最终场约束优于同结构残差 J4。"
    elif float(dev["upper_pct"])<0 or float(held["upper_pct"])<0:
        verdict="至少一个主要口径支持最终场约束使整窗 MSE 变差。"
    else:
        verdict="区间证据不足以确认最终场约束较同结构残差 J4 稳定改善。"
    text.extend(["","## 决策和限制","",verdict,
                 "边界变化能量减小需要和匹配真实变化、首两帧误差以及整窗误差一起解读。"
                 "历史测试、连续窗口和较晚窗口来自前期研究队列，部分互相重叠。训练固定单一随机种子。"
                 "四项成组评估，因此结论落在整组最终场损失。"
                 "对比同时迁移了空间和时间约束，并由观测帧补齐跨窗差分。",
                 "逐帧、逐轨迹、工况和边界数据见同目录 CSV。","",
                 "## 复现","","    source env.sh",
                 '    export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps" OMP_NUM_THREADS=2',
                 "    python -m research.corrector_final_field.run all",""])
    (OUT/"DECISION_REPORT.md").write_text("\n".join(text),encoding="utf-8")


def figures(frozen,leads):
    FIGURES.mkdir(parents=True,exist_ok=True)
    output=[]
    def save(fig,name):
        path=FIGURES/name
        fig.savefig(path,dpi=160)
        plt.close(fig)
        with Image.open(path) as rendered:
            rendered.verify()
        output.append(path)
    labels=("Native","A-simple","B","E","R-endpoint_J4",frozen["chosen"]["arm"])
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,scope in zip(axes,("development_extended","historical_unique")):
        for name in labels:
            ax.plot(range(1,21),[leads[scope,name][k] for k in range(1,21)],label=name)
        ax.set(title=scope,xlabel="Forecast lead",ylabel="Physical MSE")
    axes[1].legend(fontsize=8)
    save(fig,"01_lead_mse.png")

    rows={(r["split"],r["arm"],r["structure"]):r for r in read("boundary") if r["channel"]=="all" and r["cohort"]=="all"}
    labels=("Native","R-endpoint_J4",*WEIGHTS)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,scope in zip(axes,("development_extended","historical_unique")):
        for j,term in enumerate(("flow_boundary","flow_boundary_second_1","flow_boundary_second_2")):
            y=[float(rows[scope,n,term]["matching_mse"]) for n in labels]
            ax.bar([i+(j-1)*.23 for i in range(len(labels))],y,.23,label=term.replace("flow_boundary","edge"))
        ax.set(title=scope,xticks=range(len(labels)),xticklabels=labels,ylabel="Change matching MSE")
        ax.tick_params(axis="x",labelrotation=20)
    axes[1].legend(fontsize=8)
    save(fig,"02_boundary_matching.png")
    return output


def deliver(frozen):
    assert guard(OUT)==frozen
    proof=read_json(OUT/"verification.json")
    assert proof["freeze_sha256"]==sha(OUT/"FROZEN.json") and all(proof["math"].values())
    states=audit_states(frozen)
    scores,leads,replay=audit_scores(frozen,proof)
    write_report(frozen,scores)
    graphics=figures(frozen,leads)
    files={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob("*")
           if p.is_file() and p.suffix in (".md",".json",".csv") and p.name!="artifact_audit.json"}
    result=dict(passed=True,freeze_sha256=proof["freeze_sha256"],source_files=frozen["source"],
                checkpoints=frozen["checkpoints"],files=files,figures={p.name:sha(p) for p in graphics},
                new_fits=len(WEIGHTS),optimizer_states=states,scores=len(scores),lead_cells=proof["lead_count"],
                baseline_replay_max_error=replay)
    atomic_json(OUT/"artifact_audit.json",result)
    print("AUDIT COMPLETE",sha(OUT/"artifact_audit.json"),flush=True)
