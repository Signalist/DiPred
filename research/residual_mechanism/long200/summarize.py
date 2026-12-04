"""Trajectory-weighted physical scores, both within-step and cross-stride references."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import LONG,C
from .evaluate import RAW,BASELINES,BLOCK,SINGLE,SPECIAL,TRAJECTORY,DETACHED,INPUT_CONTROL


def overview():
    failures=[]
    cases=[]
    files=[]
    leads=[]
    for role in ("selection","assessment","confirmation"):
        meta=pd.DataFrame(json.loads((LONG/f"sources-{role}.json").read_text())["cases"])
        for stride,names in [(20,BASELINES+BLOCK+TRAJECTORY+DETACHED+INPUT_CONTROL),(1,BASELINES[:2]+SINGLE+SPECIAL)]:
            for seed in C["seeds"]:
                for model in names:
                    p=RAW/f"{role}-{stride}-{model}-{seed}.npz"
                    with np.load(p) as data:
                        assert np.array_equal(meta.file,data["trajectory"]) and np.array_equal(meta.start,data["start"])
                        metrics={k:data[k] for k in data.files if k not in ("trajectory","start")}
                    for i,ch in np.argwhere(~np.isfinite(metrics["mse"]).all(2)):
                        invalid=np.flatnonzero(~np.isfinite(metrics["mse"][i,ch]))
                        failures.append(dict(role=role,stride=stride,model=model,seed=seed,file=meta.file.iloc[i],
                                             start=meta.start.iloc[i],channel=("u","v")[ch],first_invalid_lead=1+int(invalid.min()),
                                             invalid_leads=len(invalid)))
                    keys=["mse","base","A","Q","local_mse","local_A","local_Q","pred_fluct","truth_fluct"]
                    lead=pd.DataFrame({k:metrics[k].mean(0,dtype="float64").reshape(-1) for k in keys})
                    lead["channel"]=np.repeat(["u","v"],200)
                    lead["lead"]=np.tile(np.arange(1,201),2)
                    leads.append(lead.assign(role=role,seed=seed,stride=stride,model=model))
                    for seg,start,end in [("all",0,200),("first20",0,20),("later",20,200),("last40",160,200)]:
                        frame=meta[["file","group","re","aoa","start"]].copy()
                        for k,a in metrics.items():
                            if k.endswith("_increment"):
                                a=a[:,:,max(0,start-1):end-1] # jumps into this segment, including 20 -> 21
                            elif k.endswith("_mean"):
                                a=a[:,:,start//20:end//20]
                            else: a=a[:,:,start:end]
                            frame[k]=a.mean((1,2),dtype="float64")
                            if k=="mse": frame[k]=np.where(np.isfinite(frame[k]),frame[k],np.inf)
                        cases.append(frame.assign(role=role,seed=seed,stride=stride,model=model,segment=seg))
    pd.DataFrame(failures,columns=["role","stride","model","seed","file","start","channel","first_invalid_lead","invalid_leads"]).to_csv(LONG/"failed-forecasts.csv",index=False)
    raw=pd.concat(cases,ignore_index=True)
    leads=pd.concat(leads,ignore_index=True)
    raw.to_csv(LONG/"window-scores.csv.gz",index=False)
    leads.to_csv(LONG/"lead-scores.csv.gz",index=False)
    keys=["role","stride","model","segment"]
    metrics=list(metrics)
    filekeys=["file","group","aoa","re"]
    def aggregate(data,cols):
        grouped=data.groupby(cols)
        avg=grouped[metrics].mean()
        avg.loc[~np.isfinite(grouped.mse.max()),"mse"]=np.inf
        return avg.reset_index()
    f=aggregate(raw,keys+["seed"]+filekeys)
    aggregate(f,keys+["seed"]).to_csv(LONG/"seed-scores.csv",index=False)
    f=aggregate(f,keys+filekeys)
    f.to_csv(LONG/"file-scores.csv.gz",index=False)
    aggregate(f,keys).to_csv(LONG/"scores.csv",index=False)
    for axis in ["group","aoa"]:
        aggregate(f,keys+[axis]).to_csv(LONG/f"by-{axis}.csv",index=False)
    comps=[]
    for (role,seg),g in f.groupby(["role","segment"]):
        def subset(s,m): return g[(g.stride==s)&(g.model==m)].set_index("file").sort_index()
        for (stride,model),v in g.groupby(["stride","model"]):
            refs=[(stride,"simple"),(20,"simple"),(20,"native"),(20,"parallel")]
            if stride==1: refs.extend([(1,"native"),(1,"single_direct"),(20,"trajectory_direct")])
            if stride==20: refs.extend([(20,"direct"),(20,"direct_common_shared"),(20,"trajectory_direct")])
            controls={"trajectory_direct":["trajectory_direct_masked","trajectory_no_initial","trajectory_direct_detach"],
                "trajectory_anchor":["trajectory_anchor_replace","trajectory_anchor_disabled","trajectory_recent","trajectory_anchor_detach"],
                "anchor":["anchor_replace","anchor_disabled","recent","anchor_common_closed"],
                "direct":["direct_common_closed"],"anchor_common_shared":["common_simple"]}
            if stride==20: refs.extend((20,k) for k in controls.get(model,[]))
            if stride==1 and model in ("native","simple","direct","anchor"): refs.append((20,model))
            for rs,rm in sorted(set(refs)):
                x,z=subset(rs,rm),subset(stride,model)
                assert x.index.equals(z.index)
                a,b=x.mse.to_numpy(),z.mse.to_numpy()
                if not (np.isfinite(a).all() and np.isfinite(b).all()):
                    comps.append(dict(role=role,segment=seg,stride=stride,model=model,refstride=rs,reference=rm,
                                      files=len(x),failure_files=(~np.isfinite(b)).sum(),reference_failure_files=(~np.isfinite(a)).sum()))
                    continue
                ix=np.random.default_rng(4182).integers(len(x),size=(5000,len(x)))
                bs=100*(1-b[ix].mean(1)/a[ix].mean(1))
                delta=a-b
                excl=[100*(1-b[x.group!=q].mean()/a[x.group!=q].mean()) for q in x.group.unique() if (x.group!=q).any()]
                comps.append(dict(role=role,segment=seg,stride=stride,model=model,refstride=rs,reference=rm,
                    gain=100*(1-b.mean()/a.mean()),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),
                    wins=(delta>1e-11).sum(),files=len(x),largest_share=abs(delta).max()/max(abs(delta).sum(),1e-18),
                    leave_group_min=min(excl) if excl else np.nan,leave_group_max=max(excl) if excl else np.nan))
    pd.DataFrame(comps).to_csv(LONG/"comparisons.csv",index=False)
    fig,axs=plt.subplots(1,2,figsize=(12,4.2),constrained_layout=True)
    use=leads[leads.role=="confirmation"].groupby(["stride","model","lead"]).mse.mean()
    for ax,s,names in [(axs[0],20,["native","simple","anchor","direct","trajectory_anchor","trajectory_direct","parallel"]),
                       (axs[1],1,["native","simple","anchor","single_direct","single_anchor"])]:
        for name in names: ax.plot(np.arange(1,201),use.loc[s,name]*1e6,label=name)
        ax.set_yscale("log")
        ax.set_title(f"Feedback stride {s}")
        ax.set_xlabel("Physical forecast lead")
        ax.legend(fontsize=8)
    axs[0].set_ylabel("Velocity MSE × 10⁶ (log scale)")
    fig.savefig(LONG/"long-curves.png",dpi=160)


if __name__=="__main__": overview()
