"""Independent replay of labels, classifier ranking, and registration sanity checks."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from research.dy_residual.data import digest,save_json
from .collect import OUT,PRIOR,CFG
from .features import match
from .judge import check_lock,read_json


def auc(y,s):
    plus=s[y==1]
    minus=s[y==0]
    dif=plus[:,None]-minus
    return np.mean((dif>0)+.5*(dif==0)) if dif.size else np.nan


def main():
    check_lock()
    if (OUT/"lock-initial.json").exists():
        a,b=[read_json(OUT/n) for n in ("lock-initial.json","lock.json")]
        assert a["inputs"]==b["inputs"] and a["panels"]==b["panels"] and a["frozen_correctors"]==b["frozen_correctors"]
    files={}
    score=pd.read_csv(OUT/"scores.csv.gz")
    raw_errors={}
    metrics=pd.read_csv(OUT/"metrics.csv.gz")
    for role,(n,w) in {"fit":(41,564),"selection":(5,10),"assessment":(12,24),"cross22":(22,44),"foil":(13,26)}.items():
        df=pd.read_csv(OUT/(role+".csv.gz"))
        assert df.file.nunique()==n and len(df)==w*6
        keys=["arm","seed","file","start"]
        assert not df.duplicated(keys).any()
        assert set(df.seed)==set(CFG["seeds"]) and set(df.arm)==set(CFG["arms"])
        files[role]=set(df.file)
        for block in ("first","next"):
            delta=df[block+"_before"]-df[block+"_after"]
            np.testing.assert_allclose(delta,df[block+"_direction"]-df[block+"_energy"],atol=1e-15,rtol=1e-9)
        if role in ("selection","assessment"):
            old=pd.read_csv(PRIOR/("pulse-"+role+".csv.gz"))
            old=old[old.arm.isin(CFG["arms"])]
            for k,first,last in (("first",1,20),("next",21,40)):
                replay=old[old.lead.between(first,last)].groupby(keys)[["before","mse"]].mean().reset_index()
                replay=replay.merge(df,on=keys,validate="one_to_one")
                assert len(replay)==len(df)
                err=max((replay.before-replay[k+"_before"]).abs().max(),(replay.mse-replay[k+"_after"]).abs().max())
                assert err<1e-12
                assert ((replay.before>replay.mse)==(replay[k+"_before"]>replay[k+"_after"])).all()
                raw_errors[role+"-"+k]=float(err)
        if role!="fit":
            for arm in CFG["arms"]:
                subset=score[(score.role==role)&(score.arm==arm)&(score.task=="next")]
                independent=np.mean([auc(g.benefit.to_numpy(),g["H-motion"].to_numpy()) for _,g in subset.groupby("seed")])
                ref=metrics.query('role==@role and arm==@arm and task=="next" and subset=="all" and model=="H-motion" and metric=="auc"')
                np.testing.assert_allclose(independent,ref.estimate.item(),atol=1e-12)
    for role,names in files.items():
        for other in files:
            if other!=role:
                assert names.isdisjoint(files[other])
    torch.manual_seed(42)
    x=torch.randn(1,2,32,64,dtype=torch.double)
    y,z=torch.meshgrid(torch.arange(8,24,8),torch.arange(8,56,8),indexing="ij")
    positions=torch.stack((y,z),-1).unsqueeze(0)
    for shift in ((0,0),(2,-1),(-3,1)):
        _,est,ncc=match(x.roll(shift,(-2,-1)),x,positions)
        assert (est==torch.tensor(shift)).all() and ncc.min()>.999999
    # Primary endpoint: discrimination and material benefit are different quantities.
    roles=["assessment","cross22","foil"]
    labels=["Historical (12)","Cross-Re (22)","External foil (13)"]
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained",sharey=True)
    for ax,arm in zip(axes,CFG["arms"]):
        for model,label,offset in (("H-state","History state",-.09),("H-motion","State + motion",.09)):
            d=metrics.query('arm==@arm and task=="next" and subset=="all" and model==@model and metric=="auc"').set_index("role").loc[roles]
            ax.errorbar(d.estimate,np.arange(3)+offset,xerr=[d.estimate-d.lo,d.hi-d.estimate],fmt="o",capsize=3,label=label)
        ax.axvline(.5,color=".4",linestyle="--",linewidth=1)
        ax.set(xlim=(0,1),xlabel="Next-block sign AUC",title=arm)
        ax.set_yticks(range(3),labels)
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8)
    fig.savefig(OUT/"discrimination.png",dpi=160)
    plt.close(fig)
    save_json(OUT/"verification.json",dict(files={k:len(v) for k,v in files.items()},previous_labels_max_abs_error=raw_errors,
             tests=["all source files disjoint","two arms and all three seeds","physical MSE identity",
                    "old per-window benefit signs reproduced","independent held-out AUC","patch correspondence on known shifts",
                    "fit weights, sample panels and prediction functions locked before evaluation"]))
    for log in OUT.glob("*.log"):
        log.write_text("".join(s.rstrip()+"\n" for s in log.read_text().splitlines()))
    paths=sorted(p for p in OUT.iterdir() if p.is_file() and p.name!="SHA256SUMS")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in paths))
    print("verified",len(score),"predictions by task and pulse; archived",len(paths),"artifacts")


if __name__=="__main__":
    main()
