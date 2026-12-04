"""Stage A/B on source streams, then matched support- versus query-trained updates."""
import sys
import time
import pandas as pd
import torch
from .common import (CFG,OUT,collect,configure,batches,fit,improve,SETS,meta_moments,
                     scale_step,write_json,rows)
from research.causal_amplitude.source import OUT as PRIOR

def scores(pool,arms,lams):
    records=[]
    for file,g in pool.items():
        baseline=g[:,84:,84:].diagonal(dim1=1,dim2=2).mean(1)
        for arm in arms:
            support=batches(g,arm)
            for lam in lams:
                w=fit(support,lam)
                gain=improve(g,w)
                for phase,sl in [("warm",slice(None)),("age_common",slice(12,None)),("span_common",slice(13,None))]:
                    if len(g[sl]):
                        records.append(dict(file=file,arm=arm,ridge=lam,phase=phase,
                            mse=float((baseline-gain)[sl].mean()),fixed=float(baseline[sl].mean())))
    return pd.DataFrame(records)

def train_meta(pool,arm,lam):
    totals={mode:[] for mode in ["support","query"]}
    for g in pool.values():
        if len(g)<2:continue
        s=batches(g,arm)[1:];step=fit(s,lam)
        for mode,targ in [("support",s),("query",g[1:])]:
            G,c=meta_moments(step,targ)
            totals[mode].append((G.mean(0),c.mean(0)))
    result={}
    for mode,files in totals.items():
        G,c=[torch.stack(v).mean(0) for v in zip(*files)]
        scale=G.diagonal(dim1=1,dim2=2).mean(-1)[:,None,None]
        eye=torch.eye(4,device=G.device,dtype=G.dtype)
        for reg in CFG["meta_prior"]:
            penalty=reg*scale*eye
            result[mode,reg]=(torch.linalg.pinv(G+penalty,hermitian=True)@
                                (c+penalty.sum(-1)).unsqueeze(-1)).squeeze(-1)
    return result

def main(back):
    start=time.perf_counter()
    val=collect(back,"val")
    path=scores(val,["prefix_all"],CFG["joint_ridge"])
    path.to_csv(OUT/f"ridge-{back}.csv",index=False)
    lam=float(path.query("phase=='warm'").groupby("ridge").mse.mean().idxmin())
    table=scores(val,SETS,[lam])
    table.to_csv(OUT/f"ab-val-{back}.csv",index=False)
    summary=table.pivot_table(index="phase",columns="arm",values="mse")
    arm=summary.loc["warm",["joint_recent","prefix_all"]].idxmin()
    print("validation A/B",back,lam,"\n",summary.mul(1e6).round(4).to_string(),flush=True)
    train=collect(back,"fit")
    scores(train,SETS,[lam]).to_csv(OUT/f"ab-fit-{back}.csv",index=False)
    previous=pd.read_csv(PRIOR/"validation-dipred.csv.gz")
    ordinary=previous.query("family in ['full3','direct_free']").groupby(["family","step","file"]).mse.mean().groupby(["family","step"]).mean().idxmin()
    # The prior study directly measured a history-vs-next discrepancy. Confirm on source before C.
    source_updates=previous.query("family=='direct_free' and step==0.1")
    gate=bool(source_updates.fit_gain.mean()>source_updates.next_gain.mean()
              and source_updates.fit_gain.mean()>0)
    if not gate:raise RuntimeError("No source evidence for the query-objective experiment")
    alphas=train_meta(train,arm,lam)
    ab=[]
    for file,g in val.items():
        s=batches(g,arm);step=fit(s,lam)
        base=g[:,84:,84:].diagonal(dim1=1,dim2=2).mean(1)
        for (mode,reg),alpha in alphas.items():
            mse=(base-improve(g,scale_step(step,alpha))).mean()
            ab.append(dict(file=file,mode=mode,reg=reg,mse=float(mse)))
    d=pd.DataFrame(ab)
    d.to_csv(OUT/f"c-validation-{back}.csv",index=False)
    chosen={mode:float(z.groupby("reg").mse.mean().idxmin()) for mode,z in d.groupby("mode")}
    re={row["file"]:row["re"] for row in rows("val")}
    a=table.query("phase=='age_common'").copy()
    a["re"]=a.file.map(re)
    a=a.pivot_table(index="re",columns="arm",values="mse")
    count=summary.loc["span_common"]
    age=(1-a.recent/a.delayed8)*100
    count_gain=float(100*(1-count.span13/count.span4))
    qscore=d[(d["mode"]=="query")&(d.reg==chosen["query"])]
    reference=float(previous[(previous.family==ordinary[0])&(previous.step==ordinary[1])].mse.mean())
    advance=bool((age>0).all() or (age<0).all() or min(qscore.mse.mean(),summary.loc["warm",arm])<.99*reference)
    lock=dict(back=back,source_commit=CFG["parent"],ridge=lam,meta_arm=arm,
        ordinary=ordinary[0],ordinary_step=float(ordinary[1]),ordinary_DiPred_source_mse=reference,
        step=0.1,meta_reg=chosen,alpha={k:alphas[k,reg].tolist() for k,reg in chosen.items()},
        source_age_gain_by_re={str(k):v for k,v in age.items()},count_gain=count_gain,
        augment=count_gain>=1,confirm=advance,source_fit_gain=float(source_updates.fit_gain.mean()),
        source_next_gain=float(source_updates.next_gain.mean()),query_val=float(qscore.mse.mean()),
        train_seconds=time.perf_counter()-start)
    write_json(OUT/f"lock-{back}.json",lock)
    print("locked",lock,flush=True)

if __name__=="__main__":
    configure()
    with torch.inference_mode():main(sys.argv[1])
