"""Fixed-model inference, resampling whole trajectories and retaining all seeds together."""
import numpy as np
import pandas as pd
from .collect import CFG,OUT
from .judge import MODELS,check_lock

PREDICTORS=[*MODELS,"swap-window"]


def divide(a,b):
    return np.divide(a,b,out=np.full_like(a+b,np.nan,dtype=float),where=b>0)


def aggregate(seed_frame,files,counts,subset):
    g=seed_frame.sort_values(["file","start"])
    file_id=pd.Categorical(g.file,categories=files).codes.astype(np.int64)
    weights=1/np.bincount(file_id)[file_id]
    before=g.next_before.to_numpy()
    after=g.next_after.to_numpy()
    if g.task.iloc[0]=="cumulative":
        before=(before+g.first_before.to_numpy())/2
        after=(after+g.first_after.to_numpy())/2
    mask=np.ones(len(g),dtype=bool)
    if subset=="first-positive":
        mask=(g.first_before>g.first_after).to_numpy()
    elif subset=="material":
        mask=np.abs(before-after)>.001*before
    y=g.benefit.to_numpy()[mask].astype(bool)
    before,after,file_id,weights=before[mask],after[mask],file_id[mask],weights[mask]
    n=len(files)
    def per_file(values):
        return np.bincount(file_id,weights=weights*values,minlength=n)
    pos,neg=per_file(y),per_file(~y)
    npos,nneg=counts@pos,counts@neg
    denom=npos+nneg
    baseline=counts@per_file(before)
    net=before-after
    result={}
    for name in PREDICTORS:
        scores=g[name].to_numpy()[mask]
        selected=scores>=.5
        diff=scores[y,None]-scores[None,~y]
        fw=weights[y,None]*weights[None,~y]
        fi=file_id[y,None]*n+file_id[None,~y]
        pairs=np.bincount(fi.flatten(),weights=(fw*((diff>0)+.5*(diff==0))).flatten(),
                          minlength=n*n).reshape(n,n)
        auc=divide(((counts@pairs)*counts).sum(1),npos*nneg)
        eligible=(pos*neg)>0
        within=divide(pairs.diagonal(),pos*neg)
        recall=divide(counts@per_file(y&selected),npos)
        specificity=divide(counts@per_file(~y&~selected),nneg)
        result[name]=dict(auc=auc,balanced_accuracy=(recall+specificity)/2,
            accuracy=divide(counts@per_file(selected==y),denom),brier=divide(counts@per_file((scores-y)**2),denom),
            positive_rate=divide(npos,denom),decision_rate=divide(counts@per_file(selected),denom),
            gain=100*divide(counts@per_file(net*selected),baseline),
            always_gain=100*divide(counts@per_file(net),baseline),
            hindsight_gain=100*divide(counts@per_file(np.maximum(net,0)),baseline),
            within_file_auc=divide(counts@np.nan_to_num(within),counts@eligible.astype(float)))
    return result


def interval(x):
    good=x[1:][np.isfinite(x[1:])]
    lo,hi=np.quantile(good,[.025,.975]) if len(good) else (np.nan,np.nan)
    return dict(estimate=x[0],lo=lo,hi=hi,valid_boot=len(good))


def run():
    check_lock()
    data=pd.read_csv(OUT/"scores.csv.gz")
    rows=[];pairs=[];individual=[]
    for (role,task,arm),table in data.groupby(["role","task","arm"]):
        files=sorted(table.file.unique())
        n=len(files)
        rng=np.random.default_rng(CFG["bootstrap_seed"])
        counts=rng.multinomial(n,np.ones(n)/n,size=CFG["bootstrap_draws"]).astype(float)
        counts=np.vstack((np.ones(n),counts))
        subsets=["all","first-positive","material"] if task=="next" else ["all"]
        for subset in subsets:
            by_seed={s:aggregate(g,files,counts,subset) for s,g in table.groupby("seed")}
            header=dict(role=role,task=task,arm=arm,subset=subset,files=n)
            pooled={}
            for name in PREDICTORS:
                pooled[name]={}
                for metric in by_seed[CFG["seeds"][0]][name]:
                    vectors=[v[name][metric] for v in by_seed.values()]
                    pooled[name][metric]=np.mean(vectors,axis=0)
                    rows.append(dict(**header,model=name,metric=metric,**interval(pooled[name][metric])))
                    for seed,result in by_seed.items():
                        individual.append(dict(**header,model=name,metric=metric,seed=seed,value=result[name][metric][0]))
            for name,ref in (("H-motion","H-state"),("H-motion","prevalence"),("H-motion","mispaired-motion"),
                             ("H-motion","swap-window"),("H-plus-proposal","H-motion")):
                for metric in ("auc","brier","gain","balanced_accuracy","within_file_auc"):
                    pairs.append(dict(**header,model=name,ref=ref,metric=metric,
                                      **interval(pooled[name][metric]-pooled[ref][metric])))
    pd.DataFrame(rows).to_csv(OUT/"metrics.csv.gz",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"paired.csv.gz",index=False)
    pd.DataFrame(individual).to_csv(OUT/"seed-metrics.csv.gz",index=False)
    main=pd.DataFrame(rows).query('task=="next" and subset=="all" and model=="H-motion" and metric=="auc"')
    print(main[["role","arm","estimate","lo","hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    run()
