"""Paired Re summaries for the registered deployment and equal-compute comparators."""
import json
import numpy as np
import pandas as pd
from .data import OUT,SEEDS
from .followup import verify,model
from .stopping import PLANS
from .analyze import intervals
from .reporting import markdown
LABEL={'known_driven_ends':'受迫实测，已评分两端','known_driven_middle':'同一受迫实测的新时段','fresh_driven_sim':'配对受迫数值，新文件','fresh_deforming':'形变实测，7 个新 Re'}
BINS={'1–200':(0,10),'161–200':(8,10),'损失均值':None,'1–400':(0,20),'1–800':(0,40),'1–1200':(0,60),'1161–1200':(58,60)}
def hull(cost,rate,budget):
    options=[]
    for i,p in enumerate(budget):
        for j,q in enumerate(budget):
            if p>=q:continue
            theta=(rate-p)/(q-p)
            values=(1-theta)*cost[...,i]+theta*cost[...,j]
            options.append(np.where((theta>=-1e-9)&(theta<=1+1e-9),values,np.inf))
    return np.min(options,axis=0)
def stopping():
    cfg=verify();plans=PLANS['forced'];budgets=np.array([sum(p) for p in plans]);all_rows=[];by_re=[];hinst=[]
    for tag in cfg['roles']:
        parts=[];hind=[]
        for s in SEEDS:
            d=pd.read_csv(OUT/f'stopping_eval_{tag}_{s}.csv.gz');policy=model(s)
            for period,limits in BINS.items():
                base=['file','re','start','arm','long','signal']
                if limits:
                    lo,hi=limits
                    block=d.loc[(d.j>=lo)&(d.j<hi)].groupby(base).mse.mean()
                else:
                    e=d[d.j<10].groupby(base).mse.mean();l=d[(d.j>=8)&(d.j<10)].groupby(base).mse.mean();block=(e+l)/2
                tab=block.unstack('arm').reset_index()
                tab['source_open']=tab['open'+str(plans.index(tuple(policy['scores']['best_open'])))]
                tab['source_closed']=tab['closed'+str(plans.index(tuple(policy['scores']['best_closed'])))]
                parts.append(tab.assign(period=period,seed=s))
            hf=pd.read_csv(OUT/f'hindcast_eval_{tag}_{s}.csv.gz');hind.append(hf)
        df=pd.concat(parts,ignore_index=True)
        cols=['conditional','native','reference','source_open','source_closed','long','signal']+['closed'+str(j) for j in range(len(plans))]+['open'+str(j) for j in range(len(plans))]
        re=df.groupby(['period','re','file'])[cols].mean().groupby(level=['period','re']).mean().reset_index()
        re['calls']=budgets[0]+re.long*(budgets[-1]-budgets[0])
        by_re.append(re.assign(tag=tag))
        ht=pd.concat(hind);rcols=['loss','relative','oracle','native','reference','smooth','pod_compact_ordered']
        hr=ht.groupby(['method','re','file'])[rcols].mean().groupby(level=['method','re']).mean()
        for method,group in hr.groupby(level='method'):
            v=group.droplevel('method')
            for other in ('constant','support','disagreement','initial','smooth','reference','native'):
                denom=hr.loc[other].loss if other in ('constant','support','disagreement','initial') else v[other]
                rr=intervals(v.loss,denom)
                hinst.append(dict(tag=tag,method=method,against=other,regret=v.relative.mean(),**rr))
        for period,g in re.groupby('period'):
            c=g.conditional.to_numpy();m=g.calls.to_numpy();idx=np.random.default_rng(446711).integers(len(c),size=(8000,len(c)))
            cost=g[['closed'+str(k) for k in range(len(plans))]].to_numpy()
            h=hull(cost.mean(0),m.mean(),budgets);bh=hull(cost[idx].mean(1),m[idx].mean(1),budgets)
            estimate=100*(1-c.mean()/h);lo,hi=np.quantile(100*(1-c[idx].mean(1)/bh),[.0125,.9875])
            # Assignment at the observed population frequency is independent of the case in the comparator.
            prob=g.long.mean();random=(1-prob)*cost[:,0]+prob*cost[:,-1]
            for other,den in [('native',g.native),('reference',g.reference),('short',cost[:,0]),('long',cost[:,-1]),
                              ('source_open',g.source_open),('source_closed',g.source_closed),('random_extremes',random)]:
                rr=intervals(c,den)
                all_rows.append(dict(tag=tag,period=period,against=other,calls=m.mean(),p_long=prob,**rr))
            all_rows.append(dict(tag=tag,period=period,against='equal_cost_hull',calls=m.mean(),p_long=prob,mse=c.mean(),base=h,
                                 gain=estimate,low=lo,high=hi,wins=np.nan,n=len(c)))
    df=pd.DataFrame(all_rows);hf=pd.DataFrame(hinst)
    df.to_csv(OUT/'stopping_comparisons.csv',index=False);pd.concat(by_re).to_csv(OUT/'stopping_by_re.csv',index=False)
    hf.to_csv(OUT/'hindcast_comparisons.csv',index=False)
    lines=[];val=[]
    for tag in LABEL:
        for span in ('1–200','161–200','损失均值'):
            d=df[(df.tag==tag)&(df.period==span)].set_index('against')
            z=d.loc['equal_cost_hull']
            lines.append([LABEL[tag],span,f'{z.calls:.1f}',f'{100*z.p_long:.1f}%',f'{z.gain:+.2f}% [{z.low:+.2f}, {z.high:+.2f}]']+[f'{d.loc[k,"gain"]:+.2f}%' for k in ('short','long','source_open','native','reference')])
        g=hf[(hf.tag==tag)&(hf.method=='hindcast')].set_index('against')
        val.append([LABEL[tag]]+[f'{g.loc[k,"gain"]:+.2f}% [{g.loc[k,"low"]:+.2f}, {g.loc[k,"high"]:+.2f}]' for k in ('disagreement','initial','constant','support','smooth')])
    text=markdown(['队列','时域','平均调用','选长方案','对等成本固定方案凸包','对始终短','对始终长','对源选择开环','对原生','对参考'],lines)
    text+='\n\n'+markdown(['队列','对当前分歧门控','对初始化门控','对源最优常数策略','对原支持域规则','对静止源平滑交接'],val)
    (OUT.parent/'STOPPING_TABLES.md').write_text('# 额外神经调用是否值得\n\n'+text+'\n')
    print(text,flush=True)
if __name__=='__main__':stopping()
