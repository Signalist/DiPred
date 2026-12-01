"""Trajectory- and Reynolds-group inference on the sealed trials and counterfactual forks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import OUT,SEEDS
from .seal import verify
PERIODS={'1–20':(0,1),'21–80':(1,4),'81–160':(4,8),'161–200':(8,10),'1–200':(0,10),
         '361–400':(18,20),'1–400':(0,20),'761–800':(38,40),'1–800':(0,40),'1161–1200':(58,60),'1–1200':(0,60)}
BASIC=['native','reference','legacy','fixed','lead','state','refit_fixed','refit_lead','refit_state','open','oldopen','hard','smooth',
       'widehard','widesmooth','smoothopen','valuelead','value20','value100','support','oscillator','cheap','initialmean']
ABLATE=['pod_compact_unordered','pod_compact_observed','opod_compact_ordered','pod_compact_reverse','pod_compact_frozen','pod_compact_forget',
        'pod_compact_gstate','pod_compact_gfixed','pod_compact_glead','pod_ordered','pod_meanfield','pod_permute','prefix_smooth','withinshuffle','reset','mean','ordered','orderless']
def intervals(a,b):
    a=np.asarray(a,dtype='f8');b=np.asarray(b,dtype='f8')
    ids=np.random.default_rng(446711).integers(len(a),size=(8000,len(a)))
    samples=100*(1-a[ids].mean(1)/b[ids].mean(1))
    low,high=np.quantile(samples,[.0125,.9875])
    return dict(mse=a.mean(),base=b.mean(),gain=100*(1-a.mean()/b.mean()),low=low,high=high,wins=int((a<b).sum()),n=len(a),
                mean_delta=(b-a).mean(),worst=float(np.min(100*(1-a/b))),best=float(np.max(100*(1-a/b))))
def batches(cfg,partial):
    for tag,spec in cfg['cohorts'].items():
        domain=spec['reference'];configs=[(domain,SEEDS)]
        if tag in ('paired_sim','station_middle'):configs+=[('airfoil',SEEDS),('dipred',[42])]
        for kind,seeds in configs:
            paths=[OUT/f'trial_{tag}_{kind}_{seed}.npz' for seed in seeds]
            if partial and not all(p.exists() for p in paths):continue
            yield tag,kind,domain,zip(seeds,paths)

def tables(partial=False):
    cfg=verify();arrays=[];components=[];numerics=[];gating=[]
    for tag,kind,domain,paths in batches(cfg,partial):
        for seed,path in paths:
            with np.load(path) as data:
                v=data['values'].astype('f8');arms=list(data['arm']);re=data['re'];files=data['files'];starts=data['start']
                if len(set(zip(files,starts)))!=len(re):raise ValueError('duplicated cases')
                for period,(lo,hi) in PERIODS.items():
                    block=v[:,:,lo:hi]
                    x=block[:,:,:,:4].mean(2)
                    calls=block[:,:,:,5].sum(2)
                    den=np.isfinite(block[:,:,:,4]).sum(2)
                    dis=np.nansum(block[:,:,:,4],2)/np.where(den>0,den,np.nan)
                    n=len(re);m=len(arms)
                    table=pd.DataFrame(dict(tag=tag,kind=kind,seed=seed,period=period,file=np.repeat(files,m),re=np.repeat(re,m),
                                            start=np.repeat(starts,m),arm=np.tile(arms,n),mse=x[:,:,0].ravel(),mean_mse=x[:,:,1].ravel(),
                                            fluct_mse=x[:,:,2].ravel(),g=x[:,:,3].ravel(),calls=calls.ravel(),disagreement=dis.ravel(),
                                            initial_support=np.repeat(data['meta'][:,-1],m)))
                    arrays.append(table)
                    if 'geometry' in data:
                        geom=data['geometry'][:,:,lo:hi].astype('f8').mean(2);deep=list(data['deep']);planes=list(data['planes'])
                        for j,a in enumerate(deep):
                            df=pd.DataFrame(geom[:,j].reshape(n*3,4),columns=list(data['gmetric']))
                            df['re']=np.repeat(re,3);df['file']=np.repeat(files,3);df['start']=np.repeat(starts,3)
                            df['plane']=np.tile(planes,n);df['arm']=a
                            components.append(df.assign(tag=tag,kind=kind,seed=seed,period=period))
                    for name in ('probes','pod_probes'):
                        if name not in data:continue
                        sub=data[name][:,lo:hi]
                        if not np.isfinite(sub[:,:,0]).any():continue
                        vnum=np.nanmean(sub,axis=1)
                        frame=pd.DataFrame(vnum,columns=data['probe_names'])
                        frame=frame.assign(file=files,re=re,start=starts)
                        numerics.append(frame.assign(tag=tag,kind=kind,seed=seed,period=period,probe=name))
                # Per-lead telemetry is published so that a late score cannot be mistaken for gate saturation.
                for j,a in enumerate(arms):
                    if a not in ('native','reference','legacy','smooth','widesmooth','state','value20','value100','pod_compact_ordered'):continue
                    for ir in np.unique(re):
                        ix=re==ir
                        z=v[ix,j].mean(0)
                        gating.append(pd.DataFrame(dict(tag=tag,kind=kind,seed=seed,re=ir,arm=a,first=np.arange(1,1201,20),
                                                        mse=z[:,0],g=z[:,3],disagreement=z[:,4],calls=z[:,5])))
    if not arrays:return None
    df=pd.concat(arrays,ignore_index=True)
    if not partial:
        df.to_csv(OUT/'trajectory_scores.csv.gz',index=False)
        pd.concat(gating).to_csv(OUT/'window_profiles.csv.gz',index=False)
        pd.concat(components,ignore_index=True).to_csv(OUT/'plane_by_trajectory.csv.gz',index=False)
        pd.concat(numerics,ignore_index=True).to_csv(OUT/'equal_energy_by_trajectory.csv.gz',index=False)
    group=df.groupby(['tag','kind','period','arm','re','file'])[['mse','mean_mse','fluct_mse','calls']].mean().groupby(level=['tag','kind','period','arm','re']).mean().reset_index()
    if not partial:group.to_csv(OUT/'by_re.csv.gz',index=False)
    rows=[]
    for (tag,kind,period),sub in group.groupby(['tag','kind','period']):
        v=sub.pivot(index='re',columns='arm',values='mse')
        domain=cfg['cohorts'][tag]['reference']
        chosen=cfg['source_selection'][domain][0]
        candidates=['pod_compact_ordered',chosen,'smooth','widesmooth','value100','refit_state','pod_ordered']
        if kind in ('airfoil','dipred'):candidates+=['ownpod_compact_ordered','refit_state','own_value']
        for arm in dict.fromkeys(candidates):
            if arm not in v:continue
            baseline=BASIC+ABLATE+['own_open','ownopod_compact_ordered','ownpod_compact_unordered','ownpod_compact_observed','own_state','own_value','pod_compact_ordered','refit_state']
            for compare in dict.fromkeys(baseline):
                if compare==arm or compare not in v:continue
                rows.append(dict(tag=tag,kind=kind,period=period,arm=arm,against=compare,**intervals(v[arm],v[compare])))
    result=pd.DataFrame(rows)
    if not partial:result.to_csv(OUT/'comparisons.csv.gz',index=False)
    return result

def fork_tables():
    rows=[];rconf=[]
    for f in sorted(OUT.glob('fork_decisions_*.csv.gz')):
        d=pd.read_csv(f);key=f.stem.replace('.csv','').replace('fork_decisions_','')
        seed=int(key.split('_')[-1]);name=key[:-(len(str(seed))+1)]
        if 'split' not in d:d['split']='confirmation'
        d=d.assign(panel=name,seed=seed)
        rows.append(d)
    df=pd.concat(rows,ignore_index=True)
    cols=['off','cost','regret','accepted','false_accept','false_refuse','better_available']
    group=df.groupby(['panel','split','horizon','rule','seed','re','file'])[cols].mean().groupby(level=['panel','split','horizon','rule','re']).mean().reset_index()
    group.to_csv(OUT/'decision_by_re.csv.gz',index=False)
    summary=group.groupby(['panel','split','horizon','rule'])[cols].mean().reset_index()
    summary['gain_over_off']=100*(1-summary.cost/summary.off)
    summary['false_accept_given_accept']=summary.false_accept/summary.accepted.replace(0,np.nan)
    summary['false_refuse_given_refusal']=summary.false_refuse/(1-summary.accepted).replace(0,np.nan)
    summary.to_csv(OUT/'decision_summary.csv',index=False)
    for f in sorted(OUT.glob('reliability_*.csv.gz')):
        d=pd.read_csv(f)
        for p,g in d.groupby('period'):
            a=g.pred_logrisk.to_numpy();b=g.true_logrisk.to_numpy()
            if not len(np.unique(a))>1:rho=np.nan
            else:rho=pd.Series(a).corr(pd.Series(b),method='spearman')
            err=(a-b)**2;constant=(g.source_mean-b)**2
            g=g.assign(err=err,constant=constant,correct=g.high_truth==g.high_pred)
            per=g.groupby(['re','file'])[['err','constant','correct']].mean().groupby(level=0).mean()
            rconf.append(dict(panel=f.name[12:-7],period=p,re=len(per),rank_corr_file_starts_descriptive=rho,
                              risk_mse=per.err.mean(),constant_mse=per.constant.mean(),accuracy=per.correct.mean()))
    pd.DataFrame(rconf).to_csv(OUT/'reliability_summary.csv',index=False)
if __name__=='__main__':
    import sys
    partial='--partial' in sys.argv
    d=tables(partial)
    if not partial:fork_tables()
    if d is not None:
        s=d.query("arm=='pod_compact_ordered' and period=='1–200' and against in ['native','reference','smooth','widesmooth','pod_compact_unordered','opod_compact_ordered']")
        print(s[['tag','kind','against','gain','low','high','wins','n']].round(2).to_string(index=False))
