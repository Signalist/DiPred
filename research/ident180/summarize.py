"""Paired trajectory-level evaluation, real per-frame curves, mechanism and cost tables."""
import json,sys
from .common import *
from research.transfer180.summarize import paired

def pairs(t,arm,ref):
    return paired(t,arm,ref)

def analyze(task,stage):
    lock=load(HERE/'protocol/seal.json');ref=REF[task];dest=RESULTS/stage/task;dest.mkdir(exist_ok=True,parents=True)
    curves=[];receipts=[];windows=[];costs=[]
    for arm in lock['arms'][task]:
        for seed in SEEDS:
            d=CACHE/'measured'/stage/task/arm/str(seed)
            done=load(d/'complete.json');assert done['identity']['selection']==digest(HERE/'protocol/seal.json')
            trace=pd.read_csv(d/'receipts.csv.gz');receipts.append(trace)
            w=pd.read_csv(d/'windows.csv.gz');w['arm']=arm;w['seed']=seed;windows.append(w)
            metrics=np.load(d/'metrics.npz')['metrics']
            assert np.isfinite(metrics).all() and len(metrics)==len(trace)
            cols=['arm','seed','domain','file','start','k'];f=trace[cols].loc[trace.index.repeat(40)].reset_index(drop=True)
            f['channel']=np.tile(np.repeat(['u','v'],20),len(trace));f['lead']=np.tile(np.arange(1,21),2*len(trace))
            f['position']=20*f.k+f.lead;f[['raw','issued','dot','power']]=metrics.reshape(-1,4);curves.append(f)
            costs.append(dict(arm=arm,seed=seed,**load(d/'cost.json')))
    x=pd.concat(curves,ignore_index=True);x.to_csv(dest/'frame-channel.csv.gz',index=False)
    tr=pd.concat(receipts,ignore_index=True);tr.to_csv(dest/'receipts.csv.gz',index=False)
    w=pd.concat(windows,ignore_index=True);w.to_csv(dest/'windows.csv.gz',index=False)
    allc=pd.DataFrame(costs);allc['issue_ms']=1000*allc.issue_seconds/allc.blocks;allc['reveal_ms']=1000*allc.reveal_seconds/allc.blocks;allc.to_csv(dest/'cost.csv',index=False)
    seg=[];keys=['domain','file','arm','seed'];metrics=['mse','raw','mean_field','dynamic','increment','perimeter_mean']
    for label,mask in [('all',w.k>=0),('early',w.k<3),('middle',w.k.between(3,5)),('late',w.k>=6),('tail',w.k==8)]:
        v=w[mask].groupby(keys+['start'])[metrics].mean().groupby(keys).mean()
        if label=='all':v.to_csv(dest/'trajectory-seed.csv.gz')
        seg.append(v.groupby(['domain','arm']).mean().reset_index().assign(segment=label))
    seg=pd.concat(seg);seg.to_csv(dest/'segments.csv',index=False)
    t=w.groupby(['domain','file','arm']).mse.mean().unstack('arm');d=t.groupby('domain').mean()
    doms=[n for n in DOMAINS if n in d.index];dom=d.loc[doms]
    tail=seg[seg.segment=='tail'].pivot(index='domain',columns='arm',values='mse').loc[doms]
    simple='simple72';summ=[];contr=[];files=[]
    ap=[('fit_'+m,'fit_full') for m in ['zero','mean','last','anomaly','shuffle','edge','interior','global']]
    ap += [('fit_full','fit_shuffle'),('fit_mean','fit_zero'),('fit_mean','fit_global'),('fit_interior','fit_edge'),
           ('state_mean','state_current'),('state_order','state_mean'),('state_order','state_order_direct'),('state_mean','state_mean_direct')]
    ap += [('mask_'+m,'anchor72') for m in ['zero','mean','last','anomaly','shuffle','edge','interior','global']]
    bp=[('readout_cum','last'),('readout_cum','frozen'),('exact','last_exact'),('exact','duplicate_exact'),
        ('exact','prefix_half'),('exact','prefix_two'),('prefix_two','repeat2'),('prefix_warm','prefix_half'),
        ('B3_frozen','patch72'),('B3parent_frozen','B3_frozen'),('B3parent_cum','B3_seq'),('readout_cum','exact'),
        ('B3_original','B3_frozen'),('B3_seq','B3_frozen'),('B3_seq','B3_original'),
        ('B3parent_cum','B3parent_frozen'),('readout_cum','B3parent_cum'),('frozen','B3parent_frozen'),
        ('shared_cum','shared_frozen'),('readout_cum','shared_cum'),('basis_next','basis_support'),('prior_next','prior_support'),
        ('basis_next','basis_next_frozen'),('basis_next','basis_direct'),('basis_next_frozen','frozen'),('prior_next','frozen'),('basis_next','prior_next')]
    for arm in lock['arms'][task]:
        r=dom[arm]/dom[ref];j=r.mean();absr=dom[arm].mean()/dom[ref].mean();tailr=tail[arm].mean()/tail[ref].mean()
        summ.append(dict(arm=arm,J=j,worst=r.max(),absolute_ratio=absr,tail_ratio=tailr,absolute_mse=dom[arm].mean(),
            gain_native=100*(1-dom[arm]/dom.native).mean(),gain_simple=100*(1-dom[arm]/dom[simple]).mean(),
            historical_native=(d.loc['historical',arm]/d.loc['historical','native'] if 'historical' in d.index else None),
            passed=(stage=='outer' and j<=.95 and r.max()<=1.02 and absr<=1 and (task=='B' or tailr<=1.02)),**d[arm].to_dict()))
        for (domain,file),row in t.iterrows():files.append(dict(arm=arm,domain=domain,file=file,mse=row[arm],ratio=row[arm]/row[ref]))
    candidates=(ap if task=='A' else bp)+[(n,r) for n in lock['arms'][task] for r in (ref,'native',simple)]
    for a,b in dict.fromkeys(candidates):
        for row in pairs(t,a,b):contr.append(dict(arm=a,control=b,**row))
    pd.DataFrame(contr).to_csv(dest/'contrasts.csv',index=False);pd.DataFrame(summ).to_csv(dest/'summary.csv',index=False);pd.DataFrame(files).to_csv(dest/'files.csv',index=False)
    for axis in (['position','lead'] if task=='B' else ['position']):
        series=x.groupby(['domain','file','arm',axis]).issued.mean().groupby(['domain','arm',axis]).mean().reset_index()
        series.to_csv(dest/(axis+'.csv'),index=False)
    if task=='B':
        v=tr.merge(w[['arm','seed','file','start','k','mse']],on=['arm','seed','file','start','k'],validate='one_to_one')
        parts=[]
        for label,left,right,ok in [('support','support_after','mse',v.k<8),('latest','mse','without_last',v.k>0),('cumulative','mse','without_any',v.k>=0)]:
            for k in ['all']+sorted(v[ok].k.unique().tolist()):
                sub=v[ok] if k=='all' else v[ok&(v.k==k)]
                for arm,g in sub.groupby('arm'):
                    stats=g.groupby(['domain','file'])[[left,right]].mean()
                    parts.extend(dict(arm=arm,contrast=label,k=k,**p) for p in pairs(stats,left,right))
        pd.DataFrame(parts).to_csv(dest/'transfer.csv',index=False)
        cols=['condition','reg_condition','eig_min','eig_max','effective_rank','step_rms','drift_rms','support_dot','support_power','latest_dot','latest_power','cumulative_dot','cumulative_power']
        tr.groupby(['domain','arm','k'])[cols].mean().to_csv(dest/'identifiability.csv')
if __name__=='__main__':analyze(*sys.argv[1:])
