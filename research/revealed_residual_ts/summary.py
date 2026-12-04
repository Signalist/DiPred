"""File-weighted physical scores, controlled paired contrasts and physical lead / evaluation window curves."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import CFG,OUT,digest,json,records,layout,write_json

METRICS=['mse','bias','mean_mse','dynamic','increment','pred_power','truth_power','corr_power',
         'A','Q','A_mean','Q_mean','A_dyn','Q_dyn','low','high']
PERIODS={'cold':lambda x:x==1,'first_pair':lambda x:x==2,'later':lambda x:x>=3,'warm':lambda x:x>=2,'all':lambda x:x>0}
def paired(a,b):
    assert len(a) and a.index.equals(b.index)
    x,y=a.mse.to_numpy(),b.mse.to_numpy()
    if max(a.failed.max(),b.failed.max())>0:return dict(failures=True)
    ix=np.random.default_rng(4011).integers(len(x),size=(5000,len(x)))
    g=100*(1-y[ix].mean(1)/x[ix].mean(1))
    return dict(gain=100*(1-y.mean()/x.mean()),lo=np.quantile(g,.025),hi=np.quantile(g,.975),
        wins=int((x-y>1e-12).sum()),losses=int((y-x>1e-12).sum()),files=len(x),
        mean_gain=a.mean_mse.mean()-b.mean_mse.mean(),dynamic_gain=a.dynamic.mean()-b.dynamic.mean(),
        increment_gain=a.increment.mean()-b.increment.mean(),failures=False)

def summarize(phase):
    fileparts=[];leads=[];windows=[];bad=[];leadfiles=[]
    roles=('selection','locked12','historical22','short') if phase=='fixed' else ('locked12','historical22','short') if phase=='online' else ('selection',)
    for role in roles:
        for seed in CFG['seeds']:
            g=pd.read_csv(OUT/'frames'/f'{phase}-{role}-{seed}.csv.gz')
            assert g.groupby(['file','model','window']).size().eq(40).all()
            assert g.file.nunique()==len(records(role)) and g.start.min()==(0 if role=='short' else 40)
            if phase=='online':
                opt=json.loads((OUT/'online-lock.json').read_text())['options']
                for k in ('direct','ts'):
                    source=k+'_online' if opt[k]['selected'][0] else k
                    g=pd.concat([g,g[g.model==source].assign(model=k+'_selected')],ignore_index=True)
            tag=dict(role=role,seed=seed)
            g['failed']=(g.failed>0)|~np.isfinite(g.mse)
            if g.failed.any():bad.append(g[g.failed][['file','model','window','channel','lead','peak','mse']].assign(**tag))
            for per,mask in PERIODS.items():
                z=g[mask(g.window)];idx=['file','group','re','aoa','model','channel']
                a=z.groupby(idx)[METRICS].mean();a['failed']=z.groupby(idx).failed.max()
                fileparts.append(a.reset_index().assign(period=per,**tag))
            z=g[g.window>1]
            a=z.groupby(['file','model','channel','lead'])[METRICS].mean().reset_index()
            leadfiles.append(a.assign(**tag))
            leads.append(a.groupby(['model','channel','lead'])[METRICS].mean().reset_index().assign(**tag))
            a=g.groupby(['file','model','window'])[METRICS].mean().groupby(['model','window']).mean()
            windows.append(a.reset_index().assign(**tag))
    files=pd.concat(fileparts)
    files.to_csv(OUT/f'file-{phase}.csv.gz',index=False,float_format='%.10g')
    pd.concat(leadfiles).to_csv(OUT/f'file-lead-{phase}.csv.gz',index=False,float_format='%.9g')
    groups=['role','period','model'];byfile=files.groupby(groups+['file'])[METRICS+['failed']].mean()
    scores=byfile.groupby(groups).mean()
    scores['rho']=0.;scores['vs_direct']=0.
    for (role,per),v in scores.groupby(level=[0,1]):
        for k,base in [('rho','raw'),('vs_direct','direct')]:
            scores.loc[v.index,k]=100*(1-v.mse/v.loc[(role,per,base),'mse'])
    scores.loc[scores.failed>0,'mse']=np.inf
    scores.to_csv(OUT/f'scores-{phase}.csv')
    for key in ['seed','channel','group','aoa']:
        files.groupby(groups+[key])[METRICS+['failed']].mean().to_csv(OUT/f'by-{key}-{phase}.csv')
    pairs=[]
    for (role,per),v in byfile.groupby(level=[0,1]):
        part=v.droplevel([0,1]);names=set(part.index.get_level_values('model'))
        for m in sorted(names):
            for ref in sorted(names.intersection(['raw','b1','none','direct','mean','equiv','ts','ts1','ts4','guide1'])-{m}):
                pairs.append(dict(role=role,period=per,model=m,reference=ref,**paired(part.loc[ref],part.loc[m])))
    pd.DataFrame(pairs).to_csv(OUT/f'paired-{phase}.csv',index=False)
    failures=pd.concat(bad) if bad else pd.DataFrame(columns=['file','model','window','channel','lead','peak','mse','role','seed'])
    failures.to_csv(OUT/f'failures-{phase}.csv',index=False)
    L=pd.concat(leads);W=pd.concat(windows)
    L.to_csv(OUT/f'lead-{phase}.csv.gz',index=False);W.to_csv(OUT/f'window-{phase}.csv.gz',index=False)
    if phase!='tune':
        fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
        for i,role in enumerate(('locked12','historical22')):
            for m in (['raw','b1','direct','mean','equiv','ts1','ts4','guided'] if phase=='fixed' else ['direct','direct_online','ts','ts_online']):
                for f,df,x in [(0,L,'lead'),(1,W,'window')]:
                    z=df[(df.role==role)&(df.model==m)].groupby(x).mse.mean()*1e6
                    axes[f,i].plot(z.index,z,label=m)
            axes[0,i].set_title(role);axes[0,i].set_xlabel('Physical lead within each refreshed forecast')
            axes[1,i].set_xlabel('Issued window (20 physical frames each)')
        axes[0,0].set_ylabel('Warm MSE × 1e6');axes[1,0].set_ylabel('MSE × 1e6')
        axes[0,0].legend(fontsize=8,ncol=2);fig.savefig(OUT/f'curves-{phase}.png',dpi=140);plt.close(fig)
    if phase=='fixed':write_json(OUT/'stage-I.json',dict(scores=digest(OUT/'scores-fixed.csv'),lock=digest(OUT/'fixed-lock.json'),
             arms=sorted(files.model.unique()),roles=roles,failed=len(failures)))
if __name__=='__main__':
    import sys
    summarize(sys.argv[1])
