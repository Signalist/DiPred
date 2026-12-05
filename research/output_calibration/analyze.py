"""Physical issue scores, file-paired uncertainty and complete lead curves."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .score import *
from research.feedback_components.analyze import compare,STAGES


def run():
    lock=w.read_json(OUT/'freeze.json');out=OUT/'analysis';out.mkdir(exist_ok=True)
    units=[];traces=[];led=[];expected=sum(len(files(r,s)) for r in ('fit',)+ROLES for s in SEEDS)
    paths0=sorted((OUT/'scores').glob('*/*/*.npz'));assert len(paths0)==expected
    for path in paths0:
        m=pd.read_csv(path.with_suffix('.csv.gz'));meta=m[['cohort','file','seed','arm','k']]
        with np.load(path) as a:part=a['parts'];lead=a['lead']
        assert len(m)==len(lead)==len(part) and set(m.arm)==set(NEW+BASE)
        for i,band in enumerate(BANDS):
            for ch in (0,1):
                u=meta.copy().assign(band=band,ch=ch);u[list(SCORES)]=part[:,i,ch];units.append(u)
        m['mse']=part[:,0,:,0].mean(1);m['map_mse']=part[:,0,:,1].mean(1);traces.append(m)
        for a,rows in m.groupby('arm'):
            v=lead[rows.index,:,:,0].mean((0,1));led.append(pd.DataFrame(dict(cohort=m.cohort.iloc[0],file=m.file.iloc[0],
                             seed=m.seed.iloc[0],arm=a,lead=np.arange(1,201),mse=v)))
    units=pd.concat(units);units.to_csv(out/'issues.csv.gz',index=False)
    traces=pd.concat(traces);traces['next_mse']=traces.groupby(['file','arm','seed']).mse.shift(-1)
    traces['next_map']=traces.groupby(['file','arm','seed']).map_mse.shift(-1)
    traces[traces.arm.isin(NEW)].to_csv(out/'online.csv.gz',index=False)
    paired=[];traj=[]
    for (co,band),q in units.groupby(['cohort','band']):
        for stage,ks in STAGES.items():
            u=q[q.k.isin(ks)].groupby(['file','arm'],as_index=False)[list(SCORES)].mean();traj.append(u.assign(cohort=co,stage=stage,band=band))
            for metric in ['mse','mean_mse','var_mse','step_mse']:
                wide=u.pivot(index='file',columns='arm',values=metric)
                refs=('map','linear','cosa',lock['fair_ref'],'separate','recursive') if metric=='mse' else ('map','linear','cosa','separate')
                pairs={(a,r) for a in BASE+NEW for r in refs}
                paired.extend(compare(wide,sorted(pairs),dict(cohort=co,band=band,stage=stage,metric=metric)))
    pd.DataFrame(paired).to_csv(out/'paired.csv.gz',index=False)
    pd.concat(traj).to_csv(out/'trajectory.csv.gz',index=False)
    u=units[units.band=='all'].groupby(['cohort','arm','ch','file'])[list(SCORES)].mean().groupby(['cohort','arm','ch']).mean()
    u.to_csv(out/'channels.csv')
    lead=pd.concat(led).groupby(['cohort','arm','lead'],as_index=False).mse.mean();lead.to_csv(out/'lead.csv.gz',index=False)
    for co,q in lead.groupby('cohort'):
        wide=q.pivot(index='lead',columns='arm',values='mse');assert len(wide)==200
        for vs in ('mse','gain'):
            fig,ax=plt.subplots(figsize=(10,4));fig.subplots_adjust(left=.1,right=.98,bottom=.15,top=.89)
            for arm in ('map','linear','cosa','cross','mean','gain','prior'):
                val=wide[arm] if vs=='mse' else 100*(1-wide[arm]/wide.linear)
                ax.plot(wide.index,val,label=arm,lw=1.3)
            ax.set(xlim=(1,200),xlabel='Forecast lead (frames)',ylabel='Physical MSE' if vs=='mse' else 'MSE reduction vs original linear (%)',title=co.replace('_',' '))
            ax.grid(axis='y',alpha=.17);ax.legend(ncol=4,fontsize=8)
            fig.savefig(out/(co+'-'+vs+'.png'),dpi=140);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for s in SEEDS:
        curve=pd.DataFrame(w.read_json(OUT/('prior-'+str(s)+'.json'))['curve'])
        ax[0].plot(curve.epoch,curve.train,label=str(s));ax[1].plot(curve.epoch,curve.score,label=str(s))
    for axis,title in zip(ax,['Support-to-query training loss','Full-stream validation risk']):
        axis.set(xlabel='Epoch',ylabel='Domain-normalized risk',title=title);axis.legend()
    fig.tight_layout();fig.savefig(out/'training.png',dpi=140);plt.close(fig)
    print('physical records',len(traces),'score components',len(units),'comparisons',len(paired),flush=True)


if __name__=='__main__':run()
