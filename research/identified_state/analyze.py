"""Equal-file paired inference, support-to-query transfer, dynamics, and every issued lead."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.feedback_components.analyze import compare,STAGES
from .core import *
from .score import BASE,MODE,FIXED,ADAM


def collect():
    units=[];costs=[];curves=[]
    primary={p.relative_to(OUT/'scores') for p in (OUT/'scores').glob('*/*/*.npz')}
    extras={p.relative_to(OUT/'optimization') for p in (OUT/'optimization').glob('*/*/*.npz')}
    if len(primary)!=216 or primary!=extras:
        raise RuntimeError('Complete the primary and supplemental score panels before analysis')
    for path in sorted((OUT/'scores').glob('*/*/*.npz'))+sorted((OUT/'optimization').glob('*/*/*.npz')):
        m=pd.read_csv(path.with_suffix('.csv.gz'))
        with np.load(path) as f:part=f['parts'];sp=f['spectrum'];lead=f['lead']
        m['before']=part[:,0,:,12].mean(1);m['ref_mse']=part[:,0,:,13].mean(1)
        costs.append(m.drop(columns=['z_after'],errors='ignore'))
        for bi,band in enumerate(BANDS):
            for ch in (0,1):
                x=m[['file','seed','cohort','k','arm']].copy().assign(band=band,ch=ch)
                x[PARTS]=part[:,bi,ch]
                if bi==0:x[SPEC]=sp[:,ch]
                units.append(x)
        for a,q in m.groupby('arm'):
            v=lead[q.index,:,:,0].mean((0,1))
            curves.append(pd.DataFrame(dict(cohort=q.cohort.iloc[0],file=q.file.iloc[0],seed=q.seed.iloc[0],arm=a,
                                            lead=np.arange(1,201),mse=v)))
    return pd.concat(units),pd.concat(costs),pd.concat(curves)


def main():
    out=OUT/'analysis';out.mkdir(exist_ok=True)
    units,m,curves=collect()
    units.to_csv(out/'issue-channel-band.csv.gz',index=False)
    m['fit_reduction']=m.before-m.fit_after
    nxt=m[['file','seed','arm','k','before','ref_mse']].copy()
    nxt['k']-=1;nxt=nxt.rename(columns={'before':'next_mse','ref_mse':'next_ref'})
    tx=m.merge(nxt,on=['file','seed','arm','k'],validate='one_to_one')
    tx['next_gain_abs']=tx.next_ref-tx.next_mse
    tx.to_csv(out/'support-query.csv.gz',index=False)
    agg=tx.groupby(['cohort','arm','file'])[['before','fit_after','ref_mse','next_mse','next_ref','state_change']].mean()
    tab=agg.groupby(['cohort','arm']).mean()
    tab['support_gain_vs_issued']=100*(1-tab.fit_after/tab.before)
    tab['next_gain_vs_map']=100*(1-tab.next_mse/tab.next_ref)
    tab.to_csv(out/'transfer.csv')
    m.groupby(['arm','k'])[['infer_ms','update_and_refit_ms','steps','updates_before','state_change',
                           'normal_residual','adaptive_bytes','adapt_params']].median().to_csv(out/'cost.csv')
    reg=w.read_json(OUT/'registry.json')['pairs']
    tight={name for name,r in reg.items() if r['grid_exact'] and abs(r['param_delta'])<1e-8 and abs(r['log_re_ratio'])<=.15}
    res=[];filetab=[]
    lock=w.read_json(OUT/'freeze.json');refs=['map','C0','always','Native',lock['literature'],lock['strongest_linear']]
    arms=sorted(set(units.arm))
    special=[('cross','ordinary'),('cross','ordinaryCommon'),('cross','crossDonor'),('crossSkip','head'),
             ('adamSkip','head'),('gridSkip','head'),('cross','gridZero'),('cross','adam'),('grid','adam'),
             ('adamQuad64','adamQuad1'),('adamQuad1','adam'),('adamQuad64','cg'),('cg','adam'),('cgRidge','grid'),('cross','linear'),('cosa','linear')]
    for (g,b),q in units.groupby(['cohort','band']):
        for st,ks in STAGES.items():
            v=q[q.k.isin(ks)].groupby(['file','arm'],as_index=False)[PARTS+SPEC].mean()
            filetab.append(v.assign(cohort=g,band=b,stage=st))
            metrics0=['mse','target_mean','target_var','step_mse']+(SPEC if b=='all' and st=='full' else [])
            for metric in metrics0:
                wide=v.pivot(index='file',columns='arm',values=metric)
                pairs=sorted(set(special+[(a,r) for a in arms for r in (refs if metric=='mse' else ['map'])]))
                meta=dict(cohort=g,band=b,stage=st,metric=metric)
                res.extend(compare(wide,pairs,meta))
                if b=='all' and st=='post' and metric=='mse' and len(set(wide.index)&tight):
                    res.extend(compare(wide.loc[wide.index.isin(tight)],[('cross','crossDonor')],dict(meta,stage='post_tight')))
    pd.DataFrame(res).to_csv(out/'paired.csv.gz',index=False)
    pd.concat(filetab).to_csv(out/'trajectory.csv.gz',index=False)
    c=curves.groupby(['cohort','arm','lead'],as_index=False).mse.mean()
    c.to_csv(out/'lead.csv.gz',index=False)
    for domain,q in c.groupby('cohort'):
        wide=q.pivot(index='lead',columns='arm',values='mse')
        for name in ('mse','gain'):
            fig,ax=plt.subplots(figsize=(10,4));fig.subplots_adjust(left=.1,bottom=.15,right=.98,top=.86)
            for a in (['Native','always','map','ordinary','cross','hold'] if name=='mse' else ['adam','grid','cosa','ordinary','cross','crossDonor']):
                yy=wide[a] if name=='mse' else 100*(1-wide[a]/wide['map'])
                ax.plot(wide.index,yy,label=a,lw=1.3)
            if name=='gain':ax.axhline(0,color='black',lw=.6)
            ax.set(xlim=(1,200),xlabel='Target lead (frames)',ylabel='Physical MSE' if name=='mse' else 'MSE reduction vs map (%)',
                   title=domain.replace('_',' ')+' | four non-overlapping forecasts')
            ax.legend(ncol=3,fontsize=8);ax.grid(axis='y',alpha=.15)
            fig.savefig(out/(domain+'-'+name+'.png'),dpi=140);plt.close(fig)
    print('analyzed',len(units),len(res),flush=True)


if __name__=='__main__':main()
