"""Aggregate paired original files and report the registered three-population score."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from local_data import HERE, SOURCE, TRAIN, VAL

K=['role','domain','file']
METHODS=['expanded_direct_42_1200','expanded_affine_42_1200','expanded_hist_affine_42_1200',
         'spatial_none_42_1200','spatial_drift_42_1200','spatial_signed_42_1200']


def comparisons(a,b,r):
    rng=np.random.default_rng(8462)
    global_a=[];global_b=[];sides=[]
    for role in VAL:
        al=[];bl=[];unit=[]
        for group,ys in a[a.role==role].groupby('domain'):
            sel=(b.role==role)&(b.domain==group)
            baseline=b[sel].set_index('file').loc[ys.file]
            raw=r[(r.role==role)&(r.domain==group)].set_index('file').loc[ys.file]
            row=np.stack([ys.mse.to_numpy(),baseline.mse.to_numpy(), raw.mse.to_numpy()],1)
            n=len(row);idx=rng.integers(0,n,(5000,n))
            vals=np.vstack((row.mean(0),row[idx].mean(1)))
            al.append(vals[:,0]);bl.append(vals[:,1]);unit.append(vals[:,2])
        al,bl,unit=np.array(al),np.array(bl),np.array(unit)
        gain=100*(1-al.mean(0)/bl.mean(0))
        sides.append((role,gain))
        global_a.append((al/unit).mean(0));global_b.append((bl/unit).mean(0))
    ratio=np.exp((np.log(global_a)-np.log(global_b)).mean(0))
    return [(role,v[0],*np.percentile(v[1:],[2.5,97.5])) for role,v in sides+[('criterion',100*(1-ratio))]]


def main():
    frames=[];leads=[];detail=[]
    native=pd.read_csv(HERE/'native_leads.csv.gz')
    idcols=K+['origin','rate','lead']
    native=native[idcols+['mse']].rename(columns={'mse':'native'})
    assert not native.duplicated(idcols).any()
    for rec in sorted(HERE.glob('*_receipt.json')):
        name=rec.name[:-len('_receipt.json')]
        t=pd.read_csv(HERE/(name+'_leads.csv.gz'))
        t=t.rename(columns={'native':'band'}).merge(native,on=idcols,validate='one_to_one')
        assert len(t)==372*20
        assert t.groupby(['role','domain','file','origin','rate']).lead.nunique().eq(20).all()
        def put(q,tag):
            g=t.groupby(K)[q].mean().rename('mse').reset_index().assign(arm=tag)
            frames.append(g)
        put('mse',name)
        if name=='warp_42_900':
            put('center','frozen_affine')
            put('fforma','fforma')
            put('native','native')
        for key in ['mse','center','without_path','only_path','path_size2','path_energy','add_energy']:
            z=t.groupby(K+['lead'])[key].mean().groupby(level=[0,1,3]).mean().reset_index()
            z=z.rename(columns={key:'value'}).assign(method=name,metric=key);detail.append(z)
        leads.append(t[['role','domain','file','lead','mse','native']].assign(arm=name))
        for sel,k in [(t[t.lead==1],'first'),(t[t.lead<=5],'early'),(t[t.lead>15],'late')]:
            z=sel.groupby(K).mse.mean().rename('mse').reset_index().assign(arm=name+'_'+k)
            frames.append(z)
    for name in METHODS:
        path=SOURCE/(name+'_windows.csv.gz')
        x=pd.read_csv(path).groupby(K).mse.mean().reset_index().assign(arm=name)
        frames.append(x)
    dia=pd.read_csv(HERE/'mechanism_leads.csv.gz')
    for name,z in dia.groupby('arm'):
        frames.append(z.groupby(K).mse.mean().reset_index().assign(arm='diag_'+name))
    oracle=pd.read_csv(HERE/'privileged_windows.csv').groupby(K).tile_oracle_mse.mean().rename('mse').reset_index()
    frames.append(oracle.assign(arm='oracle_grid'))
    rows=pd.concat(frames,ignore_index=True);rows.to_csv(HERE/'file_mse.csv.gz',index=False)
    domains=rows.groupby(['arm','role','domain']).mse.mean().reset_index()
    domains.to_csv(HERE/'domain_mse.csv',index=False)
    norms=domains[domains.arm=='fforma'][['role','domain','mse']].rename(columns={'mse':'fforma'})
    domains=domains.merge(norms,on=['role','domain'],validate='many_to_one')
    domains['relative']=domains.mse/domains.fforma
    scores=domains.groupby(['arm','role']).mse.mean().unstack()
    normalized=domains.groupby(['arm','role']).relative.mean().unstack()
    scores['geometric_score']=np.exp(np.log(normalized).mean(1))
    scores.to_csv(HERE/'scores.csv')
    candidates=[x for x in rows.arm.unique() if x.startswith(('warp_','time_')) and x.split('_')[-1].isdigit()]
    pairs=[]
    for name in candidates:
        seed,steps=name.split('_')[-2:]
        refs=['direct_'+seed+'_'+steps,'history_'+seed+'_'+steps,'frozen_affine','spatial_none_42_1200','diag_shadow_plain']
        for ref in refs:
            if ref not in set(rows.arm):continue
            for role,g,lo,hi in comparisons(rows[rows.arm==name],rows[rows.arm==ref],rows[rows.arm=='fforma']):
                pairs.append(dict(model=name,ref=ref,role=role,gain=g,lo=lo,hi=hi))
    pd.DataFrame(pairs).to_csv(HERE/'intervals.csv',index=False)
    pd.concat(detail).to_csv(HERE/'lead_diagnostics.csv.gz',index=False)
    joined=pd.concat(leads,ignore_index=True)
    curves=joined.groupby(['arm','role','domain','file','lead'])[['mse','native']].mean().groupby(level=[0,1,2,4]).mean().reset_index()
    curves['gain']=100*(1-curves.mse/curves.native)
    curves.to_csv(HERE/'curves.csv',index=False)
    for domain,z in curves.groupby('domain'):
        for key,label,scale in [('mse','Physical MSE (×10⁻⁶)',1e6),('gain','MSE reduction vs Native (%)',1)]:
            fig,ax=plt.subplots(figsize=(10,4))
            for arm,tab in z.groupby('arm'):
                if arm not in ('warp_42_900','direct_42_900','history_42_900','time_42_900','warp_42_1800','direct_42_1800'):
                    continue
                assert len(tab)==20
                g=tab.sort_values('lead');ax.plot(g.lead,g[key]*scale,label=arm.replace('_42_',', '))
            if key=='mse':
                tab=z[z.arm=='warp_42_900'].sort_values('lead');ax.plot(tab.lead,tab.native*scale,ls='--',label='Native',color='black')
            ax.set(xlabel='Physical frame lead',ylabel=label,title=domain.replace('_',' '))
            ax.legend(ncol=4,fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(HERE/(domain+'_'+key+'.png'),dpi=120);plt.close(fig)

if __name__=='__main__':
    main()
