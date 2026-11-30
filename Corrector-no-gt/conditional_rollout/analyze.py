"""Paired Reynolds-group risks, independent versus same-history effects, and physical contributions."""
import json
import numpy as np
import pandas as pd
from .data import OUT,dataset,save
from .seal import verify,PERIODS

def paired(a,b):
    a,b=np.asarray(a),np.asarray(b);n=len(a)
    def effect(x,y):return 100*(1-x.mean(axis=-1)/np.maximum(y.mean(axis=-1),1e-30))
    out=dict(n=n,effect=float(effect(a,b)),positive=int((a<b).sum()),mean_re_pct=float((100*(1-a/b)).mean()),
             risk=float(a.mean()),ref_risk=float(b.mean()))
    if n>1:
        ind=np.random.default_rng(7181).integers(n,size=(8000,n))
        q=np.percentile(effect(a[ind],b[ind]),[1.25,2.5,97.5,98.75])
        out.update(sim_low=q[0],low=q[1],high=q[2],sim_high=q[3])
    return out

def main():
    cfg=verify();winner=cfg['selected'];tracks=[];numeric=[];gates=[]
    for d,models in cfg['family'].items():
        for model in models:
            for seed in cfg['seeds']:
                data=np.load(OUT/f'scores_{d}_{model}_{seed}.npz');names=data['arms'].tolist()
                assert names==cfg['arms'][model]+cfg['common']
                n,k,H=data['frames'].shape
                nums=data['numeric'];g=data['gains'];metrics=data['metrics'].tolist()
                numeric.append(dict(domain=d,model=model,seed=seed,windows=n*H//20,channels=2*n*H//20,
                                    mean_max=nums[:,:,0].max(),energy_max=nums[:,:,1].max(),matched_max=nums[:,:,2].max(),
                                    invalid=int(2*n*H//20-nums[:,:,3].sum()),above=int((nums[:,:,:3].max(2)>1e-10).sum())))
                for span,(lo,hi) in PERIODS.items():
                    vals=data['windows'][:,:,lo:hi].mean(2)
                    for i,(file,start,re) in enumerate(zip(data['files'],data['start'],data['re'])):
                        key=dict(domain=d,model=model,seed=seed,span=span,file=file,start=int(start),re=re)
                        means=g[i,lo:hi].mean(0)
                        gates.append(dict(key,**dict(zip(['g1','g2','g3','g4','misfit','support'],means))))
                        for j,arm in enumerate(names):
                            tracks.append(dict(key,arm=arm,**dict(zip(metrics,vals[i,j]))))
    tr=pd.DataFrame(tracks);tr.to_csv(OUT/'trajectories.csv.gz',index=False)
    pd.DataFrame(numeric).to_csv(OUT/'precision.csv',index=False)
    pd.DataFrame(gates).to_csv(OUT/'gates.csv.gz',index=False)
    regime=tr.drop(columns=['start']).groupby(['domain','model','seed','span','arm','re','file']).mean().groupby(
            ['domain','model','seed','span','arm','re']).mean().reset_index()
    regime.to_csv(OUT/'conditions_by_seed.csv.gz',index=False)
    results=[];mechanism=[]
    for (domain,model,span),original in regime.groupby(['domain','model','span']):
        averaged=original.groupby(['re','arm']).mean(numeric_only=True).reset_index()
        for scope,sub in [('average',averaged),*[(str(s),group) for s,group in original.groupby('seed')]]:
            pivot=sub.pivot(index='re',columns='arm',values='mse')
            pairs=[(winner,r) for r in pivot if r!=winner]+[('native',r) for r in ['last','initial_mean','climate']]
            pairs+=[('adapt_alone',r) for r in ['harmonic','level_alone','native']]
            pairs += [('common_fp_plus','common_fp_minus'),('common_fp_plus','common_fp_energy')]
            for a,b in pairs:
                if a not in pivot or b not in pivot:continue
                key=dict(domain=domain,model=model,scope=scope,span=span,arm=a,reference=b)
                results.append(dict(key,**paired(pivot[a],pivot[b])))
                if scope=='average':
                    q=sub[sub.arm==a].mean(numeric_only=True);r=sub[sub.arm==b].mean(numeric_only=True)
                    vals={k:100*(r[k]-q[k])/r.mse for k in ['mean_error','fluct_error','plane_radius_loss','plane_angle_loss','outside_mse']}
                    mechanism.append(dict(key,**vals,phase=q.phase,ref_phase=r.phase,
                                          spatial_location=q.loc_tv,ref_location=r.loc_tv,boundary=q.jump_mse,ref_boundary=r.jump_mse,
                                          pred_energy=q.pred_energy,true_energy=q.true_energy,plane_cosine=q.plane_cosine,ref_plane_cosine=r.plane_cosine))
    pd.DataFrame(results).to_csv(OUT/'comparisons.csv.gz',index=False)
    pd.DataFrame(mechanism).to_csv(OUT/'components.csv.gz',index=False)
    centered=pd.concat([pd.read_csv(OUT/f'center_windows_{s}.csv.gz').assign(seed=s) for s in cfg['seeds']])
    back=pd.concat([pd.read_csv(OUT/f'background_{s}.csv.gz').assign(seed=s) for s in cfg['seeds']])
    rows=[]
    for label,df in [('training',centered),('reference',back)]:
        for sp,(lo,hi) in PERIODS.items():
            cut=df[df['first'].between(lo*20+1,hi*20)]
            for (role,seed),v in cut.groupby(['role','seed']):
                p=v.groupby(['file','arm']).mse.mean().unstack()
                for a in p.columns:rows.append(dict(type=label,span=sp,role=role,seed=seed,arm=a,**paired(p[a],p.native)))
            for role,v in cut.groupby('role'):
                p=v.groupby(['file','arm']).mse.mean().unstack()
                for a in p.columns:rows.append(dict(type=label,span=sp,role=role,seed='average',arm=a,**paired(p[a],p.native)))
    pd.DataFrame(rows).to_csv(OUT/'center_diagnosis.csv',index=False)

if __name__=='__main__':main()
