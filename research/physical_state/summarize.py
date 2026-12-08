"""File-paired contrasts and verification of frame, window and trajectory denominators."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import OUT,ROLES,rows_for,OLD_RESULTS

METRICS=['mse','mean','dynamic','high_k','high_t','tail']


def interval(candidate,ref):
    v=pd.concat([candidate.rename('p'),ref.rename('r')],axis=1).dropna()
    assert len(v)==len(candidate)==len(ref)
    a=v.to_numpy()
    rng=np.random.default_rng(20261208)
    samples=a[rng.integers(0,len(v),(5000,len(v)))].mean(1)
    ci=np.quantile(100*(1-samples[:,0]/samples[:,1]),[.025,.975])
    return dict(gain=100*(1-v.p.mean()/v.r.mean()),lo=ci[0],hi=ci[1],wins=int((v.p<v.r).sum()),files=len(v))


def main():
    summary=[]
    curves=[]
    contrasts=[]
    conditions=[]
    audit=[]
    for role in ROLES:
        for proto in ('A','B'):
            all_files=[]
            for stage in ('short','long','delay','ts','cl','base','common'):
                name=f'{stage}-{role}-{proto}'
                blocks=pd.read_csv(OUT/(name+'-blocks.csv.gz'))
                frames=pd.read_csv(OUT/(name+'-frames.csv.gz'))
                key=['arm','file','start','block','channel']
                l=frames.groupby(key).mse.mean()
                b=blocks.set_index(key).mse
                assert not b.index.duplicated().any() and l.index.equals(b.sort_index().index)
                assert frames.groupby(key).size().eq(20).all()
                assert len(blocks)==len(rows_for(role))*9*2*blocks.arm.nunique()
                assert frames.mse.notna().all() and blocks[METRICS[:-1]].notna().all().all()
                err=(l-b).abs().max()
                closure=(blocks.mse-blocks['mean']-blocks.dynamic).abs().max()
                assert max(err,closure)<5e-10
                audit.append(dict(name=name,frames=len(frames),blocks=len(blocks),failed=int(blocks.failed.sum()),
                                  frame_error=err,mean_dynamic_error=closure))
                fkeys=['arm','file','re','aoa']
                # Cylinder angles are unavailable; file grouping must keep these rows.
                g=blocks.groupby(fkeys,dropna=False)
                file=g[METRICS[:-1]].mean().join(blocks[blocks.block>=7].groupby(fkeys,dropna=False).mse.mean().rename('tail')).reset_index()
                file['method']=stage+'/'+file.arm
                all_files.append(file)
                c=frames.groupby(['arm','file','frame']).mse.mean().groupby(['arm','frame']).mean().reset_index()
                curves.append(c.assign(stage=stage,role=role,protocol=proto))
            d=pd.concat(all_files)
            summary.append(d.assign(role=role,protocol=proto))
            conditions.append(d.groupby(['method','re'])[METRICS].mean().reset_index().assign(role=role,protocol=proto))
            prev=pd.read_csv(OLD_RESULTS/'file-seed.csv.gz')
            prev=prev[(prev.role==role)&(prev.protocol==proto)].copy()
            prev['method']='archive/'+prev.arm+'/'+prev.seed.astype(str)
            shared=['mse','mean','dynamic','tail']
            broad=pd.concat([d[~d.method.str.startswith('short/')][['method','file']+shared],
                             prev[['method','file']+shared]]).drop_duplicates(['method','file'])
            incumbents=broad[~broad.method.str.startswith(('long/','delay/','common/'))]
            strongest=incumbents.groupby('method').mse.mean().idxmin()
            for target in ('short/physical','long/physical','delay/physical'):
                stage=target.split('/')[0]
                refs=(['short/reference','short/residual','short/conditioned','short/direct','short/scrambled']
                      if stage=='short' else ['long/reference',stage+'/residual',stage+'/direct',stage+'/scrambled',strongest])
                if stage=='delay':
                    refs.extend(['common/shared','common/amplitude'])
                if stage=='long':
                    refs.append('long/conditioned')
                for ref in dict.fromkeys(refs):
                    a=d[d.method==target].set_index('file')
                    b=d[d.method==ref].set_index('file')
                    if b.empty:
                        b=broad[broad.method==ref].set_index('file')
                    for metric in METRICS:
                        if metric not in b:continue
                        contrasts.append(dict(role=role,protocol=proto,target=target,reference=ref,metric=metric,
                                              strongest=strongest,**interval(a[metric],b[metric])))
    files=pd.concat(summary)
    files.to_csv(OUT/'file-scores.csv.gz',index=False)
    files.groupby(['role','protocol','method'])[METRICS].mean().to_csv(OUT/'summary.csv')
    pd.concat(conditions).to_csv(OUT/'conditions.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'contrasts.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'score-audit.csv',index=False)
    c=pd.concat(curves)
    c.to_csv(OUT/'curves.csv.gz',index=False)
    fig,axes=plt.subplots(2,3,figsize=(13,6.1),sharex=True,constrained_layout=True)
    for j,role in enumerate(ROLES[1:]):
        for i,proto in enumerate(('A','B')):
            ax=axes[i,j]
            for stage,arm,label in [('long','reference','Frozen reference'),('long','physical','State operator'),
                                    ('long','conditioned','Conditioned residual'),('delay','physical','20-frame latent'),
                                    ('base','simple_s109','SimpleRes')]:
                line=c[(c.role==role)&(c.protocol==proto)&(c.stage==stage)&(c.arm==arm)]
                ax.plot(line.frame,line.mse*1e6,label=label,lw=1.25,alpha=.85)
            for k in range(20,180,20):
                ax.axvline(k+.5,color='.85',lw=.6,zorder=-1)
            ax.set_title(proto+'  /  '+role)
            if i==1:ax.set_xlabel('Forecast lead (frames)')
            if j==0:ax.set_ylabel('Velocity MSE × 10⁶')
    axes[0,0].legend(fontsize=7)
    fig.savefig(OUT/'lead-curves.png',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    main()
