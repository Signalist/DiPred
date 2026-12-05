"""File-equal aggregation; intervals sample original trajectories, not members/queries."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from queries import ROOT

def by_file(q,keys,cols):
    return q.groupby(keys+['file'])[cols].mean().reset_index()

def cohorts(df,keys,cols,path):
    t=by_file(df,keys,cols).groupby(keys)[cols].mean()
    t.to_csv(ROOT/path)

def aggregations(q,col,keys):
    out=[]
    for label,select in [('all',q['query']>0),('selection',q['query']<=3),('transfer',q['query']>=4),('peak',q['query']==6)]:
        out.append(by_file(q[select],keys,[col]).assign(subset=label))
    return pd.concat(out,ignore_index=True)

def pairs(f,metric,refs):
    out=[]
    for (split,subset),rows in f.groupby(['split','subset']):
        wide=rows.pivot(index='file',columns='arm',values=metric)
        n=len(wide)
        ix=np.random.default_rng(20261205).integers(n,size=(5000,n))
        for arm in ['correlated','white']:
            for ref in refs:
                if ref==arm:continue
                v,b=wide[arm].values,wide[ref].values
                boot=100*(1-v[ix].mean(1)/b[ix].mean(1))
                lo,hi=np.quantile(boot,[.025,.975])
                out.append(dict(split=split,subset=subset,arm=arm,reference=ref,files=n,wins=sum(v<b),gain=100*(1-v.mean()/b.mean()),lo=lo,hi=hi))
    return pd.DataFrame(out)

def main():
    q=pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob('*_*_queries.csv.gz'))])
    metrics=['crps','pin95','cov90','width90','normalized_crps']
    assert not q.duplicated(['arm','split','file','origin','members','query']).any()
    for label,mask in [('analytic',q.members==0),('ensemble',q.members>0)]:
        cohorts(q[mask],['split','arm','members','query'],metrics,label+'_queries.csv')
    f=pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob('*_*_fields.csv.gz'))])
    f['variogram']=f.filter(like='vs_').mean(axis=1)
    cols=['point_mse','member_mse','base','dot','power','first','early','late','mean_field','dynamic','marg_crps','pin95','width90','cov90','variogram']
    cohorts(f,['split','arm','members'],cols,'field_metrics.csv')
    primary=q[(q.members==32)|((q.members==0)&(q.arm=='scalar_empirical'))]
    g=aggregations(primary,'normalized_crps',['split','arm'])
    g.to_csv(ROOT/'primary_files.csv.gz',index=False)
    g.groupby(['split','arm','subset']).normalized_crps.mean().to_csv(ROOT/'primary_scores.csv')
    pairs(g,'normalized_crps',['separable','joint','independent','scalar_empirical','native','prior_ranks','flow_ranks','affine']).to_csv(ROOT/'primary_pairs.csv',index=False)
    r=pd.read_csv(ROOT/'member_repeats.csv.gz')
    rt=aggregations(r,'norm_fair',['split','arm'])
    pairs(rt,'norm_fair',['separable','joint','independent','scalar_empirical','native']).to_csv(ROOT/'fair_pairs.csv',index=False)
    cohorts(r,['split','arm','query'],['norm_fair','norm_crps','fair_crps','crps','pin95','cov90','width90'],'matched_member_scores.csv')
    m=pd.read_csv(ROOT/'multivariate_windows.csv.gz')
    m['Re_group']=m.file.str.split('_').str[0]
    m.groupby(['split','arm','Re_group','channel','file'])[['std_pin95','hit95']].mean().groupby(['split','arm','Re_group','channel']).mean().groupby(['split','arm']).mean().to_csv(ROOT/'standardized_pin95.csv')
    cohorts(m,['split','arm'],['energy_score'],'energy_score.csv')
    viz(q)

def viz(rows):
    packets=[np.load(ROOT/f'case_{a}.npz') for a in ['separable','white','correlated']]
    images=[packets[0]['truth'][0,-1]]+[p['member'][0,-1] for p in packets]
    limit=max(float(abs(a).max()) for a in images)
    fig,axes=plt.subplots(1,4,figsize=(12,3.2),constrained_layout=True)
    for ax,title,img in zip(axes,['Realized residual','Separable prior','Flow from white noise','Flow from correlated noise'],images):
        im=ax.imshow(img,cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.add_patch(plt.Rectangle((39.5,7.5),16,16,fill=False,color='k',lw=.8))
        ax.set(title=title,xticks=[],yticks=[])
    fig.colorbar(im,ax=axes,shrink=.7,label='u residual')
    fig.suptitle('First source window | lead 20 | downstream peak region outlined')
    fig.savefig(ROOT/'case.png',dpi=150)
    first=rows.query("split=='source_selection' and arm=='white' and members==32").iloc[0]
    rows[(rows.split==first.split)&(rows.file==first.file)&(rows.origin==first.origin)&(rows.members.isin([0,32]))].to_csv(ROOT/'case_query_stats.csv',index=False)
if __name__=='__main__':main()
