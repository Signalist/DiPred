"""Compare same-window fit, coefficient movement and next-window risk on the observed clocks."""
from .fit import *
from .score import NEW
from .estimate import loss


def run():
    output=[];role_list=('fit',)+ROLES
    online=pd.read_csv(OUT/'analysis/online.csv.gz');columns=['cohort','file','seed','k','arm','mse','support_after','next_mse','next_map','change']
    output.append(online[columns].copy())
    for role in role_list:
        m,a=read((role,));idx={(r.file,r.seed,r.k):i for i,r in m.iterrows()}
        for s in SEEDS:
            for name in files(role,s):
                q,_=fields(role,name,s);q=q[q.arm=='linear'].sort_values('k')
                state=np.zeros((2,8));rows=[]
                for row in q.itertuples():
                    i=idx[name,s,row.k];z=np.fromstring(row.z_after,sep=' ').reshape(2,8)@TRANS.T
                    fit=float(loss(a['G'][i],a['h'][i],a['e2'][i],z))
                    rows.append(dict(cohort=row.cohort,file=name,seed=s,k=row.k,arm='linear',mse=a['mse_linear'][i],
                                     map_mse=a['mse_map'][i],support_after=fit,change=float(np.linalg.norm(z-state))))
                    state=z
                d=pd.DataFrame(rows);output.append(d.assign(next_mse=d.mse.shift(-1),next_map=d.map_mse.shift(-1))[columns])
    out=pd.concat(output,ignore_index=True);out.to_csv(OUT/'analysis/transfer-pairs.csv.gz',index=False)
    d=out.dropna(subset=['next_mse']).groupby(['cohort','arm','file'])[['mse','support_after','next_mse','next_map','change']].mean()
    d=d.groupby(['cohort','arm']).mean()
    d['support_gain']=100*(1-d.support_after/d.mse);d['next_gain']=100*(1-d.next_mse/d.next_map)
    d.to_csv(OUT/'analysis/transfer-summary.csv')
    rows=[]
    for (co,arm),q in online.groupby(['cohort','arm']):
        cond=np.stack([np.fromstring(v,sep=' ') for v in q.condition])
        rank=np.stack([np.fromstring(v,sep=' ') for v in q.gram_rank])
        z=np.stack([np.fromstring(v,sep=' ').reshape(2,8) for v in q.z_before])
        for ch in (0,1):
            rows.append(dict(cohort=co,arm=arm,ch=ch,rank_min=rank[:,ch].min(),rank_median=np.median(rank[:,ch]),
                    condition_median=np.median(cond[:,ch]),condition_p95=np.quantile(cond[:,ch],.95),condition_max=np.max(cond[:,ch]),
                    gain_median=np.median(z[:,ch,7]+1),state_change_median=q.change.median()))
    pd.DataFrame(rows).to_csv(OUT/'analysis/conditioning.csv',index=False)


if __name__=='__main__':run()
