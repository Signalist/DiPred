"""Within-file comparisons by source and forecast segment for signed image attribution."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
d=pd.read_csv(HERE/'physical_leads.csv.gz')
out=[]
for name,part in [('all',d),('first',d[d.lead==1]),('first5',d[d.lead<=5]),('last5',d[d.lead>=16])]:
    f=part.groupby(['role','domain','file','arm'])[['mse','dynamic','mean_field','lag1','lag4']].mean()
    for (role,domain),s in f.groupby(level=[0,1]):
        for metric in f:
            q=s.reset_index().pivot(index='file',columns='arm',values=metric)
            ix=np.random.default_rng(9128).integers(0,len(q),(4096,len(q)))
            for a,b in [('observed','none'),('self','none'),('signed','none'),('drift','none'),('signed','observed'),('signed','self'),('self','observed'),('full_masked_to_observed','signed'),('full_masked_to_self','signed')]:
                l,r=q[a].to_numpy(),q[b].to_numpy()
                if r.mean()==0:continue
                # Dynamic/mean/lag fields are window summaries repeated across leads.
                if name!='all' and metric!='mse':continue
                den=r[ix].mean(1);ok=den>0
                ci=np.quantile(100*(1-l[ix].mean(1)[ok]/den[ok]),[.025,.975]) if len(q)>1 and ok.any() else [np.nan,np.nan]
                out.append(dict(segment=name,role=role,domain=domain,metric=metric,candidate=a,reference=b,absolute=l.mean(),ref_absolute=r.mean(),files=len(q),file_wins=(l<r).sum(),gain=100*(1-l.mean()/r.mean()),lo=ci[0],hi=ci[1]))
pd.DataFrame(out).to_csv(HERE/'paired.csv',index=False)
