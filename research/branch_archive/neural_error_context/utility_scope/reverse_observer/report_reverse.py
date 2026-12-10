"""File-weighted physical metrics for scored development sets, without inter-facility pooling."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from summarize_panel import METRICS

HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent
DEVS=('source_selection','sim_validation','valid','well_confirmation','well_replication','seoul','convection')
PRI='obs_expanded_signed_42_1200'
def main():
    scores=[];contrasts=[];leads=[]
    overlaps=pd.read_csv(SCOPE/'cohorts/well_cross_file.csv')
    for role in DEVS:
        d=pd.read_csv(HERE/f'{role}_leads.csv.gz')
        identity=[key for key in ('domain','file','origin','rate','member','arm') if key in d]
        assert d.groupby(identity,dropna=False).lead.nunique().eq(20).all()
        assert not d.duplicated(identity+['lead']).any()
        assert set(d.lead)==set(range(1,21)) and d[METRICS].notna().all().all()
        assert len(set(d.arm))==33
        skip=set()
        if role.startswith('well_'):
            skip=set(overlaps[(overlaps.phase==role[5:])&(overlaps[['raw_equal','projected_equal']].max(axis=1)>=5)].file)
        for scope,src in [('registered',d),('content_screened',d[~d.file.isin(skip)])]:
            gkeys=['domain','file','arm']
            files=src.groupby(gkeys)[METRICS].mean()
            for k,ix in [('first',src.lead==1),('first5',src.lead<=5),('last5',src.lead>=16)]:
                files[k]=src[ix].groupby(gkeys).mse.mean()
            by=files.groupby(['domain','arm']).mean().reset_index()
            by['files']=by.domain.map(src.groupby('domain').file.nunique())
            scores.append(by.assign(role=role,scope=scope))
            leads.append(src.groupby(['domain','file','arm','lead']).mse.mean().groupby(['domain','arm','lead']).mean().reset_index().assign(role=role,scope=scope))
            for domain,qs in files.reset_index().groupby('domain'):
                t=qs.pivot(index='file',columns='arm',values='mse')
                for k in t:
                    candidates=t[PRI].to_numpy();ref=t[k].to_numpy();base=ref.mean()
                    ind=np.random.default_rng(316).integers(0,len(t),size=(4000,len(t)))
                    interval=[np.nan,np.nan] if len(t)<2 else np.quantile(100*(1-candidates[ind].mean(1)/ref[ind].mean(1)),[.025,.975])
                    contrasts.append(dict(role=role,domain=domain,scope=scope,ref=k,candidate=PRI,files=len(t),wins=int((candidates<ref).sum()),gain=100*(1-candidates.mean()/base),lo=interval[0],hi=interval[1]))
    pd.concat(scores).to_csv(HERE/'development_absolute.csv',index=False)
    pd.concat(leads).to_csv(HERE/'development_curves.csv.gz',index=False)
    pd.DataFrame(contrasts).to_csv(HERE/'development_paired.csv',index=False)
    tr=[]
    for p in sorted(HERE.glob('*_curve.csv')):
        d=pd.read_csv(p)
        key='criterion' if 'criterion' in d else 'validation'
        steps='step' if 'step' in d else 'update'
        if key not in d or steps not in d:continue
        ix=d[key].idxmin()
        tr.append(dict(model=p.name[:-10],selected=int(d.loc[ix,steps]),budget=int(d[steps].max()),criterion=d.loc[ix,key]))
    pd.DataFrame(tr).to_csv(HERE/'training_selection.csv',index=False)
if __name__=='__main__':main()
