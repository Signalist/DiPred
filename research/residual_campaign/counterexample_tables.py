"""Summaries for the from-scratch mean competitor and parameter-family sensitivity."""
import pandas as pd
from campaign_tables import ROOT,pairs,subsets


def location():
    all_rows=[]
    for zone in ['old','external']:
        d=pd.read_csv(ROOT/f'location_{zone}_queries.csv.gz')
        d['arm']=d.arm.str.rsplit('_',n=1).str[0]
        # Average prespecified model seeds within each trajectory before inference.
        if zone=='old':
            b=pd.read_csv(ROOT/'budget_confirm_queries.csv.gz')
            b=b[b.model.isin(['correlated_prior','full72_42','full72_43'])].copy()
            b['arm']=b.model.map({'correlated_prior':'separable','full72_42':'corr_w72','full72_43':'corr_w72'})
            b['split']=b.role;b['reference']='dipred_direct';b['normalized_crps']=b.ncrps
        else:
            b=pd.read_csv(ROOT/'transfer_queries.csv.gz')
            b=b[(b.members==32)&b.arm.isin(['separable','corr_w72','scalar32'])]
        q=subsets(pd.concat([d,b],ignore_index=True))
        table=pairs(q,['split','reference','subset'],'normalized_crps',
            [('location_regions','location_pixel'),('location_regions','separable'),('location_pixel','separable'),
             ('corr_w72','location_regions'),('corr_w72','location_pixel')])
        all_rows.append(table)
    pd.concat(all_rows).to_csv(ROOT/'location_pairs.csv',index=False)


def clusters():
    q=pd.read_csv(ROOT/'transfer_queries.csv.gz')
    p=pd.read_csv(ROOT/'transfer_point.csv.gz')
    output=[]
    for d,metric,arms in [(q[(q.members==32)&(q['query']<=3)],'normalized_crps',[('corr_w72','separable')]),
                          (p,'mse',[('wide_antithetic','difference'),('fine_fine_long','difference')])]:
        d=d[d.reference=='dipred_direct'].copy()
        d=d.groupby(['split','file','arm'])[metric].mean().reset_index()
        d['file']=d.file.str.extract(r'^(\d+)')[0]
        # Equal Reynolds-number groups so repeated actuation settings are clustered.
        out=pairs(d,['split'],metric,arms)
        output.append(out)
    pd.concat(output).to_csv(ROOT/'transfer_re_groups.csv',index=False)


if __name__=='__main__':location();clusters()
