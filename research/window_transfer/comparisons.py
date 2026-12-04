"""One full-stream table for every method, with common paired references."""
import pandas as pd
from .common import OUT,read_json


def run():
    refs=['Native',read_json(OUT/'freeze.json')['fair_ref'],'GF','single','latent','C0']
    tables=[]
    for role in ('assessment','external','long'):
        blocks=[]
        for parent in ('analysis','supplement'):
            p=OUT/parent/role/'paired.csv.gz'
            q=pd.read_csv(p)
            q=q[(q.stage=='full')&(q.band=='all')&q.ref.isin(refs)]
            if parent=='supplement':q=q[q.arm.isin(['map','GF-spatialmean'])]
            blocks.append(q)
        t=pd.concat(blocks)
        table=t.pivot(index=['cohort','arm'],columns='ref',values=['gain','lo','hi','wins','files'])
        assert not table.isna().values.any()
        table.columns=[ref+'_'+metric for metric,ref in table.columns]
        tables.append(table.reset_index())
    pd.concat(tables).to_csv(OUT/'all-comparisons.csv',index=False)


if __name__=='__main__':run()
