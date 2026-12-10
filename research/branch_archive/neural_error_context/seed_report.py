"""Matched-seed effects for the independent replication, clustering cadences and origins by file."""
import pandas as pd
from report_fields import ROOT,contrast
def run():
    d=pd.read_csv(ROOT/'unified_replication_point.csv.gz')
    ex=pd.read_csv(ROOT/'replication_matched_exact_seeds.csv.gz')
    db=d[~d.arm.str.startswith('exact12_')];d=pd.concat([db,ex],ignore_index=True)
    out=[]
    for dom,g in d.groupby('domain'):
        for cadence,dd in [('both',g),*((str(k),v) for k,v in g.groupby('rate'))]:
            t=dd.groupby(['file','arm']).mse.mean().unstack()
            for seed in (42,7,109):
                a=f'neural/mixed/signed/{seed}'
                for ref in (f'neural/mixed/xonly/{seed}',f'exact12_{seed}','neural/mixed/generic/42','neural/mixed/raw/42','weighted12_42'):
                    out.append(dict(domain=dom,cadence=cadence,seed=seed,reference=ref,**contrast(t[a],t[ref])))
    pd.DataFrame(out).to_csv(ROOT/'replication_seed_matching.csv',index=False)
if __name__=='__main__':run()
