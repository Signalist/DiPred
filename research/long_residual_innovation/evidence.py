"""Estimate trajectory-level probe intervals and recover old budgets and instability directly from TS."""
import numpy as np
import pandas as pd
from .core import LONG, OUT, ROOT, SEEDS, json, write_json

def main():
    records=[]
    for method in ['mean318','archived_direct','corr']:
        d=pd.read_csv(OUT/f'probe-{method}.csv.gz')
        for role,v in d.groupby('role'):
            g=v.groupby('file')[['base','legal_A','legal_Q','oracle_A','oracle_Q']].mean()
            x=(g.legal_A-g.legal_Q).to_numpy()
            b=g.base.to_numpy()
            i=np.random.default_rng(811).integers(len(b),size=(5000,len(b)))
            lo,hi=np.quantile(100*x[i].mean(1)/b[i].mean(1),[.025,.975])
            records.append(dict(model=method,role=role,files=len(b),ratio=100*x.mean()/b.mean(),
                                lo=lo,hi=hi,positive_files=int(sum(x>0))))
    pd.DataFrame(records).to_csv(OUT/'probe-intervals.csv',index=False)
    lookup=lambda name,stride,seed: float(np.load(LONG/'leads'/f'confirmation-{stride}-{name}-{seed}.npz')['mse'].mean(dtype='d'))
    source=json.loads((ROOT/'results/residual_dynamics/protocol.json').read_text())['records']['train']
    starts=sum(s+220<=row['frames'] for s in [20,100,200,260] for row in source)
    costs=pd.read_csv(LONG.parent/'costs.csv').query('horizon==200')
    cams={int(stride):int(g.native_calls.iloc[0]) for stride,g in costs[costs.method.isin(['native'])].groupby('stride')}
    assert cams[1]==20*cams[20]
    write_json(OUT/'historical-protocol-checks.json',dict(
        historical_corr=dict(files=len(source),eligible_origins=starts,physical_blocks_per_path=10,
                             training_minibatch_exposures=1100*12,updates=1100,native_and_refreshed_samples=2*starts*10,
                             source_validation_checks=0,selected='fixed round 1, second 550-step stage'),
        archived_direct=dict(steps=900,training_minibatch_exposures=900*16,source_checks=[0,450,900],
                             source_training_log='research/residual_mechanism/results/long-train.log'),
        mean318=dict(steps=64,training_block_exposures=64*4*10,source_checks=[0,16,32,64]),
        stride_native_calls=cams,old_step1_transplant_mse={str(s):lookup('direct',1,s) for s in SEEDS},
        native_stride_mse={str(k):lookup('native',k,42) for k in [1,20]},
        no_initial_mse={str(s):lookup('trajectory_no_initial',20,s) for s in SEEDS}))
if __name__=='__main__':main()
