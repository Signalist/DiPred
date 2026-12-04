"""Check file identities, chronology interventions and the portable primary result."""
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
import torch
from .common import CACHE,OUT,ARMS,parent,restore,delta
from .panels import stream
from .score import Bank
from .lock import check
from .analyze import ROLES
from research.window_transfer.verify import fieldhash


@torch.no_grad()
def donor_test(role):
    (h,b,y),ids,_,clock=stream(role)
    inputs=[]
    for altered in ([],[1,2],[0]):
        bank=Bank()
        for k in range(3):
            bank.begin(h[k:k+1],b[k:k+1],float(clock[k]))
            truth=y[k:k+1].clone()
            if k in altered:truth[:,:-1]+=.02
            bank.reveal(truth)
        bank.begin(h[3:4],b[3:4],float(clock[3]))
        inputs.append({lag:bank.args(lag) for lag in (1,3)})
    stats=[]
    for seed in parent.SEEDS:
        net=restore('map',seed);values=[{k:delta(net,'map',*v) for k,v in case.items()} for case in inputs]
        assert torch.equal(values[0][3],values[1][3]) and torch.equal(values[0][1],values[2][1])
        for variant,lag in [(1,1),(2,3)]:
            change=float((values[0][lag]-values[variant][lag]).abs().max())
            assert change>0
            stats.append(dict(role=role,file=ids[0][0],seed=seed,lag=lag,changed_source_max=change,
                              unselected_reveal_max=0.))
    return stats


def run():
    check()
    audits=[parent.read_json(OUT/(r+'-audit.json')) for r in ROLES]
    starts=[v for a in audits for v in a['first_H']]
    assert len(starts)==len(set(starts))==56
    prior=pd.read_csv(parent.OUT/'sources.csv.gz')
    expanded=set(audits[-1]['first_H'])
    assert expanded.isdisjoint(prior.H) and len(expanded)==24
    for p in (OUT/'figures').glob('*.png'):assert Image.open(p).size==(1400,560)
    t=pd.read_csv(OUT/'analysis'/'paired.csv.gz')
    assert len(t.cohort.unique())==6
    for role,count in [('expanded_cylinder',12),('expanded_controlled_cylinder',12)]:
        q=t[(t.cohort==role)&(t.stage=='fourth')&(t.stratum=='all')&(t.arm=='map')&(t.ref=='oldB')&(t.band=='all')]
        assert len(q)==3 and set(q.age)=={1,2,3} and (q.files==count).all()
    example=OUT/'example';meta=parent.read_json(example/'index.json')
    for lag in (1,2,3):
        with np.load(example/f'lag{lag}.npz') as a:
            for arm in a:assert fieldhash(a[arm])==meta['sha'][arm+str(lag)]
    stats=donor_test('assessment')+donor_test('expanded')
    parent.save_json(OUT/'release.json',dict(trajectories=len(starts),source_initial_fields_distinct=True,
                     expanded_initial_H_disjoint_from_all_parent_input_hashes=True,
                     issues_verified=sum(a['verified'] for a in audits),archived_outputs_exact=sum(a['archived_exact'] for a in audits),
                     donor_intervention=stats))


if __name__=='__main__':parent.setup();run()
