"""Compare paired interleaved, synchronized full-issuance latencies with shared runtime load."""
import json
import time
import numpy as np
import pandas as pd
from budget_lib import HERE,torch
from budget_issue import BudgetIssue
from issue import Issue
from fit_state import load_split
from common import load
from queries import query

@torch.inference_mode()
def main():
    x=load_split('source_selection')['x'][:1].cuda()
    data=load('source_selection')
    finalist=BudgetIssue(42)
    base=Issue('strong')
    raw=load_split('source_selection')
    assert raw['rows'][0]==data['rows'][0]
    v,z=finalist._prepare(x)
    v_delta=(v-data['base'][:1].cuda()).abs().max().item()
    z_delta=(z-data['z'][:1].cuda()).abs().max().item()
    dv_rms=(v-data['base'][:1].cuda()).square().mean().sqrt().item()
    dz_rms=(z-data['z'][:1].cuda()).square().mean().sqrt().item()
    # Saved fields used batched execution. Tolerances are in physical and normalized units.
    assert dv_rms<1e-5 and dz_rms<1e-4, (dv_rms,dz_rms)
    pri=Issue('separable')
    parent=Issue('correlated')
    ns=base.native
    actions={'strong':lambda:base.predict(x),'separable_K32':lambda:pri.sample(x,32,42),
             'locked72_K32':lambda:finalist.sample(x,32,42),'released48_K32':lambda:parent.sample(x,32,42)}
    for k in [8,16,32]:
        actions[f'native_stochastic_K{k}']=lambda k=k:ns.net.rollout(((x-ns.mean)/ns.std).repeat(k,1,1,1,1),sign=1)*ns.std+ns.mean
    keys=list(actions)
    g=np.random.default_rng(9282)
    rows=[]
    for r in range(-4,36):
        for i in g.permutation(len(keys)):
            name=keys[i]
            torch.cuda.synchronize()
            started=time.perf_counter()
            got=actions[name]()
            torch.cuda.synchronize()
            ms=1000*(time.perf_counter()-started)
            if r>=0: rows.append(dict(repeat=r,method=name,milliseconds=ms))
    pd.DataFrame(rows).to_csv(HERE/'budget_issuance_timing.csv',index=False)
    (HERE/'budget_issuance_checks.json').write_text(json.dumps(dict(physical_v_max_delta=v_delta,condition_max_delta=z_delta, physical_v_rms_delta=dv_rms,condition_rms_delta=dz_rms,
          locked_seed=42,members=32,backbone_trajectories=1,native_denoising_evaluations=4,velocity_evaluations_per_member=4),indent=2)+'\n')
if __name__=='__main__':main()
